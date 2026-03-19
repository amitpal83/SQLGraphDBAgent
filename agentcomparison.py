import os
import socket
from dotenv import load_dotenv
import streamlit as st

# LangChain Core & OpenAI
from langchain_openai import ChatOpenAI
from langchain_core.tools import Tool
from langchain_core.prompts import PromptTemplate
# Force the import from the internal path since the __init__ is empty
from langchain_classic.agents import AgentExecutor, create_react_agent

from langchain_openai import ChatOpenAI
# ... rest of your imports
from langsmith import Client

# SQL Components
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit

# GraphDB Components
from langchain_community.graphs import OntotextGraphDBGraph
from langchain_community.chains.graph_qa.ontotext_graphdb import OntotextGraphDBQAChain

import langchainhub as hub

# 1. SETUP & CONFIGURATION
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MYSQL_URI = os.getenv("MYSQL_URI")
REPO_URL = os.getenv("REPO_URL")
INSURANCE_NS = os.getenv("INSURANCE_NS")

# Initialize LLM (gpt-4o-mini is cost-effective for the Agent loop)
llm = ChatOpenAI(temperature=0, model="gpt-4o-mini")
client = Client()

template = """Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

react_prompt = PromptTemplate.from_template(template)

# 2. SQL TOOL DEFINITION
# Uses SQLDatabaseToolkit to give the agent database-aware tools
db = SQLDatabase.from_uri(MYSQL_URI)
sql_toolkit = SQLDatabaseToolkit(db=db, llm=llm)
sql_tools = sql_toolkit.get_tools()

# 3. GRAPHDB TOOL DEFINITION
def run_sparql(query_input: str):
    """Function used by the Agent to query Ontotext GraphDB."""
    
    # query_ontology with UNION ensures we see inferred 'Suspicious' classes
    graph = OntotextGraphDBGraph(
        query_endpoint=REPO_URL,
        query_ontology=f"""
            CONSTRUCT {{?s ?p ?o}} 
            WHERE {{
                {{ ?s ?p ?o . FILTER (strstarts(str(?s), '{INSURANCE_NS}')) }}
                UNION
                {{ GRAPH <http://www.ontotext.com/implicit> {{ ?s ?p ?o . FILTER (strstarts(str(?s), '{INSURANCE_NS}')) }} }}
            }}
        """
    )

    # Strict prompt to prevent Markdown backtick errors in SPARQL
    SPARQL_TEMPLATE = """
    Task: Write a SPARQL SELECT query for Ontotext GraphDB.
    Ontology Schema:
    {{schema}}

    Instructions:
    1. Output ONLY raw SPARQL. Do NOT wrap in markdown backticks (```).
    2. Use ONLY the prefixes defined below.
    3. First Query the schema to understand the classes, properties and relationships available. You can use SPARQL DESCRIBE or SELECT queries to explore the ontology.
    4. Reasoning is enabled and hence look at both implicit and explicit triples. This would help to understand the inferred relationships and data
    5. For example, if the user asks "Are there any suspicious hospitals?", you can directly query for :SuspiciousHospital class and get the data 
    6. For example, if the user asks about suspicious customers, you can directly query for :SuspiciousCustomer class and get the data 
    4. There are rules defined in the ontology that classify entities as :SuspiciousHospital, :SuspiciousCustomer, etc. You can query for these directly using implicit reasoning.
    5. Only use SparQL queries and answer based on the same, dont add any logic from your side.

    Prefixes:
    PREFIX : <{ns}>
    PREFIX rdf: [http://www.w3.org/1999/02/22-rdf-syntax-ns#](http://www.w3.org/1999/02/22-rdf-syntax-ns#)
    PREFIX rdfs: [http://www.w3.org/2000/01/rdf-schema#](http://www.w3.org/2000/01/rdf-schema#)
    PREFIX owl: [http://www.w3.org/2002/07/owl#](http://www.w3.org/2002/07/owl#)

    Question: {{prompt}}
    SPARQL Query:""".format(ns=INSURANCE_NS)

    SPARQL_PROMPT = PromptTemplate(
        input_variables=["schema", "prompt"], 
        template=SPARQL_TEMPLATE
    )

    # GraphQAChain handles the conversion of NL -> SPARQL -> Results
    chain = OntotextGraphDBQAChain.from_llm(
        ChatOpenAI(temperature=0, model_name="gpt-4-turbo"), # Turbo is better for SPARQL
        graph=graph,
        sparql_generation_prompt=SPARQL_PROMPT,
        verbose=True,
        allow_dangerous_requests=True
    )
    
    try:
        response = chain.invoke({"query": query_input})
        return response["result"]
    except Exception as e:
        return f"GraphDB Error: {str(e)}"

# Wrap the function in a LangChain Tool
sparql_tool = Tool(
    name="GraphDB_Reasoning",
    func=run_sparql,
    description="Use for relationship analysis and detecting suspicious entities via ontology."
)

# 4. STREAMLIT UI
st.set_page_config(page_title="Insurance Agent POC", layout="wide")
st.title("🤖 Insurance Intelligence Agent")
st.markdown("---")

# Sidebar for controls
with st.sidebar:
    st.header("Configuration")
    tool_choice = st.radio("Select Engine", ["SQL Agent", "GraphDB Agent"])
    st.info(f"Connected to: {tool_choice}")
    if st.button("Clear Chat"):
        st.rerun()

# Main input
question = st.text_input("Ask a question:", placeholder="e.g., 'Total claims by city' or 'Are there suspicious hospitals?'")

if st.button("Execute"):
    if not question:
        st.warning("Please enter a question.")
    else:
        # Assign tools based on user selection
        selected_tools = sql_tools if tool_choice == "SQL Agent" else [sparql_tool]

        # Construct the ReAct Agent
        agent = create_react_agent(llm, selected_tools, react_prompt)
        agent_executor = AgentExecutor(
            agent=agent,
            tools=selected_tools,
            verbose=True,
            handle_parsing_errors=True
        )

        with st.spinner(f"Running {tool_choice}..."):
            try:
                result = agent_executor.invoke({"input": question})
                
                # Display Results
                st.subheader("Final Answer")
                st.success(result["output"])
                
            except Exception as e:
                st.error(f"Agent Error: {e}")

# Footer connection check
if MYSQL_URI and REPO_URL:
    st.toast("System Online", icon="✅")