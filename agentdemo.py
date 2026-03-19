import os
import socket
from dotenv import load_dotenv
import streamlit as st

from langchain_openai import ChatOpenAI
from langchain_core.tools import Tool
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.agent_toolkits.load_tools import load_tools
from langchain.agents.factory import create_agent
from langsmith import Client
from langchain_community.graphs import OntotextGraphDBGraph
from langchain_community.chains.graph_qa.ontotext_graphdb import OntotextGraphDBQAChain
from langchain_core.prompts import PromptTemplate

# ----------------------------
# Configuration & DNS Check
# ----------------------------
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MYSQL_URI = os.getenv("MYSQL_URI")
REPO_URL = os.getenv("REPO_URL")
INSURANCE_NS = os.getenv("INSURANCE_NS")

try:
    host = "insure-db.c4liauoe8bf5.us-east-1.rds.amazonaws.com"
    socket.gethostbyname(host)
except Exception as e:
    print(f"DNS Resolution Warning: {e}")

# ----------------------------
# LLM Setup
# ----------------------------
llm = ChatOpenAI(temperature=0, model="gpt-4o-mini")
client = Client()
react_prompt = client.pull_prompt("hwchase17/react")

# ----------------------------
# SQL TOOL
# ----------------------------
db = SQLDatabase.from_uri(MYSQL_URI)
sql_toolkit = SQLDatabaseToolkit(db=db, llm=llm)
sql_tools = sql_toolkit.get_tools()

# ----------------------------
# GRAPHDB TOOL FUNCTION
# ----------------------------
def run_sparql(query_input: str):
    """Executes a natural language query against GraphDB using an ontology-aware chain."""
    
    # Forceful prompt to prevent backticks and prefix errors
    SPARQL_GENERATION_TEMPLATE = """
    Task: Write a SPARQL SELECT query for Ontotext GraphDB.
    Ontology Schema:
    {schema}

    Instructions:
    1. Use ONLY the classes and properties provided in the schema.
    2. ALWAYS start with the prefixes defined below.
    3. IMPORTANT: Output ONLY raw SPARQL. Do NOT use markdown backticks (```).
    4. Since reasoning is active, you can query for classes like :SuspiciousHospital directly.

    Prefixes:
    PREFIX : <{ns}>
    PREFIX rdf: [http://www.w3.org/1999/02/22-rdf-syntax-ns#](http://www.w3.org/1999/02/22-rdf-syntax-ns#)
    PREFIX rdfs: [http://www.w3.org/2000/01/rdf-schema#](http://www.w3.org/2000/01/rdf-schema#)
    PREFIX owl: [http://www.w3.org/2002/07/owl#](http://www.w3.org/2002/07/owl#)

    Question: {prompt}
    SPARQL Query:""".format(ns=INSURANCE_NS, schema="{schema}", prompt="{prompt}")

    SPARQL_PROMPT = PromptTemplate(
        input_variables=["schema", "prompt"], 
        template=SPARQL_GENERATION_TEMPLATE
    )
    
    # We include the implicit graph so the agent knows about inferred 'Suspicious' classes
    graph = OntotextGraphDBGraph(
        query_endpoint=REPO_URL,
        query_ontology=f"""
            CONSTRUCT {{?s ?p ?o}} 
            WHERE {{
                {{ ?s ?p ?o . FILTER (strstarts(str(?s), '{INSURANCE_NS}')) }}
                UNION
                {{ GRAPH [http://www.ontotext.com/implicit](http://www.ontotext.com/implicit) {{ ?s ?p ?o . FILTER (strstarts(str(?s), '{INSURANCE_NS}')) }} }}
            }}
        """
    )

    chain = OntotextGraphDBQAChain.from_llm(
        ChatOpenAI(temperature=0, model_name="gpt-4-turbo"),
        graph=graph,
        sparql_generation_prompt=SPARQL_PROMPT,
        verbose=True,
        allow_dangerous_requests=True
    )
    
    try:
        response = chain.invoke({"query": query_input})
        return response["result"] # CRITICAL: Return the string for the Agent to use
    except Exception as e:
        return f"Error querying GraphDB: {str(e)}"

sparql_tool = Tool(
    name="GraphDB_Search",
    func=run_sparql,
    description="Useful for complex insurance relationships, suspicious behavior, and ontology-based reasoning."
)

# ----------------------------
# STREAMLIT UI
# ----------------------------
st.set_page_config(page_title="Ontology Grounded Agent", layout="wide")
st.title("🤖 Insurance Intelligence Agent")

tool_choice = st.sidebar.selectbox("Select Reasoning Engine", ["SQL Agent", "GraphDB Agent"])
question = st.text_input("Ask a question:", placeholder="")

if st.button("Run Agent"):
    if not question:
        st.warning("Please enter a question.")
    else:
        # Select tools based on user choice
        print("The tool choice is***********:", tool_choice)
        selected_tools = sql_tools if tool_choice == "SQL Agent" else [sparql_tool]

        # Initialize agent graph (LangChain v1.2+)
        print("The prompt to be used is***********:", react_prompt.template if hasattr(react_prompt, "template") else str(react_prompt))
        agent = create_agent(
            model=llm,
            tools=selected_tools,
            system_prompt=react_prompt.template if hasattr(react_prompt, "template") else str(react_prompt),
            debug=True,
        )

        def _extract_agent_output(result):
            if isinstance(result, dict):
                if "output" in result:
                    return result["output"]
                if "messages" in result and isinstance(result["messages"], list) and result["messages"]:
                    last = result["messages"][-1]
                    return getattr(last, "content", str(last))
                if "result" in result:
                    return result["result"]
            return str(result)

        with st.spinner(f"Analyzing via {tool_choice}..."):
            try:
                result = agent.invoke({"input": question})
                st.subheader("Final Response")
                st.success(_extract_agent_output(result))
            except Exception as e:
                st.error(f"Agent Execution Error: {e}")

with st.sidebar:
    st.divider()
    st.markdown(f"**Status:**")
    st.write(f"✅ LLM: gpt-4o-mini")
    st.write(f"✅ GraphDB: {REPO_URL[:20]}...")