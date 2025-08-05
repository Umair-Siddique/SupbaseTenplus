# main.py
import streamlit as st
import os
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Supabase SQL Chatbot", layout="wide")
st.title("🤖 Supabase Database Chatbot")
st.write("Ask questions in natural language about your Supabase data.")

GROQ_API_KEY = os.getenv('GROQ_API_KEY')
# The user's password has been inserted into the connection string.
DB_URI = os.getenv('POSTGRES_CONNECTION')
MODEL_NAME = "llama3-8b-8192" # Or another model you prefer

@st.cache_resource
def initialize_agent():
    """
    Initializes the database connection and the LangChain SQL agent.
    Caches the agent to avoid re-initializing on every user interaction.
    """
    if not DB_URI or not GROQ_API_KEY:
        st.error("Error: Database URI and Groq API Key must be provided.")
        st.stop() 

    try:
        db = SQLDatabase.from_uri(DB_URI)

        # Initialize the language model from Groq
        llm = ChatGroq(
            groq_api_key=GROQ_API_KEY,
            model_name=MODEL_NAME,
            temperature=0  # Set to 0 for deterministic, factual responses
        )

        agent_executor = create_sql_agent(
            llm=llm,
            db=db,
            agent_type="zero_shot_react_description",
            verbose=True, 
            handle_parsing_errors=True
        )
        return agent_executor

    except Exception as e:
        st.error(f"Failed to initialize the agent: {e}")
        st.stop()

# Initialize the agent
agent_executor = initialize_agent()

# --- CHAT HISTORY MANAGEMENT ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages on rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# --- USER INPUT AND AGENT RESPONSE ---
if prompt := st.chat_input("Ask a question about your database..."):
    # Add user message to session state and display it
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and display the agent's response
    with st.chat_message("assistant"):
        with st.spinner("Thinking and querying the database..."):
            try:
                response = agent_executor.invoke({"input": prompt})
                response_output = response.get("output", "I couldn't find an answer.")
            except Exception as e:
                response_output = f"An error occurred: {e}"

        st.markdown(response_output)

        st.session_state.messages.append({"role": "assistant", "content": response_output})
