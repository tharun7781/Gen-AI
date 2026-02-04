import streamlit as st
import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
from langchain_ollama import OllamaLLM
from langchain_community.utilities import SQLDatabase
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# --- PAGE CONFIG ---
st.set_page_config(page_title="Walmart Store Performance AI", page_icon="🛒", layout="wide")
st.title("🛒 Walmart Store Performance AI")
st.markdown("Modern RAG Engine (Ollama + SQLite)")

# --- DATABASE & RAG SETUP ---
@st.cache_resource
def get_assistant_components():
    # Setup mock DB
    conn = sqlite3.connect("walmart_st.db")
    data = {
        'store_id': [101, 101, 202, 202, 303, 303],
        'location': ['Bentonville', 'Bentonville', 'Dallas', 'Dallas', 'Miami', 'Miami'],
        'month': ['Jan', 'Feb', 'Jan', 'Feb', 'Jan', 'Feb'],
        'revenue': [55000, 62000, 41000, 39000, 72000, 75000],
        'inventory': [5000, 4800, 3000, 2900, 6000, 5900]
    }
    pd.DataFrame(data).to_sql('performance', conn, if_exists='replace', index=False)
    conn.close()
    
    db = SQLDatabase.from_uri("sqlite:///walmart_st.db")
    llm = OllamaLLM(model="llama3", temperature=0)
    
    # 2026 BEST PRACTICE: Build a manual SQL prompt instead of a pre-built chain
    sql_prompt = ChatPromptTemplate.from_template(
        """You are a Walmart SQL Expert. Given the input question and database schema, 
        write a syntactically correct SQLite query. Return ONLY the SQL.
        
        Schema: {schema}
        Question: {question}
        SQL Query:"""
    )
    
    return db, llm, sql_prompt

db, llm, sql_prompt = get_assistant_components()

# --- CHAT UI ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "df" in message: st.dataframe(message["df"])
        if "fig" in message: st.pyplot(message["fig"])

if prompt := st.chat_input("Ask about revenue or inventory..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"): st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing..."):
            try:
                # 1. GENERATE SQL (Using LCEL)
                schema_info = db.get_table_info()
                chain = sql_prompt | llm | StrOutputParser()
                sql_query = chain.invoke({"question": prompt, "schema": schema_info})
                
                # Clean the SQL
                sql_query = sql_query.strip().replace("```sql", "").replace("```", "").split(';')[0]
                
                # 2. EXECUTE SQL
                conn = sqlite3.connect("walmart_st.db")
                df = pd.read_sql_query(sql_query, conn)
                conn.close()
                
                # 3. SUMMARIZE
                summary_chain = ChatPromptTemplate.from_template(
                    "Manager asked: {question}. Data found: {data}. Briefly summarize."
                ) | llm | StrOutputParser()
                
                summary = summary_chain.invoke({"question": prompt, "data": df.to_string()})
                st.markdown(summary)
                st.dataframe(df)
                
                msg_data = {"role": "assistant", "content": summary, "df": df}
                
                # 4. VIZ
                if not df.empty and len(df) > 1:
                    fig, ax = plt.subplots()
                    df.plot(kind='bar', x=df.columns[0], y=df.columns[-1], ax=ax, color='#0071ce')
                    st.pyplot(fig)
                    msg_data["fig"] = fig
                
                st.session_state.messages.append(msg_data)

            except Exception as e:
                st.error(f"Execution Error: {e}")