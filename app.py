import os
from typing import TypedDict, Optional
import streamlit as st
from dotenv import load_dotenv
load_dotenv()

from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq


from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters.character import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

import requests

class AgentState(TypedDict):
    query: str
    intent: Optional[str]
    context: Optional[str]
    result: Optional[str]


llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.3
)

def get_weather(city: str) -> str:
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        return "Weather API key not configured."

    url = (
        f"https://api.openweathermap.org/data/2.5/weather"
        f"?q={city}&appid={api_key}&units=metric"
    )
    res = requests.get(url).json()

    if res.get("cod") != 200:
        return f"Could not fetch weather for {city}."

    return (
        f"Weather in {city}: {res['weather'][0]['description']}, "
        f"Temperature {res['main']['temp']}°C, "
        f"Humidity {res['main']['humidity']}%"
    )


loader = PyPDFLoader("data/sample.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=100
)
chunks = splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)


def query_rag(query: str) -> str:
    results = vectorstore.similarity_search_with_relevance_scores(query, k=3)
    return "\n\n".join([doc.page_content for doc, _ in results])


def router_node(state: AgentState):
    prompt = f"""
You are an AI assistant for farmers.
Striclty analyse the user Query, and 

Classify the user query into ONE of these:
give output as weather if asking about real-time weather or conditions of a city
else, clasify it as: general

User Query:
{state['query']}

Respond with ONLY one word i.e weather or general.
"""
    intent = llm.invoke(prompt).content.strip().lower()
    
    return {"intent": intent}


def weather_node(state: AgentState):
    city_prompt = f"Extract the city name from this query:\n{state['query']}"
    city = llm.invoke(city_prompt).content.strip()
    weather_info = get_weather(city)
    
    return {
        "context": weather_info
    }

def llm_node(state: AgentState):
    context = ""

    if state.get("intent") == "general":
        context = query_rag(state["query"])
    elif state.get("intent") == "weather":
        context = state["context"]
    
    question=state["query"]
    
    prompt = f"""
You are a friendly, knowledgeable farming assistant.
Context: 
{context}, 
User Question:
{question}
Use the context if provided for the Question asked.
Answer clearly, practically, and politely.
Use the CONTEXT below if available.
If no context, answer normally.
if user gives any feedback, take it and respond in humble way.
Give clear and precise answers, do Not keep it lengthy.
Conversation so far:
{p}
use this only if you need extra context.
Answer according to the question asked, else you will be pinalized.
"""

    response = llm.invoke(prompt)
    
    return {"result": response.content}



graph = StateGraph(AgentState)

graph.add_node("router", router_node)
graph.add_node("weather", weather_node)
graph.add_node("llm", llm_node)

graph.set_entry_point("router")

graph.add_conditional_edges(
    "router",
    lambda state: state["intent"],
    {
        "weather": "weather",
        "general": "llm",
        "chat": "llm"
    }
)

graph.add_edge("weather", "llm")
graph.add_edge("llm", END)

app = graph.compile()



st.set_page_config(page_title="🌾 Farmer AI Assistant", layout="centered")
st.title("🌾 Farmer AI Assistant")
p=''
if "messages" not in st.session_state:
    st.session_state["messages"] = [{"role":"assistant", "content": "Hi, How can I assist you?!"}]


for msg in st.session_state["messages"]:
    st.chat_message(msg["role"]).write(msg["content"])

if query:=st.chat_input("Ask about weather, crops, or farming advice..."):
    st.session_state["messages"].append({"role":"user","content":query})
    p=p+"---"+query
    st.chat_message("user").write(query)
    result = app.invoke({"query": query})
    answer = result["result"]
    st.session_state["messages"].append({"role":"user","content":answer})
    p=p+"---"+answer
    st.chat_message("assistant").write(answer)
    