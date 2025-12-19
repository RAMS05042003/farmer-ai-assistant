
🌾 Agentic AI Farmer Assistant
Real-Time Weather & Agricultural Advisory System

Overview:

This project implements a real-time AI assistant for farmers that helps them make weather-aware and policy-compliant agricultural decisions using a conversational interface.
The assistant intelligently combines:
Live weather data (via OpenWeatherMap API)
Authoritative agricultural advisory documents (PDFs)
Using an agentic architecture, the system dynamically decides whether a farmer’s query requires:
Real-time weather information, or
Knowledge retrieval from agricultural policy and advisory documents
The solution is built using LangGraph, LangChain, Qdrant, LangSmith, and is exposed through a Streamlit chat UI.


Problem:

Farmers rely heavily on:
Weather conditions (rainfall, temperature, wind)
Government or institutional advisories (crop calendars, pesticide rules, irrigation guidelines)
However:
Weather apps and advisory documents are disconnected
Policy documents are often long PDFs
Decisions are time-sensitive and high-risk
This system solves the problem by providing a single AI-powered assistant that:
Understands farmer intent
Fetches real-time weather when needed
Answers advisory questions using document-grounded knowledge
Produces clear, actionable guidance


Solution:

The assistant uses explicit agentic routing instead of a single linear LLM chain.
Core Capabilities:
🌦️ Weather Intelligence – Real-time weather data for location-based queries
📄 Agricultural Knowledge (RAG) – Policy and advisory document Q&A
🔀 Agentic Decision-Making – Dynamic routing using LangGraph
🔍 Observability – Full tracing and evaluation using LangSmith

Architecture: 

User Query
    |
    v
Agent Router (Intent Analysis)
    |
    ├── Weather Intent → External API
    |
    └── Knowledge Intent → Document Retrieval (RAG)
            |
            v
        Vector Database (Qdrant)
    |
    v
LLM Response Generation
    |
    v
Final Answer
