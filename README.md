# RAG-Orchestrator

A professional-grade workflow for Retrieval-Augmented Generation (RAG) combining **LangChain**, **LangGraph**, and **Transformers**.  
Includes keyword extraction, dynamic knowledge retrieval, query rewriting, ranking, prompt construction, task routing, and embeddings management.

Used real knowledge reports from mckinsey

## Features

- Keyword extraction + embeddings
- Knowledge retrieval & dynamic KB updates
- Cross-encoder ranking with fallback handling
- Query rewriting and iterative reranking
- Task type detection & LLM routing
- Embeddings storage & explainability

## Architecture

Four workflow diagrams:

1. LangChain Basic

   It demonstrates a minimal Retrieval-Augmented Generation (RAG) pipeline using LangChain and Ollama LLMs.
   It processes a McKinsey Technology Trends report (100+ pages), splits it into manageable chunks, generates multiple query variations, retrieves relevant context from a Chroma vector store, constructs prompts, detects task type, routes to the appropriate agent, and returns answers while storing new embeddings.
   This workflow is ideal as a foundation RAG pipeline, showcasing PDF processing, vector search, and multi-agent orchestration before adding advanced features like iterative reranking or hybrid retrieval.

   
   Streamlit version
   ![alt text](./images/2.png)
   ![alt text](./images/1.png)

2. LangGraph Basic
3. LangChain + Senior-Level Concepts
4. LangGraph + Senior-Level Concepts

## Goal

Provide a modular, production-ready orchestration pattern for LLM-based applications.
