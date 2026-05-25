# Project Overview

A Retrieval-Augmented Generation (RAG) system for intelligent querying of PDF documents using LangChain, AstraDB, NVIDIA AI Endpoints, and Streamlit.

This project provides a complete pipeline to transform static PDF documents into an interactive, AI-powered knowledge base. It features asynchronous document ingestion, semantic search with Maximal Marginal Relevance (MMR), and a modern chat interface with source citations.

## Main Technologies

- **Language**: Python 3.14+
- **Package Manager**: `uv`
- **Orchestration**: LangChain & LangGraph
- **Vector Database**: AstraDB (DataStax)
- **Embeddings**: NVIDIA AI Endpoints
- **LLM**: NVIDIA AI Endpoints (ChatNVIDIA)
- **Frontend**: Streamlit
- **PDF Parsing**: PyMuPDF
