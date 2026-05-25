# Architecture

1. **Ingestion Pipeline**: `ingestion_pipeline.py` loads PDFs from a directory, chunks them, and stores embeddings in AstraDB. This can be triggered via CLI or the dedicated UI.
2. **Backend Logic**:
   - `backend/vector_store.py`: Centralized factory for NVIDIA embeddings and AstraDB vector store (Singleton pattern).
   - `backend/core.py`: Synchronous RAG agent using LangGraph and NVIDIA AI Endpoints.
   - `backend/core1.py`: Asynchronous streaming agent using LangGraph and NVIDIA AI Endpoints.
3. **Frontend**: `main.py` serves as the entry point for a multi-page Streamlit interface, orchestrating `chatbot_ui.py` for conversation and `ingestion_ui.py` for document management.
