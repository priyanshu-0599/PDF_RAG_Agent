# Architecture

1. **Ingestion Pipeline**: `ingestion_pipeline.py` loads PDFs from a directory, chunks them, and stores embeddings in Chroma.
2. **Backend Logic**:
   - `backend/vector_store.py`: Centralized initialization for embeddings and vector store.
   - `backend/core.py`: Synchronous RAG agent (used by Streamlit).
   - `backend/core1.py`: Alternative async streaming agent with LangGraph.
3. **Frontend**: `main.py` provides the Streamlit chat interface.
