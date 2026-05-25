# Key Files & Directories

- `main.py`: Streamlit application entry point (Multi-page navigation).
- `chatbot_ui.py`: Logic and UI for the chat interface page.
- `ingestion_ui.py`: Logic and UI for the document upload and ingestion page.
- `backend/`: Core RAG logic and centralized vector store configuration.
  - `core.py`: Synchronous RAG agent implementation.
  - `core1.py`: Asynchronous streaming agent implementation (LangGraph).
  - `vector_store.py`: Singleton factory for NVIDIA embeddings and AstraDB connection.
- `ingestion_pipeline.py`: Asynchronous script to process and index PDF documents into AstraDB.
- `data_loader.py`: Asynchronous PDF parsing utilities using PyMuPDF.
- `logger.py`: Custom colored console logging utilities.
- `PDFs/`: Default directory for source documents.
- `.env`: Environment variables for NVIDIA and AstraDB (not committed).
