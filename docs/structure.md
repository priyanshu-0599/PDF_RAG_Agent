# Key Files & Directories

- `main.py`: Streamlit application entry point.
- `backend/`: Core RAG logic and vector store configuration.
- `ingestion_pipeline.py`: Script to process and index PDF documents.
- `data_loader.py`: PDF parsing utilities using PyMuPDF.
- `logger.py`: Colored console logging utilities.
- `constants.py`: Configuration constants (Note: currently inconsistent with `ingestion_pipeline.py`).
- `PDFs/`: Default directory for source documents.
- `embeddings_chroma/`: Default persistence directory for ChromaDB.
