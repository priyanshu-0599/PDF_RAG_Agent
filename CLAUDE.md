# PDF RAG Agents

A Retrieval-Augmented Generation (RAG) system that transforms PDF documents into an intelligent query-answering platform using LangChain, Chroma vector database, and Ollama LLMs.

## Tech Stack

- **Language**: Python 3.14+
- **Package Manager**: `uv` (use `uv sync`, `uv add`, `uv run`)
- **Framework**: LangChain (with LangGraph for agent orchestration)
- **Vector Database**: Chroma (`langchain-chroma`)
- **LLM/Embeddings**: Ollama (`langchain-ollama`)
- **UI**: Streamlit
- **PDF Parsing**: PyMuPDF (`pymupdf`)
- **Logging**: Custom colored logger (`logger.py`)

## Project Structure

```
pdf-rag-agents/
├── main.py                    # Streamlit web interface entry point
├── backend/
│   ├── __init__.py
│   ├── core.py                # RAG pipeline (sync, currently used by main.py)
│   ├── core1.py               # Alternative RAG pipeline (async streaming)
│   └── vector_store.py        # Chroma vector store initialization
├── data_loader.py             # PDF loading with PyMuPDF
├── ingestion_pipeline.py      # Document chunking and indexing pipeline
├── constants.py               # Config constants (chunk_size, chunk_overlap)
├── logger.py                  # Colored console logging utilities
├── pyproject.toml             # Project metadata and dependencies
├── .env                       # Environment variables (gitignored)
└── CLAUDE.md                  # This file
```

## Environment Configuration

Create a `.env` file in the project root with these variables:

```env
OLLAMA_LLM_MODEL=mistral
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
CHROMA_DB_COLLECTION_NAME=pdf_documents
EMBEDDING_PERSISTENT_DIRECTORY=./chroma_data
PDF_DIRECTORY=./PDFs
```

**Prerequisites**: Ollama must be installed and running. Pull required models:
```bash
ollama pull nomic-embed-text
ollama pull mistral
```

Environment variables are validated at import time in `backend/vector_store.py`.

## Development Workflows

### Install Dependencies
```bash
uv sync
```

### Index PDF Documents (One-time or after adding new PDFs)
```bash
python ingestion_pipeline.py
```
This loads PDFs from `PDF_DIRECTORY`, splits them into chunks, generates embeddings, and stores them in Chroma.

### Run the Web Interface
```bash
streamlit run main.py
```
Opens at `http://localhost:8501`.

## Coding Conventions

- **Type Hints**: Always use Python type hints for function signatures
- **Async/Await**: Use `async/await` for I/O-bound operations where supported
- **Logging**: Use the custom `logger` module (`log_info`, `log_success`, `log_error`, `log_warning`, `log_header`) instead of `print()` in core logic
- **Error Handling**: Implement robust error handling in ingestion and RAG retrieval steps
- **Formatting**: Follow PEP 8. Use `ruff` for linting if available

## Important Notes

- **Two Core Implementations**: `backend/core.py` (sync, used by `main.py`) and `backend/core1.py` (async streaming with LangGraph events). The streaming version is not yet integrated into the UI.
- **Chunk Size Inconsistency**: `constants.py` defines `chunk_size=4000` and `chunk_overlap=200`, but `ingestion_pipeline.py` overrides these with `CHUNK_SIZE=500` and `CHUNK_OVERLAP=50`. Consider consolidating.
- **Vector Store**: Chroma persists to `EMBEDDING_PERSISTENT_DIRECTORY`. To reset: delete the directory and re-run `ingestion_pipeline.py`.
- **No Test Suite**: The project currently lacks tests. Use `pytest` when adding new features.
