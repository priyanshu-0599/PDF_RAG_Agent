# Building and Running

## Prerequisites

- [Ollama](https://ollama.com/) installed and running.
- [uv](https://github.com/astral-sh/uv) installed.

## Setup

1. **Pull Models**:
   ```bash
   ollama pull mistral
   ollama pull nomic-embed-text
   ```
2. **Sync Dependencies**:
   ```bash
   uv sync
   ```
3. **Environment Configuration**:
   Create a `.env` file based on the following:
   ```env
   OLLAMA_LLM_MODEL=mistral
   OLLAMA_EMBEDDING_MODEL=nomic-embed-text
   CHROMA_DB_COLLECTION_NAME=pdf_documents
   EMBEDDING_PERSISTENT_DIRECTORY=./chroma_data
   PDF_DIRECTORY=./PDFs
   ```

## Execution

1. **Index Documents**:
   Place your PDFs in the `./PDFs` directory, then run:
   ```bash
   python ingestion_pipeline.py
   ```
2. **Start UI**:
   ```bash
   streamlit run main.py
   ```
