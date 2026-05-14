# PDF RAG Agents

A sophisticated Retrieval-Augmented Generation (RAG) system that transforms PDF documents into an intelligent query-answering platform using LangChain, Chroma vector database, and Ollama language models.

## Overview

PDF RAG Agents enables you to:
- **Load PDF documents** from your file system and parse them efficiently
- **Index documents** into a vector database for fast semantic search
- **Query documents** using natural language with AI-powered responses
- **View source citations** to trace where answers come from
- **Interactive chat interface** powered by Streamlit

## Features

✨ **Key Capabilities:**
- **PDF Processing**: Automatic loading and parsing of PDF files using PyMuPDF
- **Semantic Search**: Vector embeddings-based retrieval for contextually relevant results
- **RAG Pipeline**: Combines retrieved documents with LLM responses for accurate answers
- **Source Tracking**: Displays document sources for every answer
- **Async Operations**: Non-blocking document loading and indexing
- **Ollama Integration**: Uses local/remote Ollama models for embeddings and LLM inference
- **Streamlit UI**: Clean, user-friendly web interface for document querying

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Streamlit Web Interface                       │
│                      (main.py)                                   │
└────────────────────────┬────────────────────────────────────────┘
                         │
         ┌───────────────┼───────────────┐
         │               │               │
    ┌────▼────┐    ┌────▼────┐    ┌───▼──────┐
    │ User    │    │ Retrieve │    │ Format   │
    │ Query   │    │ Context  │    │ Response │
    └─────────┘    └────┬─────┘    └──────────┘
                        │
         ┌──────────────▼──────────────┐
         │   Vector Store (Chroma)      │
         │   + Ollama Embeddings        │
         └──────────────┬───────────────┘
                        │
         ┌──────────────▼──────────────┐
         │   LLM Model (Ollama)         │
         └──────────────────────────────┘
         
Ingestion Pipeline:
    PDFs → Load → Split Chunks → Embed → Index → Vector Store
```

## Project Structure

```
pdf-rag-agents/
├── main.py                          # Streamlit application entry point
├── backend/
│   ├── core.py                     # RAG pipeline logic & LLM agent
│   ├── core1.py                    # Alternative/backup core implementation
│   └── __init__.py
├── data_loader.py                  # PDF document loading utilities
├── ingestion_pipeline.py           # Document indexing & embedding pipeline
├── logger.py                       # Colored logging utilities
├── pyproject.toml                  # Project metadata and dependencies
└── README.md                       # This file
```

## Prerequisites

- **Python**: 3.12 or higher
- **Ollama**: Running locally or accessible remotely
  - Required models configured via environment variables:
    - `OLLAMA_EMBEDDING_MODEL`: Model for generating embeddings (e.g., `nomic-embed-text`)
    - `OLLAMA_LLM_MODEL`: Model for generating responses (e.g., `mistral`, `llama2`)

## Installation

### 1. Clone or set up the project

```bash
cd pdf-rag-agents
```

### 2. Install dependencies with `uv`

Ensure [`uv`](https://docs.astral.sh/uv/) is installed, then run:

```bash
uv sync
```

This will create a virtual environment and install all project dependencies automatically from `pyproject.toml`.

## Configuration

Create a `.env` file in the project root with the following variables:

```env
# Ollama Configuration
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
OLLAMA_LLM_MODEL=mistral
OLLAMA_EMBEDDING_DIMENSIONS=2048

# Chroma Vector Store Configuration
CHROMA_DB_COLLECTION_NAME=pdf_documents
EMBEDDING_PERSISTENT_DIRECTORY=./chroma_data

# PDF Documents Directory
PDF_DIRECTORY=./data/pdfs
```

## Usage

### 1. Prepare PDF Documents

Place your PDF files in the directory specified by `PDF_DIRECTORY`:

```bash
mkdir -p ./data/pdfs
# Copy your PDF files here
cp your_documents/*.pdf ./data/pdfs/
```

### 2. Index Documents (One-time setup)

Run the ingestion pipeline to load and index your PDFs:

```bash
python ingestion_pipeline.py
```

This will:
- Load all PDFs from the configured directory
- Split documents into chunks (default: 500 tokens with 50 token overlap)
- Generate embeddings using Ollama
- Store vectors in Chroma vector database

### 3. Start the Interactive Chat Interface

```bash
streamlit run main.py
```

The interface will open in your browser (usually `http://localhost:8501`).

**Features in the UI:**
- **Chat History**: View conversation history
- **Clear Chat Button**: Reset session and start fresh
- **Source View**: Expand any response to see source documents

## Core Modules

### `main.py` - Streamlit Application
- Web interface for document querying
- Chat message management
- Source display and formatting
- Error handling and user feedback

### `backend/core.py` - RAG Pipeline
- Retrieval agent with tool definitions
- Document retrieval from vector store (using MMR search)
- LLM-based answer generation
- Source citation extraction

### `data_loader.py` - Document Loading
- Asynchronous PDF loading
- PyMuPDF-based parsing
- Support for batch document processing

### `ingestion_pipeline.py` - Indexing Pipeline
- Document chunking with recursive text splitter
- Batch embedding generation
- Vector store indexing
- Comprehensive logging of indexing process

### `logger.py` - Logging Utilities
- Colored console output
- Log types: info, success, error, warning, header
- Enhanced readability for long-running operations

### Chunk Configuration
- `chunk_size`: 500 tokens per document chunk
- `chunk_overlap`: 50 tokens overlap between chunks

## API Reference

### Key Functions

#### `data_load(path: str) -> list[Document]`
Loads and parses PDF documents from a directory.

#### `index_documents(documents: list[Document], batch_size: int = 50) -> None`
Indexes documents into the Chroma vector store in batches.

#### `retrieve_context(query: str, k: int = 4) -> Tuple[str, list[Document]]`
Retrieves relevant documents using MMR (Maximal Marginal Relevance) search.

#### `run_llm(query: str) -> dict[str, Any]`
Runs the complete RAG pipeline to answer a query.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_EMBEDDING_MODEL` | - | Ollama embedding model name |
| `OLLAMA_LLM_MODEL` | - | Ollama LLM model name |
| `OLLAMA_EMBEDDING_DIMENSIONS` | 2048 | Vector dimension size (optional) |
| `CHROMA_DB_COLLECTION_NAME` | pdf_documents | Vector store collection name |
| `EMBEDDING_PERSISTENT_DIRECTORY` | ./chroma_data | Path to persistent vector store |
| `PDF_DIRECTORY` | ./data/pdfs | Directory containing PDF documents |

## Troubleshooting

### Issue: "Model not found" error
**Solution**: Ensure Ollama is running and the model is pulled:
```bash
ollama pull nomic-embed-text
ollama pull mistral
```

### Issue: PDF loading fails
**Solution**: Verify PDFs are valid and in the configured directory. Check logs for specific parsing errors.

### Issue: Vector store errors
**Solution**: Delete the persistent directory and re-index:
```bash
rm -rf ./chroma_data
python ingestion_pipeline.py
```

### Issue: Streamlit connection refused
**Solution**: Ensure the ingestion pipeline completed successfully and the vector store exists before running the UI.

## Performance Considerations

- **Batch Indexing**: Documents are indexed in batches (default: 50) to manage memory usage
- **MMR Search**: Uses Maximal Marginal Relevance for diverse, relevant results
- **Chunk Size**: 500 tokens balances context depth with retrieval speed
- **Async Operations**: Non-blocking I/O for improved responsiveness

## Dependencies

- **langchain** - Framework for building LLM applications
- **langchain-chroma** - Vector store integration
- **langchain-ollama** - Ollama model integration
- **langchain-community** - Community integrations (PDF loading)
- **langchain-text-splitters** - Document chunking utilities
- **pymupdf** - PDF parsing library
- **streamlit** - Web UI framework
- **python-dotenv** - Environment variable management

## Development

### Running Tests
```bash
# Currently no test suite - contributions welcome!
```

### Code Style
Code follows Python best practices with:
- Type hints for function signatures
- Comprehensive docstrings
- Async/await for I/O operations

## Future Enhancements

- [ ] Web UI for PDF upload
- [ ] Multi-document comparison
- [ ] Conversation memory across sessions
- [ ] Support for additional file formats (DOCX, TXT)
- [ ] Fine-tuning on domain-specific documents
- [ ] API endpoint for programmatic access
- [ ] Test suite and CI/CD pipeline

## License

This project is provided as-is for educational and commercial use.

## Support

For issues, questions, or contributions, please create an issue or contact the development team.

---

**Last Updated**: April 2026  
**Version**: 0.1.0
