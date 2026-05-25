# PDF RAG Agents

A high-performance Retrieval-Augmented Generation (RAG) system for intelligent querying of PDF documents. Built with LangChain, AstraDB, NVIDIA AI Endpoints, and Streamlit.

## 🚀 Overview

PDF RAG Agents transforms your static PDF documents into an interactive knowledge base. It leverages enterprise-grade tools to provide accurate, context-aware answers with full source citations.

- **Intelligent Retrieval**: Uses AstraDB's vector search capabilities for high-speed document retrieval.
- **NVIDIA AI Power**: Utilizes NVIDIA AI Endpoints for state-of-the-art embeddings and chat models.
- **Interactive UI**: A sleek multi-page Streamlit interface for seamless document ingestion and conversation.
- **Async Ingestion**: High-performance, parallel document processing and indexing with a dedicated management UI.

## 🏗 Architecture

```mermaid
graph TD
    A[PDF Documents] --> B[Ingestion Pipeline]
    B --> C{Chunking & Embedding}
    C --> D[NVIDIA Embeddings]
    D --> E[AstraDB Vector Store]
    
    F[User Query] --> G[Streamlit Interface]
    G --> H[RAG Agent]
    H --> I[Vector Search]
    I --> E
    E --> J[Relevant Context]
    J --> K[NVIDIA Chat Model]
    K --> L[Response with Citations]
    L --> G
```

## 📂 Project Structure

```text
PDF_RAG_Agents/
├── main.py                # Streamlit entry point (Navigation)
├── chatbot_ui.py          # Chat interface page logic
├── ingestion_ui.py        # Document ingestion UI page logic
├── ingestion_pipeline.py  # Asynchronous document ingestion & indexing
├── data_loader.py         # Async PDF loading & parsing
├── logger.py              # Custom colored logging utilities
├── backend/
│   ├── core.py            # Synchronous RAG agent (for Streamlit)
│   ├── core1.py           # Asynchronous streaming agent (LangGraph-based)
│   └── vector_store.py    # Centralized AstraDB & NVIDIA initialization
├── docs/                  # Detailed technical documentation
└── PDFs/                  # Default directory for source documents
```

## 🛠 Prerequisites

- **Python**: 3.12 or higher
- **uv**: Fast Python package manager ([Installation Guide](https://docs.astral.sh/uv/getting-started/installation/))
- **NVIDIA AI API Key**: Obtain from [NVIDIA Build](https://build.nvidia.com/)
- **AstraDB Account**: Database endpoint and application token from [DataStax Astra](https://astra.datastax.com/)

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone <repository-url>
cd PDF_RAG_Agents
```

### 2. Install dependencies
```bash
uv sync
```

### 3. Configure Environment Variables
Create a `.env` file in the root directory and populate it:
```env
# NVIDIA Configuration
NVIDIA_API_KEY=nvapi-xxxx
NVIDIA_EMBEDDING_MODEL=nvidia/xxxx
NVIDIA_CHAT_MODEL=xxxx

# AstraDB Configuration
ASTRA_DB_COLLECTION_NAME=RAG_Documents
ASTRA_DB_API_ENDPOINT=https://xxxx-region.apps.astra.datastax.com
ASTRA_DB_APPLICATION_TOKEN=AstraCS:xxxx

# Application Settings
PDF_DIRECTORY=./PDFs
CHUNK_SIZE=500
CHUNK_OVERLAP=50
```

## 📖 Usage

### 1. Launch the Web Interface
Start the multi-page Streamlit application:
```bash
uv run streamlit run main.py
```
Access the UI at `http://localhost:8501`.

### 2. Ingest Documents
You can ingest documents in two ways:
- **Web UI**: Navigate to the **"PDF Data Upload"** page in the Streamlit app, enter your PDF directory path, and click "Start Ingestion".
- **CLI**: Place your PDF files in the `./PDFs` directory and run:
  ```bash
  uv run python ingestion_pipeline.py
  ```

### 3. Chat with Documents
Navigate to the **"Home Page"** in the Streamlit app to start a conversation with your ingested documents.

## 🧪 Development Conventions

- **Type Safety**: All functions include Python type hints.
- **Logging**: Use `logger.py` for consistent, leveled output.
- **Concurrency**: `ingestion_pipeline.py` uses `asyncio` for parallel API operations.
- **Package Management**: Always use `uv` for dependency and environment management.

## 📜 Documentation

For more in-depth information, refer to the `docs/` folder:
- [Architecture](docs/architecture.md)
- [Conventions](docs/conventions.md)
- [Setup Guide](docs/setup.md)
- [File Structure](docs/structure.md)

---
*Last Updated: May 2026*

