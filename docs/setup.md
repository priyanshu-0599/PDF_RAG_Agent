# Building and Running

## Prerequisites

- [NVIDIA API Key](https://build.nvidia.com/) for AI Endpoints.
- [AstraDB Account](https://astra.datastax.com/) and a vector-enabled database.
- [uv](https://github.com/astral-sh/uv) installed.

## Setup

1. **Sync Dependencies**:
   ```bash
   uv sync
   ```
2. **Environment Configuration**:
   Create a `.env` file based on the following:
   ```env
   # NVIDIA AI Endpoints
   NVIDIA_API_KEY=nvapi-xxxx
   NVIDIA_CHAT_MODEL=deepseek-ai/deepseek-v4-flash
   NVIDIA_EMBEDDING_MODEL=nvidia/llama-nemotron-embed-1b-v2

   # AstraDB
   ASTRA_DB_COLLECTION_NAME=pdf_rag
   ASTRA_DB_API_ENDPOINT=https://xxxx-region.apps.astra.datastax.com
   ASTRA_DB_APPLICATION_TOKEN=AstraCS:xxxx

   # Application
   PDF_DIRECTORY=./PDFs
   ```

## Execution

1. **Index Documents**:
   You can index documents in two ways:
   - **CLI**: Place your PDFs in the `./PDFs` directory, then run:
     ```bash
     uv run python ingestion_pipeline.py
     ```
   - **Web UI**: Start the application (see below) and navigate to the **"PDF Data Upload"** page.

2. **Start UI**:
   ```bash
   uv run streamlit run main.py
   ```
