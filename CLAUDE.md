# PDF RAG Agents - Gemini Context

A Retrieval-Augmented Generation (RAG) system for intelligent querying of PDF documents using LangChain, AstraDB, NVIDIA AI Endpoints, and Streamlit.

## 🛠 Foundational Mandates

### Development Conventions
- **Type Safety**: ALWAYS use Python type hints for all function signatures.
- **Logging**: Use the custom `logger` module (`logger.py`) instead of `print()`.
  - Available: `log_info`, `log_success`, `log_error`, `log_warning`, `log_header`.
- **Package Management**: Use `uv` exclusively (`uv sync`, `uv add`, `uv run`).
- **I/O Operations**: Use `async/await` for I/O-bound tasks in `ingestion_pipeline.py` and `backend/core1.py`.

### Architectural Roles
- `main.py`: Streamlit frontend (Sync).
- `backend/core.py`: Synchronous RAG agent (Streamlit-compatible).
- `backend/core1.py`: Asynchronous streaming agent (LangGraph-based).
- `backend/vector_store.py`: Centralized AstraDB & NVIDIA Embedding initialization.

### Critical Known Issues
- **Chunk Size Configuration**: Configuration is now centralized in `ingestion_pipeline.py` via environment variables.
- **UI Integration**: `backend/core1.py` (streaming) is now aligned with AstraDB but still needs frontend integration in `main.py`.

## 📚 Documentation Index

Refer to the `docs/` directory for exhaustive details:
- **[Project Overview](@./docs/overview.md)**: Goals and tech stack.
- **[Architecture](@./docs/architecture.md)**: Deep dive into system design.
- **[Setup & Execution](@./docs/setup.md)**: Installation and running.
- **[Development Conventions](@./docs/conventions.md)**: Full coding standards.
- **[Project Structure](@./docs/structure.md)**: File map.
- **[Known Limitations](@./docs/limitations.md)**: Roadmap and TODOs.

