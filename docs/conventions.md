# Development Conventions

- **Type Safety**: Always use Python type hints for function signatures.
- **Logging**: Use the custom `logger` module (`logger.py`) instead of `print()`.
  - Available: `log_info`, `log_success`, `log_error`, `log_warning`, `log_header`.
- **I/O Operations**: Use `async/await` for I/O-bound tasks in the ingestion pipeline and `core1.py`.
- **Package Management**: Use `uv` commands (`uv sync`, `uv add`, `uv run`) to maintain the environment.
- **Error Handling**: Implement robust try/except blocks, especially around vector store and LLM interactions.
