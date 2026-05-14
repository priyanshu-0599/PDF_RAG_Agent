"""Shared vector store and embeddings model initialization."""

import os

from dotenv import load_dotenv
from langchain_chroma.vectorstores import Chroma
from langchain_ollama.embeddings import OllamaEmbeddings

load_dotenv()


def get_embeddings_model():
    """Get the Ollama embeddings model."""
    dimensions = int(os.environ.get("OLLAMA_EMBEDDING_DIMENSIONS", 2048))
    return OllamaEmbeddings(
        model=os.environ["OLLAMA_EMBEDDING_MODEL"],
        dimensions=dimensions,
        validate_model_on_init=True,
    )


def get_vector_store():
    """Get the Chroma vector store instance."""
    return Chroma(
        collection_name=os.environ["CHROMA_DB_COLLECTION_NAME"],
        embedding_function=get_embeddings_model(),
        persist_directory=os.environ["EMBEDDING_PERSISTENT_DIRECTORY"],
    )


# Validate required environment variables
required_env_vars = [
    "OLLAMA_EMBEDDING_MODEL",
    "OLLAMA_LLM_MODEL",
    "CHROMA_DB_COLLECTION_NAME",
    "EMBEDDING_PERSISTENT_DIRECTORY",
    "PDF_DIRECTORY",
]

missing = [v for v in required_env_vars if v not in os.environ]
if missing:
    raise OSError(f"Missing environment variables: {missing}")
