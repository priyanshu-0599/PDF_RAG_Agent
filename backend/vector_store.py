"""Shared vector store and embeddings model initialization."""

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_astradb.vectorstores import AstraDBVectorStore
from langchain_nvidia_ai_endpoints.embeddings import NVIDIAEmbeddings

from logger import log_info, log_success

load_dotenv()
DIMENSIONS = 2048  # Default dimensions for NVIDIA embeddings

@lru_cache
def get_embeddings_model() -> NVIDIAEmbeddings:
    """Get the NVIDIA embeddings model as a singleton."""
    log_info("Initializing NVIDIA Embeddings model...")
    model = NVIDIAEmbeddings(
        model=os.environ["NVIDIA_EMBEDDING_MODEL"],
        dimensions=DIMENSIONS,
    )
    log_success("NVIDIA Embeddings model initialized.")
    return model


@lru_cache
def get_vector_store() -> AstraDBVectorStore:
    """Get the AstraDB vector store instance as a singleton."""
    log_info(
        f"Connecting to AstraDB collection: {os.environ['ASTRA_DB_COLLECTION_NAME']}..."
    )
    vector_store = AstraDBVectorStore(
        collection_name=os.environ["ASTRA_DB_COLLECTION_NAME"],
        embedding=get_embeddings_model(),
        api_endpoint=os.environ["ASTRA_DB_API_ENDPOINT"],
        token=os.environ["ASTRA_DB_APPLICATION_TOKEN"],
    )
    log_success("Connected to AstraDB vector store.")
    return vector_store


# Validate required environment variables
required_env_vars = [
    "NVIDIA_EMBEDDING_MODEL",
    "NVIDIA_CHAT_MODEL",
    "ASTRA_DB_COLLECTION_NAME",
    "ASTRA_DB_API_ENDPOINT",
    "ASTRA_DB_APPLICATION_TOKEN",
    "PDF_DIRECTORY",
]

missing = [v for v in required_env_vars if v not in os.environ]
if missing:
    raise OSError(f"Missing environment variables: {missing}")
