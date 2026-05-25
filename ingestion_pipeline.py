"""Module handles the ingestion pipeline for PDF documents, including loading data, splitting text, and indexing into a vector store for RAG applications."""

import asyncio
import os

import certifi
from dotenv import load_dotenv
from langchain_astradb.vectorstores import AstraDBVectorStore
from langchain_core.documents import Document
from langchain_text_splitters.character import RecursiveCharacterTextSplitter

from backend.vector_store import get_vector_store
from data_loader import data_load
from logger import Colors, log_error, log_header, log_info, log_success, log_warning

# Load environment variables
load_dotenv()

# SSL Configuration for enterprise environments
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

# Global Concurrency Limit for Vector Store Indexing
MAX_CONCURRENT_BATCHES = 5


async def index_documents(vector_store: AstraDBVectorStore, documents: list[Document], batch_size: int = 10):
    """Indexes the provided list of documents into the vector store asynchronously with concurrency control."""
    log_header("VECTOR STORAGE PHASE")
    log_info(f"VectorStore Indexing: Preparing to add {len(documents)} chunks to vector-store.", Colors.DARKCYAN)

    batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ]

    # Use semaphore to prevent overwhelming the API/Database
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_BATCHES)

    async def add_batch_with_limit(batch: list[Document], batch_num: int):
        async with semaphore:
            try:
                await vector_store.aadd_documents(batch)
                log_success(
                    f"VectorStore Indexing: Successfully added batch {batch_num}/{len(batches)} ({len(batch)} documents)."
                )
                return True
            except Exception as e:
                log_error(f"VectorStore Indexing: Failed to add batch {batch_num} - {e}")
                return False

    tasks = [add_batch_with_limit(batch, i) for i, batch in enumerate(batches, 1)]
    indexing_result = await asyncio.gather(*tasks, return_exceptions=True)

    successful = sum(1 for res in indexing_result if res is True)
    if successful == len(batches):
        log_success(
            f"VectorStore Indexing: All batches added successfully ({successful}/{len(batches)})"
        )
    else:
        log_warning(
            f"VectorStore Indexing: Completed ({successful}/{len(batches)}) batches successfully. Some batches failed."
        )


async def run_ingestion_pipeline(pdf_dir: str = ""):
    """Run the complete document ingestion pipeline with provided or environment-based configuration."""
    log_header("DOCUMENT INGESTION PIPELINE")

    # 1. Load Configuration
    if pdf_dir is None:
        pdf_dir = os.environ.get("PDF_DIRECTORY", "./PDFs")

    chunk_size = int(os.environ.get("CHUNK_SIZE", 500))
    chunk_overlap = int(os.environ.get("CHUNK_OVERLAP", 50))
    batch_size = int(os.environ.get("BATCH_SIZE", 10))

    # 2. Initialize Vector Store (Lazy Loading)
    log_info("Initializing Vector Store connection...")
    vector_store = get_vector_store()

    # 3. Load Documents
    log_info(f"Documents Loader: Scanning directory: {pdf_dir}")
    all_docs = await data_load(path=pdf_dir)
    if not all_docs:
        log_warning("Documents Loader: No documents found to process.")
        return 0, 0

    log_success(f"Documents Loader: Successfully loaded {len(all_docs)} documents.")

    # 4. Chunking Phase
    log_header("DOCUMENTATION CHUNKING PHASE")
    log_info(
        f"Text Splitter: Creating chunks with size={chunk_size}, overlap={chunk_overlap}."
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    splitted_docs = text_splitter.split_documents(all_docs)
    log_success(
        f"Text Splitter: Generated {len(splitted_docs)} chunks from {len(all_docs)} source documents."
    )

    # 5. Indexing Phase
    await index_documents(vector_store, splitted_docs, batch_size=batch_size)

    log_header("PIPELINE COMPLETE")
    log_success("Documentation ingestion pipeline finished successfully.")
    log_info("Summary", Colors.BOLD)
    log_info(f" * Documents extracted: {len(all_docs)}")
    log_info(f" * Chunks created:      {len(splitted_docs)}")
    log_info(f" * Batch size:          {batch_size}")

    return len(all_docs), len(splitted_docs)


if __name__ == "__main__":
    try:
        asyncio.run(run_ingestion_pipeline())
    except KeyboardInterrupt:
        log_warning("\nPipeline interrupted by user.")
    except Exception as e:
        log_error(f"Pipeline failed with unexpected error: {e}")
