"""Module handles the ingestion pipeline for PDF documents, including loading data, splitting text, and indexing into a vector store for RAG applications."""

import asyncio
import os

import certifi
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters.character import RecursiveCharacterTextSplitter

from backend.vector_store import get_vector_store
from data_loader import data_load
from logger import Colors, log_error, log_header, log_info, log_success, log_warning

load_dotenv()
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

vector_store = get_vector_store()
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


async def index_documents(documents: list[Document], batch_size: int = 10):
    """Indexes the provided list of documents into the vector store asynchronously in batches."""
    log_header("VECTOR STORAGE PHASE")
    log_info("VectorStore Indexing: Preparing to add to vector-store.", Colors.DARKCYAN)
    batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ]

    async def add_batch(batch: list[Document], batch_num: int):
        try:
            await vector_store.aadd_documents(batch)
            log_success(
                f"VectorStore Indexing: Successfully added batch {batch_num}/{len(batches)} ({len(batch)} documents)."
            )
        except Exception as e:
            log_error(f"VectorStore Indexing: Failed to add batch {batch_num} - {e}")
            return False
        return True

    tasks = [add_batch(batch, i) for i, batch in enumerate(batches, 1)]
    indexing_result = await asyncio.gather(*tasks, return_exceptions=True)
    successful = sum(1 for res in indexing_result if res is True)
    if successful == len(batches):
        log_success(
            f"VectorStore Indexing: All batches added successfully ({successful}/{len(batches)})"
        )
    else:
        log_warning(
            f"VectorStore Indexing: Processed ({successful}/{len(batches)}) batches successfully"
        )


async def main():
    """Run the complete document ingestion pipeline, including loading, chunking, and indexing documents."""
    log_header("DOCUMENT INGESTION PIPELINE")
    log_info(
        f"Documents Loader: Starting to load documents from directory: {os.environ.get('PDF_DIRECTORY', '')}"
    )
    all_docs = await data_load(path=os.environ.get("PDF_DIRECTORY", ""))
    log_success(
        f"Documents Loader: Successfully loaded {len(all_docs)} documents from directory."
    )
    log_header("DOCUMENTATION CHUNKING PHASE")
    log_info(
        f"Text Splitter: Processing {len(all_docs)} documents with {CHUNK_SIZE} chunk size and {CHUNK_OVERLAP} chunk overlap."
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    splitted_docs = text_splitter.split_documents(all_docs)
    log_success(
        f"Text Splitter: Created {len(splitted_docs)} chunks from {len(all_docs)} documents."
    )
    await index_documents(splitted_docs, batch_size = 5)

    log_header("PIPELINE COMPLETE")
    log_success("Documentation ingestion pipeline finished successfully.")
    log_info("Summary", Colors.BOLD)
    log_info(f" * Documents extracted: {len(all_docs)}")
    log_info(f" * Chunks created: {len(splitted_docs)}")


if __name__ == "__main__":
    asyncio.run(main())
