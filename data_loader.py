"""Load and parse PDF documents from the file system.

This module provides utilities for loading PDF files from a specified directory
and parsing them into LangChain document objects for use in RAG (Retrieval-Augmented
Generation) workflows.
"""
# import asyncio

from langchain_community.document_loaders import FileSystemBlobLoader
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers.pdf import PyMuPDFParser
from langchain_core.documents import Document

from logger import log_error, log_info, log_success


async def data_load(path: str) -> list[Document]:
    """Load and parse all PDF documents from a specified directory.

    Asynchronously loads all PDF files from the given directory path and converts
    them into LangChain Document objects using PyMuPDF for parsing.

    Args:
        path (str): The directory path containing PDF files to load.

    Returns:
        list[Document]: A list of LangChain Document objects parsed from the PDF files.

    """
    try:
        log_info(f"Data Loader: Starting to load PDFs from {path}")
        loader = GenericLoader(
            blob_loader=FileSystemBlobLoader(path=path, glob="*.pdf"),
            blob_parser=PyMuPDFParser(mode="single"),
        )
        docs = [doc async for doc in loader.alazy_load()]
        log_success(f"Data Loader: Successfully loaded {len(docs)} documents.")
        return docs
    except Exception as e:
        log_error(f"Data Loader: Failed to load documents from {path} - {e}")
        return []


# # Test Loader
# async def main():
#     """Show example usage of the data_load function."""
#     documents = await data_load(path="./PDFs")
#     print(f"Loaded {len(documents)} documents.")
#     for doc in documents:  # Print metadata and content length for the first 2 documents
#         print(f"Document: {doc.metadata.get('source', 'Unknown')} - {len(doc.page_content)} characters")

# if __name__ == "__main__":
#     asyncio.run(main())
