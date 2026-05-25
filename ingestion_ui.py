"""Ingestion UI for PDF RAG Agents."""
import asyncio
import os

import streamlit as st

from ingestion_pipeline import run_ingestion_pipeline


def ingestion_page():
    """Streamlit page for uploading PDF documents and running the ingestion pipeline."""
    st.title("PDF Data Upload")
    st.markdown(
        "Enter the path to your PDF directory to process and index documents for the RAG system."
    )

    # Use session state to persist the directory path if needed
    if "pdf_dir" not in st.session_state:
        st.session_state.pdf_dir = ""

    pdf_dir = st.text_input(
        "PDF Directory Path",
        value=st.session_state.pdf_dir,
        placeholder="e.g., D:/PDFs",
    )
    st.session_state.pdf_dir = pdf_dir

    if st.button("Start Ingestion", type="primary"):
        if not pdf_dir:
            st.error("Please provide a valid directory path.")
        elif not os.path.isdir(pdf_dir):
            st.error(f"The path '{pdf_dir}' is not a valid directory.")
        else:
            with st.status("Ingesting documents...", expanded=True) as status:
                try:
                    # Run the async ingestion pipeline
                    # Note: In a Streamlit environment, we use asyncio.run if not already in a loop
                    num_docs, num_chunks = asyncio.run(run_ingestion_pipeline(pdf_dir))

                    if num_docs > 0:
                        status.update(
                            label="Ingestion Complete!", state="complete", expanded=False
                        )
                        st.success(
                            f"Successfully processed {num_docs} documents into {num_chunks} chunks."
                        )
                    else:
                        status.update(label="No documents found.", state="error")
                        st.warning(
                            "No PDF documents were found in the specified directory."
                        )
                except Exception as e:
                    status.update(label="Ingestion Failed", state="error")
                    st.error(f"An error occurred during ingestion: {e}")


if __name__ == "__main__":
    st.set_page_config("PDF Data Upload", layout="centered", page_icon="📂")
    ingestion_page()
