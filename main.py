"""Streamlit application for LangChain documentation RAG assistant.

This application provides an interactive interface to query LangChain documentation
using Retrieval-Augmented Generation (RAG) with context-aware responses and source citations.
"""
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from backend.core import run_llm

load_dotenv()


def format_sources(context_docs: list[Any]):
    """Extract and format source information from retrieved documents.

    Args:
        context_docs (list[Any]): List of document objects with metadata containing source information.

    Returns:
        list[str]: List of formatted source identifiers or 'Unknown' if source is unavailable.

    """
    return [
        str(meta.get("source") or "Unknown")
        for doc in (context_docs or [])
        if (meta := (getattr(doc, "metadata", None) or {})) is not None
    ]


st.set_page_config("PDF Documentation Helper", layout="centered")
st.title("PDF Documentation Helper")

with st.sidebar:
    st.subheader("Session")
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.pop("messages", None)
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Ask me anything about your PDF documentation. I'll retrieve relevant context and cite sources.",
            "sources": [],
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for i, s in enumerate(msg["sources"], 1):
                    st.markdown(f"{i}-{s}")

prompt = st.chat_input("Ask a question about your PDF documentation.")


if prompt:
    prompt = prompt.strip()
    if not prompt:
        st.warning("Please enter a valid question.")
        st.stop()
    st.session_state.messages.append({"role": "user", "content": prompt, "sources": []})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving documents and generating answer.."):
                result: dict[str, Any] = run_llm(prompt)
                answer = str(result.get("answer", "")).strip() or "No answer returned."
                sources = format_sources(result.get("context", []))
            st.markdown(answer)
            if sources:
                with st.expander("Sources"):
                    for i, s in enumerate(sources, 1):
                        st.markdown(f"{i}-{s}")
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception as e:
            st.error("Failed to generate a response")
            st.exception(e)
