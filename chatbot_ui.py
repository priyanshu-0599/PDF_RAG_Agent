"""Chat Interface for PDF RAG Agents."""

from typing import Any

import streamlit as st

from backend.core import run_llm
from logger import log_error, log_info, log_success, log_warning


def format_sources(context_docs: list[Any]) -> list[str]:
    """Extract and format source information from retrieved documents.

    Args:
        context_docs (list[Any]): List of document objects with metadata containing source information.

    Returns:
        list[str]: List of formatted source identifiers or 'Unknown' if source is unavailable.

    """
    sources = set()
    for doc in context_docs or []:
        if hasattr(doc, "metadata"):
            source = doc.metadata.get("source")
            if source:
                sources.add(str(source))

    return list(sources) if sources else ["Unknown"]


def display_message(msg: dict[str, Any]):
    """Render a single chat message with optional sources."""
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for i, s in enumerate(msg["sources"], 1):
                    st.markdown(f"{i}. {s}")


def handle_llm_response(prompt: str):
    """Process the user prompt, calls LLM, and updates session state."""
    st.session_state.messages.append({"role": "user", "content": prompt, "sources": []})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving documents and generating answer.."):
                result: dict[str, Any] = run_llm(prompt, chat_history=st.session_state.messages)
                answer = str(result.get("answer", "")).strip() or "No answer returned."
                sources = format_sources(result.get("context", []))

            st.markdown(answer)
            if sources:
                with st.expander("Sources"):
                    for i, s in enumerate(sources, 1):
                        st.markdown(f"{i}. {s}")

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
            log_success(
                f"Generated response for query: {prompt[:50]}... (sources: {len(sources)})"
            )
        except Exception as e:
            log_error(
                f"Failed to generate response for query: {prompt[:50]}... Error: {e!s}"
            )
            st.error("Failed to generate a response")
            st.exception(e)


def chat_page():
    """Render the Home Page / Chat Interface."""
    st.title("proCS AI Search - Chat Interface")
    log_info("ProCS AI Search chat page loaded")

    # Sidebar management
    with st.sidebar:
        st.subheader("Session")
        if st.button("Clear Chat", use_container_width=True):
            log_info("Chat session cleared by user")
            st.session_state.pop("messages", None)
            st.rerun()

    # Session state initialization
    if "messages" not in st.session_state:
        log_info("Initializing new chat session")
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Ask me anything about your PDF documentation. I'll retrieve relevant context and cite sources.",
                "sources": [],
            }
        ]

    # Display history
    for msg in st.session_state.messages:
        display_message(msg)

    # Input handling
    prompt = st.chat_input("Ask a question about your PDF documentation.")
    if prompt:
        prompt = prompt.strip()
        if not prompt:
            st.warning("Please enter a valid question.")
            log_warning("User submitted empty prompt")
            st.stop()
        log_info(f"Processing user query: {prompt[:50]}...")
        handle_llm_response(prompt)


if __name__ == "__main__":
    st.set_page_config(
        page_title="proCS AI Search - Chat", page_icon="📚", layout="centered"
    )
    log_success("ProCS AI Search application started")
    chat_page()
