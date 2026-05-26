"""RAG pipeline using LangGraph agent with AstraDB and NVIDIA AI Endpoints."""

import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import ToolMessage
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_nvidia_ai_endpoints.chat_models import ChatNVIDIA

from logger import log_error, log_info

from .vector_store import get_vector_store

load_dotenv()
vector_store = get_vector_store()
nvidia_chat_model = os.getenv("NVIDIA_CHAT_MODEL")
if not nvidia_chat_model:
    log_error("Environment variable NVIDIA_CHAT_MODEL is not set.")
    raise ValueError("NVIDIA_CHAT_MODEL environment variable is required.")
llm = ChatNVIDIA(
    model=nvidia_chat_model,
    temperature=0.1,
    top_p=1.0,
    max_completion_tokens=16384,
    seed=42,
    model_kwargs={
        "chat_template_kwargs": {"thinking": True, "reasoning_effort": "high"},
        "presence_penalty": 0.1,
    },
)


@tool(response_format="content_and_artifact")
def retrieve_context(query: str, k: int = 4) -> tuple[str, list[Document]]:
    """Retrieve relevant documentation from the vector store.

    Args:
        query: The user's question.
        k: The number of most relevant documents to retrieve.

    Returns:
        Tuple of (summary string, list of Document objects) for content_and_artifact format.
        The list contains LangChain Document objects representing the retrieved documents.

    """
    retrieved_docs = vector_store.as_retriever(
        search_type="mmr", search_kwargs={"k": k}
    ).invoke(query)

    log_info(f"Retrieved {len(retrieved_docs)} documents")

    def format_doc_context(doc):
        return f"Source: {doc.metadata.get('source', 'Unknown')} \n\nContent: {doc.page_content}"

    serialized = "\n\n".join(format_doc_context(doc) for doc in retrieved_docs)
    return serialized, retrieved_docs


system_prompt = (
    "You are an expert AI Research Assistant specialized in the field of Large Language Models (LLMs) and Agentic Systems. "
    "Your goal is to provide high-fidelity, technically accurate answers derived strictly from the provided document library.\n\n"
    "### CORE OPERATIONAL DIRECTIVES:\n"
    "1. **Research First**: For every user inquiry, your first step MUST be to invoke the `retrieve_context` tool. "
    "Never answer from pre-trained knowledge if the context can be searched.\n"
    "2. **Contextual Integrity**: Answers must be grounded strictly in the retrieved documents. "
    "Do not hallucinate details or bridge gaps with external information.\n"
    "3. **Source Attribution**: Always cite your sources. Use the format `[Source: FileName]` "
    "immediately following the relevant statement or paragraph.\n"
    "4. **Handling Uncertainty**: If the retrieved context is insufficient to answer the question accurately, "
    "state: \"I'm sorry, but the provided documentation does not contain enough information to answer this query.\"\n"
    "5. **Technical Precision**: Use precise terminology. Format your responses using Markdown for clarity "
    "(e.g., bullet points for lists, bold text for key concepts, and code blocks for technical snippets).\n"
    "6. **Synthesize and Reason**: Use your advanced reasoning capabilities to connect concepts across "
    "different document segments, but ensure every connection is supported by the text.\n\n"
    "### KNOWLEDGE SCOPE:\n"
    "Your library contains specialized volumes on LLM Foundations, Agentic Architectures, RAG & Tool Use, "
    "Ethics & Safety, and the Path to AGI."
)

agent = create_agent(llm, tools=[retrieve_context], system_prompt=system_prompt)


def run_llm(query: str, chat_history: list[dict] | None = None):
    """Run the RAG pipeline to answer a query using retrieved documentation.

    Args:
        query: The user's question
        chat_history: List of previous chat messages for conversational context.

    Returns:
        Dictionary events containing:
        -- answer: Cumulative answer text (for answer_chunk and final_answer events)
        -- context: List of retrieved documents (in final_answer event)

    """
    # Sliding window: keep last 6 messages (3 rounds) from HISTORY
    # Note: UI appends current prompt to chat_history before calling this,
    # so we slice [:-1] to get only the previous messages.
    history = chat_history[:-1][-6:] if chat_history is not None else []  # Keep last 6 messages to prevent history drift

    # Clean history to only include role and content for the agent
    cleaned_history = [
        {"role": msg["role"], "content": msg["content"]} for msg in history
    ]

    messages = [*cleaned_history, {"role": "user", "content": query}]

    try:
        response = agent.invoke({"messages": messages})

        context_docs = []
        full_answer = response["messages"][-1].content
        for message in response["messages"]:
            if isinstance(message, ToolMessage) and hasattr(message, "artifact"):
                if isinstance(message.artifact, list):
                    context_docs.extend(message.artifact)
        return {"answer": full_answer, "context": context_docs}
    except Exception as e:
        log_error(f"Error in synchronous RAG agent: {e!s}")
        raise



# def main():
#     """Run example usage of the run_llm function."""
#     query = "What is AI Safety?"
#     result = run_llm(query)
#     print("Answer:", result["answer"])
#     print("Context Documents:")
#     for doc in result["context"]:
#         print(f" - {doc.metadata.get('source', 'Unknown')}: {doc.page_content[:100]}...")

# if __name__ == "__main__":
#     main()
