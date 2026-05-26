"""RAG pipeline using LangGraph agent with AstraDB and NVIDIA AI Endpoints."""

import os
from collections.abc import AsyncGenerator

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_nvidia_ai_endpoints.chat_models import ChatNVIDIA

from logger import log_error

from .vector_store import get_vector_store

# Initialize vector store singleton
vector_store = get_vector_store()

# Initialize ChatNVIDIA model
model = ChatNVIDIA(
    model=os.environ["NVIDIA_CHAT_MODEL"],
    temperature=0.1,
    top_p=1.0,
    max_completion_tokens=16384,
    seed=42,
    model_kwargs={
        "chat_template_kwargs": {"thinking": True, "reasoning_effort": "high"},
        "presence_penalty": 0.1,
    },
)

AGENT_STREAM_EVENTS_VERSION = "v2"


@tool(response_format="content_and_artifact")
async def retrieve_context(query: str, k: int = 4):
    """Retrieve relevant documentation from the vector store.

    Args:
        query: The user's question.
        k: The number of most relevant documents to retrieve.

    Returns:
        Tuple of (summary string, list of Document objects) for content_and_artifact format.
        The list contains LangChain Document objects representing the retrieved documents.

    """
    # Note: AstraDBVectorStore asimilarity_search is used here
    retrieved_docs = await vector_store.asimilarity_search(query, k=k)

    def format_doc_context(doc):
        return f"Source: {doc.metadata.get('source', 'Unknown')} \n\nContent: {doc.page_content}"

    serialized = "\n\n".join(format_doc_context(doc) for doc in retrieved_docs)
    return serialized, retrieved_docs


async def run_llm(
    query: str, chat_history: list[dict] | None = None
) -> AsyncGenerator[dict, None]:
    """Run the RAG pipeline to answer a query using retrieved documentation.

    Streams results as they are generated, including intermediate tool calls
    and the final answer with context.

    Args:
        query: The user's question
        chat_history: List of previous chat messages for conversational context.

    Yields:
        Dictionary events containing:
        -- type: Event type ('tool_call', 'tool_result', 'answer_chunk', 'final_answer', etc.)
        -- data: The event data
        -- answer: Cumulative answer text (for answer_chunk and final_answer events)
        -- context: List of retrieved documents (in final_answer event)

    """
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
    agent = create_agent(model, tools=[retrieve_context], system_prompt=system_prompt)

    # Sliding window: keep last 6 messages (3 rounds) from HISTORY
    # Note: UI appends current prompt to chat_history before calling this,
    # so we slice [:-1] to get only the previous messages.
    history = chat_history[:-1][-6:] if chat_history else []

    # Clean history to only include role and content for the agent
    cleaned_history = [
        {"role": msg["role"], "content": msg["content"]} for msg in history
    ]

    # Stream events from the agent
    messages = [*cleaned_history, {"role": "user", "content": query}]
    context_docs = []
    full_answer = ""

    try:
        async for event in agent.astream_events(
            {"messages": messages}, version=AGENT_STREAM_EVENTS_VERSION
        ):
            event_type = event.get("event", "")
            if event_type == "on_tool_start":
                yield {
                    "type": "tool_call",
                    "tool_name": event.get("name"),
                    "tool_input": event.get("data", {}).get("input"),
                }

            elif event_type == "on_tool_end":
                tool_output = event.get("data", {}).get("output")
                if isinstance(tool_output, tuple) and len(tool_output) == 2:
                    # artifact is the docs list
                    if isinstance(tool_output[1], list):
                        context_docs.extend(tool_output[1])
                yield {
                    "type": "tool_result",
                    "result": f"Retrieved {len(context_docs)} documents from vector store.",
                }

            elif event_type == "on_chat_model_stream":
                chunk = event.get("data", {}).get("chunk")
                content = chunk.content if chunk else ""
                if content:
                    full_answer += content
                    yield {
                        "type": "answer_chunk",
                        "chunk": content,
                        "answer": full_answer,
                    }
    except Exception as e:
        log_error(f"Error in streaming RAG agent: {e!s}")
        raise

    yield {
        "type": "final_answer",
        "answer": full_answer,
        "context": context_docs,
    }
