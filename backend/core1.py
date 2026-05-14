"""RAG pipeline using LangGraph agent with Chroma and Ollama."""

import os
from collections.abc import AsyncGenerator

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_chroma.vectorstores import Chroma
from langchain_ollama.embeddings import OllamaEmbeddings

embeddings_model = OllamaEmbeddings(
    model=os.environ["OLLAMA_EMBEDDING_MODEL"],
    dimensions=2048,
    validate_model_on_init=True,
)
vector_store = Chroma(
    collection_name=os.environ["CHROMA_DB_COLLECTION_NAME"],
    embedding_function=embeddings_model,
    persist_directory=os.environ["EMBEDDING_PERSISTENT_DIRECTORY"],
)
model = init_chat_model(model=os.environ["OLLAMA_LLM_MODEL"], model_provider="ollama")

AGENT_STREAM_EVENTS_VERSION = "v2"


@tool(response_format="content_and_artifact")  # ✅ now returns correct tuple
async def retrieve_context(query: str, k: int = 4):
    """Retrieve relevant documentation from the vector store.

    Args:
        query: The user's question.
        k: The number of most relevant documents to retrieve.


    Returns:
        Tuple of (summary string, list of Document objects) for content_and_artifact format.
        The list contains LangChain Document objects representing the retrieved documents.

    """
    retrieved_docs = await vector_store.asimilarity_search(query, k=k)

    def format_doc_context(doc):
        return f"Source: {doc.metadata.get('source', 'Unknown')} \n\nContent: {doc.page_content}"

    serialized = "\n\n".join(format_doc_context(doc) for doc in retrieved_docs)
    return serialized, retrieved_docs


async def run_llm(query: str) -> AsyncGenerator[dict, None]:  # noqa: UP043
    """Run the RAG pipeline to answer a query using retrieved documentation.

    Streams results as they are generated, including intermediate tool calls
    and the final answer with context.

    Args:
        query: The user's question

    Yields:
        Dictionary events containing:
        -- type: Event type ('tool_call', 'tool_result', 'answer_chunk', 'final_answer', etc.)
        -- data: The event data
        -- answer: Cumulative answer text (for answer_chunk and final_answer events)
        -- context: List of retrieved documents (in final_answer event)

    """
    system_prompt = (
        "You are a helpful AI assistant that answers questions about LangChain documentation. "
        "You have access to a tool that retrieves relevant documentation. "
        "Use the tool to find relevant information before answering questions. "
        "Always cite the sources you use in your answers. "
        "If you cannot find the answer in the retrieved documentation, say so."
    )
    agent = create_agent(model, tools=[retrieve_context], system_prompt=system_prompt)

    # Stream events from the agent
    messages = [{"role": "user", "content": query}]
    context_docs = []
    full_answer = ""

    async for event in agent.astream_events(
        {"messages": messages}, version=AGENT_STREAM_EVENTS_VERSION
    ):
        event_type = event.get("event", "")
        # ✅ correct event name: on_tool_start
        if event_type == "on_tool_start":
            yield {
                "type": "tool_call",
                "tool_name": event.get("name"),  # ✅ name is top-level
                "tool_input": event.get("data", {}).get("input"),  # ✅ correct path
            }

        # ✅ correct event name: on_tool_end
        elif event_type == "on_tool_end":
            tool_output = event.get("data", {}).get("output")
            if isinstance(tool_output, tuple) and len(tool_output) == 2:
                # tool returns (content, artifact) — artifact is the docs list
                if hasattr(tool_output, "artifact") and isinstance(
                    tool_output.artifact,  # type: ignore
                    list,
                ):
                    context_docs.extend(
                        tool_output.artifact  # type: ignore
                    )  # ✅ preferred way to access artifact
                # Fallback if artifact is not accessed via attribute
                elif isinstance(tool_output[1], list) and all(
                    hasattr(doc, "page_content") for doc in tool_output[1]
                ):
                    context_docs.extend(tool_output[1])  # ✅ fallback to tuple index
            yield {
                "type": "tool_result",
                "result": f"Retrieved {len(context_docs)} documents from vector store.",
            }

        # ✅ correct event name: on_chat_model_stream
        elif event_type == "on_chat_model_stream":
            # Only stream chunks from the agent node, not tool nodes
            # node = event.get("metadata", {}).get("langgraph_node", "")
            # if node == "agent":  # ✅ filters to only the answer-generation step
            chunk = event.get("data", {}).get("chunk")
            content = chunk.content if chunk else ""
            if content:
                full_answer += content
                yield {
                    "type": "answer_chunk",
                    "chunk": content,
                    "answer": full_answer,
                }

    yield {
        "type": "final_answer",
        "answer": full_answer,
        "context": context_docs,
    }


# if __name__ == "__main__":

#     async def main():
#         query = "What are deep agents?"
#         print(f"Query: {query}\n")

#         async for event in run_llm(query):
#             event_type = event.get("type")

#             if event_type == "tool_call":
#                 print(f"🔧 Tool Call: {event.get('tool_name')}")
#                 print(f"   Input: {event.get('tool_input')}\n")

#             elif event_type == "tool_result":
#                 print("✓ Tool Result received\n")

#             elif event_type == "answer_chunk":
#                 print(event.get("chunk"), end="", flush=True)

#             elif event_type == "final_answer":
#                 print(
#                     f"\n\n📚 Context Documents: {len(event.get('context', []))} sources retrieved"
#                 )

#     asyncio.run(main())
