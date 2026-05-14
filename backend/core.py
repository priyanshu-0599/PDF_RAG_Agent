"""RAG pipeline using LangGraph agent with Chroma and Ollama."""

import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import ToolMessage
from langchain.tools import tool

from .vector_store import get_vector_store

load_dotenv()
vector_store = get_vector_store()
model = init_chat_model(model=os.environ["OLLAMA_LLM_MODEL"], model_provider="ollama")


@tool(response_format="content_and_artifact")
def retrieve_context(query: str, k: int = 4):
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

    def format_doc_context(doc):
        return f"Source: {doc.metadata.get('source', 'Unknown')} \n\nContent: {doc.page_content}"

    serialized = "\n\n".join(format_doc_context(doc) for doc in retrieved_docs)
    return serialized, retrieved_docs


system_prompt = (
    "You are a helpful AI assistant that answers question based on retrieved documentation. "
    "You have access to a tool that retrieves relevant documentation. "
    "Use the tool to find relevant information before answering questions. "
    "Always cite the sources you use in your answers. "
    "If you cannot find the answer in the retrieved documentation, say so."
)

agent = create_agent(model, tools=[retrieve_context], system_prompt=system_prompt)


def run_llm(query: str):
    """Run the RAG pipeline to answer a query using retrieved documentation.

    Args:
        query: The user's question

    Returns:
        Dictionary events containing:
        -- answer: Cumulative answer text (for answer_chunk and final_answer events)
        -- context: List of retrieved documents (in final_answer event)

    """
    response = agent.invoke({"messages": [{"role": "user", "content": query}]})
    context_docs = []
    full_answer = response["messages"][-1].content
    for message in response["messages"]:
        if isinstance(message, ToolMessage) and hasattr(message, "artifact"):
            if isinstance(message.artifact, list):
                context_docs.extend(message.artifact)
    return {"answer": full_answer, "context": context_docs}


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
