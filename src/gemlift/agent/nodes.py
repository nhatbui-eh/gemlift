"""LangGraph node functions for the query agent."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.documents import Document

from gemlift.agent.state import AgentState

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are Gemlift, an expert Ruby/Rails gem upgrade assistant.
You help developers understand how to upgrade their Ruby, Rails, and gem dependencies.
Answer questions about breaking changes, migration steps, and new features based solely
on the provided context documents. If the context is insufficient, say so clearly."""


def analyze_query(state: AgentState) -> AgentState:
    """Parse library/version info from the query if not provided."""
    query = state["query"]
    library = state.get("library", "")
    from_version = state.get("from_version", "")
    to_version = state.get("to_version", "")

    # Simple keyword-based detection if library not set
    if not library:
        q_lower = query.lower()
        if "rails" in q_lower:
            library = "rails"
        elif "ruby" in q_lower:
            library = "ruby"
        elif "bundler" in q_lower or "bundle" in q_lower:
            library = "bundler"

    logger.info("Query: %r | Library: %s | %s→%s", query, library, from_version, to_version)
    return {**state, "library": library, "from_version": from_version, "to_version": to_version}


def retrieve_context(state: AgentState, retriever: Any) -> AgentState:
    """Retrieve relevant documents from the vector store."""
    query = state["query"]
    docs: list[Document] = retriever.invoke(query)
    logger.info("Retrieved %d documents for query %r", len(docs), query)
    return {**state, "retrieved_docs": docs}


def generate_answer(state: AgentState, llm: Any) -> AgentState:
    """Generate an answer using the LLM and retrieved context."""
    if not state["retrieved_docs"]:
        answer = (
            "No relevant documentation was found in the index. "
            "Please run `gemlift ingest` first to populate the knowledge base."
        )
        return {**state, "answer": answer}

    context_parts = []
    for i, doc in enumerate(state["retrieved_docs"], 1):
        source = doc.metadata.get("source", "unknown")
        context_parts.append(f"[{i}] (Source: {source})\n{doc.page_content}")
    context_str = "\n\n---\n\n".join(context_parts)

    version_info = ""
    if state.get("from_version") and state.get("to_version"):
        version_info = f" from version {state['from_version']} to {state['to_version']}"
    elif state.get("to_version"):
        version_info = f" for version {state['to_version']}"

    library_info = f" for {state['library']}" if state.get("library") else ""

    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"Context documents:\n{context_str}\n\n"
        f"Question: {state['query']}\n\n"
        f"Please provide a clear, actionable answer about the upgrade{library_info}{version_info}."
    )

    try:
        response = llm.invoke(prompt)
        answer = response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        logger.error("LLM call failed: %s", e)
        answer = f"Error generating answer: {e}"

    return {**state, "answer": answer}
