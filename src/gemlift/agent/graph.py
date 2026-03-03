"""LangGraph query StateGraph for the Gemlift agent."""

from __future__ import annotations

import functools
from typing import Any

from langgraph.graph import END, StateGraph

from gemlift.agent.nodes import analyze_query, generate_answer, retrieve_context
from gemlift.agent.state import AgentState


def _should_generate(state: AgentState) -> str:
    """Conditional edge: skip generation if no docs retrieved."""
    if not state["retrieved_docs"]:
        return "no_docs"
    return "generate"


def build_query_graph(vector_store: Any, llm: Any) -> Any:
    """Build the LangGraph query StateGraph.

    Args:
        vector_store: VectorStoreProtocol-compatible store.
        llm: LangChain LLM (ChatAnthropic or mock).

    Returns:
        Compiled LangGraph StateGraph.
    """
    from gemlift.retrieval.retriever import build_retriever

    retriever = build_retriever(vector_store)

    # Bind retriever and llm into node functions
    retrieve_fn = functools.partial(retrieve_context, retriever=retriever)
    generate_fn = functools.partial(generate_answer, llm=llm)

    graph = StateGraph(AgentState)
    graph.add_node("analyze_query", analyze_query)
    graph.add_node("retrieve_context", retrieve_fn)
    graph.add_node("generate_answer", generate_fn)
    graph.add_node(
        "no_docs_answer",
        lambda state: {
            **state,
            "answer": (
                "No relevant documentation found in the index. "
                "Run `gemlift ingest` first."
            ),
        },
    )

    graph.set_entry_point("analyze_query")
    graph.add_edge("analyze_query", "retrieve_context")
    graph.add_conditional_edges(
        "retrieve_context",
        _should_generate,
        {"generate": "generate_answer", "no_docs": "no_docs_answer"},
    )
    graph.add_edge("generate_answer", END)
    graph.add_edge("no_docs_answer", END)

    return graph.compile()
