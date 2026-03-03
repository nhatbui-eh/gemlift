"""LangGraph ingestion pipeline: crawl → chunk → embed and store."""

from __future__ import annotations

import logging
from typing import TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, StateGraph

logger = logging.getLogger(__name__)


class IngestionState(TypedDict):
    library: str
    splitter_strategy: str
    persist_directory: str | None
    sources: list[dict]
    raw_docs: list[Document]
    chunked_docs: list[Document]
    indexed_count: int


def _crawl_sources(state: IngestionState) -> IngestionState:
    """Load documents from source URLs."""
    from gemlift.ingestion.loaders import load_documents
    from gemlift.ingestion.sources import get_sources_for_library

    sources = get_sources_for_library(state["library"])
    logger.info("Crawling %d sources for library=%s", len(sources), state["library"])
    raw_docs = load_documents(sources)
    logger.info("Loaded %d raw documents", len(raw_docs))
    return {**state, "sources": sources, "raw_docs": raw_docs}


def _chunk_documents(state: IngestionState) -> IngestionState:
    """Split documents into chunks."""
    from gemlift.indexing.splitters import get_splitter

    splitter = get_splitter(strategy=state["splitter_strategy"])
    chunked = splitter.split_documents(state["raw_docs"])
    logger.info("Split into %d chunks", len(chunked))
    return {**state, "chunked_docs": chunked}


def _embed_and_store(state: IngestionState) -> IngestionState:
    """Embed chunks and store in vector store."""
    from gemlift.indexing.vector_store import get_vector_store

    store = get_vector_store(
        backend="chroma",
        persist_directory=state.get("persist_directory"),
    )
    store.add_documents(state["chunked_docs"])
    count = len(state["chunked_docs"])
    logger.info("Indexed %d chunks into Chroma", count)
    return {**state, "indexed_count": count}


def _build_ingestion_graph() -> StateGraph:
    graph = StateGraph(IngestionState)
    graph.add_node("crawl_sources", _crawl_sources)
    graph.add_node("chunk_documents", _chunk_documents)
    graph.add_node("embed_and_store", _embed_and_store)

    graph.set_entry_point("crawl_sources")
    graph.add_edge("crawl_sources", "chunk_documents")
    graph.add_edge("chunk_documents", "embed_and_store")
    graph.add_edge("embed_and_store", END)

    return graph.compile()


_INGESTION_GRAPH = None


def run_ingestion(
    library: str = "rails",
    splitter_strategy: str = "recursive",
    persist_directory: str | None = None,
) -> IngestionState:
    """Run the full ingestion pipeline.

    Args:
        library: Library to ingest ("rails", "ruby", "bundler", "all").
        splitter_strategy: Text splitting strategy ("recursive", "semantic").
        persist_directory: Chroma DB path (uses config default if None).

    Returns:
        Final IngestionState with indexed_count set.
    """
    global _INGESTION_GRAPH
    if _INGESTION_GRAPH is None:
        _INGESTION_GRAPH = _build_ingestion_graph()

    initial_state: IngestionState = {
        "library": library,
        "splitter_strategy": splitter_strategy,
        "persist_directory": persist_directory,
        "sources": [],
        "raw_docs": [],
        "chunked_docs": [],
        "indexed_count": 0,
    }
    return _INGESTION_GRAPH.invoke(initial_state)
