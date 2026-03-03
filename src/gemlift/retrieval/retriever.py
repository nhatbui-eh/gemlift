"""Retriever built from a vector store."""

from __future__ import annotations

from typing import Any

from gemlift import config
from gemlift.interfaces import VectorStoreProtocol


def build_retriever(
    vector_store: VectorStoreProtocol,
    k: int | None = None,
    filter: dict | None = None,
) -> Any:
    """Build a LangChain retriever from a vector store.

    Args:
        vector_store: A VectorStoreProtocol-compatible store.
        k: Number of documents to retrieve.
        filter: Optional metadata filter dict.

    Returns:
        A LangChain retriever (VectorStoreRetriever).
    """
    _k = k if k is not None else config.RETRIEVAL_K
    search_kwargs: dict = {"k": _k}
    if filter:
        search_kwargs["filter"] = filter

    return vector_store.as_retriever(search_kwargs=search_kwargs)
