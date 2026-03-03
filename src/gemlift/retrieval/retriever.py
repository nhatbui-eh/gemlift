"""Retriever protocol and factory."""

from __future__ import annotations

from typing import Any, Protocol

from langchain_core.documents import Document

from gemlift import config
from gemlift.indexing.repository.vector_store import VectorStoreProtocol


class RetrieverProtocol(Protocol):
    def invoke(self, input: str, **kwargs: Any) -> list[Document]: ...


def build_retriever(
    vector_store: VectorStoreProtocol,
    k: int | None = None,
    filter: dict | None = None,
) -> RetrieverProtocol:
    """Build a LangChain retriever from a vector store.

    Args:
        vector_store: A VectorStoreProtocol-compatible store.
        k: Number of documents to retrieve.
        filter: Optional metadata filter dict.

    Returns:
        A RetrieverProtocol-compatible retriever.
    """
    _k = k if k is not None else config.RETRIEVAL_K
    search_kwargs: dict[str, Any] = {"k": _k}
    if filter:
        search_kwargs["filter"] = filter

    return vector_store.as_retriever(search_kwargs=search_kwargs)
