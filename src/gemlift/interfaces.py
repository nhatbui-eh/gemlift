"""Protocols: pluggable contracts for TextSplitter, VectorStore, Embedder."""

from typing import Any, Protocol

from langchain_core.documents import Document


class TextSplitterProtocol(Protocol):
    def split_documents(self, docs: list[Document]) -> list[Document]: ...


class EmbedderProtocol(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class VectorStoreProtocol(Protocol):
    def add_documents(self, docs: list[Document]) -> None: ...

    def similarity_search(
        self, query: str, k: int, filter: dict | None = None
    ) -> list[Document]: ...

    def as_retriever(self, **kwargs: Any) -> Any: ...
