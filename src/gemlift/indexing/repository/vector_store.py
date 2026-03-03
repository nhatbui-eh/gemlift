"""Protocol for vector store repositories."""

from typing import Any, Protocol

from langchain_core.documents import Document


class VectorStoreProtocol(Protocol):
    def add_documents(self, docs: list[Document]) -> None: ...

    def similarity_search(
        self, query: str, k: int, filter: dict | None = None
    ) -> list[Document]: ...

    def as_retriever(self, **kwargs: Any) -> Any: ...
