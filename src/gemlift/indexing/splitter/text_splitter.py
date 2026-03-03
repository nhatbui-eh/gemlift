"""Protocol for document text splitters."""

from typing import Protocol

from langchain_core.documents import Document


class TextSplitterProtocol(Protocol):
    def split_documents(self, docs: list[Document]) -> list[Document]: ...
