"""Pluggable contracts for the ingestion domain."""

from typing import Protocol

from langchain_core.documents import Document


class LoaderProtocol(Protocol):
    def load(self) -> list[Document]: ...
