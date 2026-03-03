"""AgentState TypedDict for the query LangGraph."""

from __future__ import annotations

from typing import TypedDict

from langchain_core.documents import Document


class AgentState(TypedDict):
    query: str
    library: str
    from_version: str
    to_version: str
    retrieved_docs: list[Document]
    answer: str
