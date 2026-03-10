"""LangGraph state definition for the upgrade agent."""
from typing import Annotated, TypedDict
import operator


class UpgradeState(TypedDict):
    library: str
    from_version: str
    to_version: str
    task: str
    retrieved_chunks: list[dict]
    context: str
    response: str
    error: str | None
