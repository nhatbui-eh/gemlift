"""Protocol definitions — all concrete implementations must satisfy these."""
from typing import Protocol, runtime_checkable


@runtime_checkable
class CrawledDocument(Protocol):
    url: str
    content: str
    metadata: dict


@runtime_checkable
class Chunk(Protocol):
    text: str
    metadata: dict


@runtime_checkable
class Crawler(Protocol):
    async def crawl(self, url: str) -> dict: ...
    async def crawl_all(self, urls: list[str]) -> list[dict]: ...


@runtime_checkable
class Chunker(Protocol):
    def split(self, doc: dict) -> list[dict]: ...


@runtime_checkable
class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


@runtime_checkable
class VectorStore(Protocol):
    def upsert(self, ids: list[str], texts: list[str], metadatas: list[dict]) -> None: ...
    def query(self, query_text: str, n_results: int, where: dict | None) -> list[dict]: ...


@runtime_checkable
class ErrorStore(Protocol):
    def store_error(self, library: str, from_version: str, to_version: str,
                    error_message: str, context_code: str,
                    fix_applied: str | None, fix_worked: bool) -> str: ...
    def confirm_fix(self, error_id: str, fix_text: str) -> None: ...
    def search_similar(self, query: str, n_results: int) -> list[dict]: ...


@runtime_checkable
class Retriever(Protocol):
    def retrieve(self, query: str, library: str | None, n_results: int) -> list[dict]: ...
