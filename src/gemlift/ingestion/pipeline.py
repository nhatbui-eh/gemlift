"""End-to-end ingestion pipeline: crawl → chunk → embed → store."""
import hashlib
import logging
from typing import Any

logger = logging.getLogger(__name__)


class IngestionPipeline:
    def __init__(self, crawler, chunker, vector_store):
        self.crawler = crawler
        self.chunker = chunker
        self.vector_store = vector_store

    async def ingest_urls(self, urls: list[str]) -> dict[str, int]:
        """Ingest a list of URLs into the vector store. Returns stats."""
        docs = await self.crawler.crawl_all(urls)
        return self._process_docs(docs)

    async def ingest_library(self, library: str) -> dict[str, int]:
        """Ingest all known sources for a library."""
        docs = await self.crawler.crawl_library(library)
        return self._process_docs(docs, library=library)

    def _process_docs(self, docs: list[dict], library: str | None = None) -> dict[str, int]:
        total_chunks = 0
        for doc in docs:
            if not doc.get("content"):
                continue
            chunks = self.chunker.split(doc)
            if not chunks:
                continue

            ids, texts, metadatas = [], [], []
            for i, chunk in enumerate(chunks):
                uid = hashlib.md5(f"{doc['url']}::{i}".encode()).hexdigest()
                meta = {**chunk["metadata"]}
                if library:
                    meta["library"] = library
                ids.append(uid)
                texts.append(chunk["text"])
                metadatas.append(meta)

            self.vector_store.upsert(ids=ids, texts=texts, metadatas=metadatas)
            total_chunks += len(chunks)
            logger.info("Ingested %d chunks from %s", len(chunks), doc["url"])

        return {"docs": len(docs), "chunks": total_chunks}
