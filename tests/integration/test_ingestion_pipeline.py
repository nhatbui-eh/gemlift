"""
Integration tests for the ingestion pipeline.

Uses real WebCrawler (crawl4ai), real SentenceTransformer embeddings,
real ChromaDB, and real DocumentChunker — no mocks.

Requires network access. Run with: pytest -m integration
Skip network tests:          pytest -m "integration and not network"
"""
import pytest
from gemlift.ingestion.crawler import WebCrawler
from gemlift.ingestion.chunker import DocumentChunker
from gemlift.ingestion.pipeline import IngestionPipeline
from gemlift.indexing.vector_store import ChromaVectorStore


# A small, stable page that crawl4ai can fetch without heavy JS rendering
BUNDLER_UPGRADE_URL = "https://bundler.io/guides/bundler_2_upgrade.html"


@pytest.fixture
def kb_store(tmp_chroma_path, real_embedding_fn):
    store = ChromaVectorStore(
        chroma_path=tmp_chroma_path,
        collection_name="test_kb",
        embedding_fn=real_embedding_fn,
    )
    yield store
    store.delete_collection()


@pytest.fixture
def pipeline(kb_store):
    return IngestionPipeline(
        crawler=WebCrawler(),
        chunker=DocumentChunker(chunk_size=500, chunk_overlap=50),
        vector_store=kb_store,
    )


@pytest.mark.integration
@pytest.mark.network
@pytest.mark.slow
class TestIngestionPipeline:
    @pytest.mark.asyncio
    async def test_crawl_chunk_embed_store(self, pipeline, kb_store):
        """Crawl a real URL → chunk → embed → store in ChromaDB."""
        stats = await pipeline.ingest_urls([BUNDLER_UPGRADE_URL])

        assert stats["docs"] == 1
        assert stats["chunks"] > 0
        assert kb_store.count() == stats["chunks"]

    @pytest.mark.asyncio
    async def test_retrieved_chunks_are_semantically_relevant(self, pipeline, kb_store):
        """After ingest, semantic search returns text related to the query."""
        await pipeline.ingest_urls([BUNDLER_UPGRADE_URL])

        results = kb_store.query("bundler upgrade gem install", n_results=3)

        assert len(results) > 0
        combined = " ".join(r["text"] for r in results).lower()
        assert "bundler" in combined or "gem" in combined or "bundle" in combined

    @pytest.mark.asyncio
    async def test_upsert_does_not_duplicate(self, pipeline, kb_store):
        """Ingesting the same URL twice must not increase the document count."""
        await pipeline.ingest_urls([BUNDLER_UPGRADE_URL])
        count_after_first = kb_store.count()

        await pipeline.ingest_urls([BUNDLER_UPGRADE_URL])
        count_after_second = kb_store.count()

        assert count_after_first == count_after_second

    @pytest.mark.asyncio
    async def test_ingest_library_tags_metadata(self, kb_store):
        """Documents ingested via ingest_library() carry the library tag."""
        crawler = WebCrawler()
        chunker = DocumentChunker(chunk_size=500, chunk_overlap=50)
        pipe = IngestionPipeline(crawler=crawler, chunker=chunker, vector_store=kb_store)

        await pipe.ingest_library("bundler")

        results = kb_store.query("bundler upgrade", n_results=5)
        assert any(r["metadata"].get("library") == "bundler" for r in results)

    def test_empty_docs_produce_no_chunks(self, pipeline, kb_store):
        """_process_docs with empty-content documents stores nothing."""
        empty_docs = [{"url": "https://example.com", "content": "", "metadata": {}}]
        stats = pipeline._process_docs(empty_docs)

        assert stats["chunks"] == 0
        assert kb_store.count() == 0
