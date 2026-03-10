"""
End-to-end tests for the complete upgrade workflow.

Uses real WebCrawler (crawl4ai), real SentenceTransformer embeddings,
real ChromaDB, real ErrorStore, and real ChatAnthropic LLM — no mocks.

Requirements:
  - Network access (crawl4ai hits real URLs)
  - ANTHROPIC_API_KEY environment variable (LLM tests auto-skip if absent)

Run all e2e:              pytest -m e2e
Skip LLM (no API key):    pytest -m "e2e and not network"
"""
import pytest
from gemlift.ingestion.crawler import WebCrawler
from gemlift.ingestion.chunker import DocumentChunker
from gemlift.ingestion.pipeline import IngestionPipeline
from gemlift.memory.error_store import ErrorStore
from gemlift.retrieval.retriever import HybridRetriever
from gemlift.agent.graph import build_upgrade_agent, run_upgrade
from gemlift.indexing.vector_store import ChromaVectorStore


RAILS_UPGRADE_URL = "https://guides.rubyonrails.org/upgrading_ruby_on_rails.html"


@pytest.fixture
def kb_store(tmp_chroma_path, real_embedding_fn):
    store = ChromaVectorStore(
        chroma_path=tmp_chroma_path,
        collection_name="e2e_kb",
        embedding_fn=real_embedding_fn,
    )
    yield store
    store.delete_collection()


@pytest.fixture
def error_store(tmp_chroma_path, real_embedding_fn):
    vs = ChromaVectorStore(
        chroma_path=tmp_chroma_path,
        collection_name="e2e_errors",
        embedding_fn=real_embedding_fn,
    )
    store = ErrorStore(vector_store=vs)
    yield store
    vs.delete_collection()


@pytest.fixture
def pipeline(kb_store):
    return IngestionPipeline(
        crawler=WebCrawler(),
        chunker=DocumentChunker(chunk_size=600, chunk_overlap=60),
        vector_store=kb_store,
    )


@pytest.fixture
def retriever(kb_store, error_store):
    return HybridRetriever(kb_store=kb_store, error_store=error_store)


@pytest.mark.e2e
@pytest.mark.slow
class TestCompleteUpgradeWorkflow:
    @pytest.mark.asyncio
    @pytest.mark.network
    async def test_ingest_then_retrieve_rails_docs(self, pipeline, retriever):
        """Crawl the real Rails upgrade guide, chunk+embed it, then retrieve."""
        stats = await pipeline.ingest_library("rails")
        assert stats["chunks"] > 0

        results = retriever.retrieve(
            "Rails 7.0 to 7.1 breaking changes ActiveRecord", library="rails"
        )
        assert len(results) > 0
        combined = " ".join(r["text"] for r in results).lower()
        assert "rails" in combined or "upgrade" in combined or "activerecord" in combined

    @pytest.mark.asyncio
    async def test_error_memory_surfaces_in_hybrid_retrieval(self, retriever, error_store):
        """A verified fix stored in error memory appears in hybrid results."""
        error_store.store_error(
            library="rails",
            from_version="7.0",
            to_version="7.1",
            error_message="ActiveRecord::StrictLoadingViolationError raised in production after upgrade",
            fix_applied="Add strict_loading: false to all has_many associations",
            fix_worked=True,
        )
        results = retriever.retrieve(
            "ActiveRecord strict loading violation error fix rails upgrade"
        )

        error_hits = [r for r in results if r["source"] == "error_memory"]
        assert len(error_hits) > 0
        assert error_hits[0]["metadata"]["fix_worked"] == "True"

    @pytest.mark.asyncio
    @pytest.mark.network
    async def test_full_agent_workflow_with_real_llm(self, pipeline, retriever, real_llm):
        """Full pipeline: crawl → embed → retrieve → LLM generates upgrade guide."""
        await pipeline.ingest_library("rails")

        agent = build_upgrade_agent(retriever, real_llm)
        result = run_upgrade(
            agent,
            library="rails",
            from_version="7.0",
            to_version="7.1",
            task="What are the most important breaking changes I need to handle?",
        )

        assert result["error"] is None
        assert len(result["response"]) > 100  # substantive response
        assert len(result["retrieved_chunks"]) > 0

    @pytest.mark.asyncio
    async def test_ci_feedback_loop(self, retriever, error_store):
        """Full CI loop: report error → confirm fix → retrieve with verified boost."""
        # Step 1: CI pipeline reports a failure
        error_id = error_store.store_error(
            library="rails",
            from_version="7.0",
            to_version="7.1",
            error_message=(
                "ActiveRecord::NotNullViolation: "
                "Column 'preferences' cannot be null after adding jsonb column"
            ),
            context_code="add_column :users, :preferences, :jsonb",
            fix_worked=False,
        )

        # Step 2: Developer finds and confirms the fix
        error_store.confirm_fix(
            error_id,
            "add_column :users, :preferences, :jsonb, default: {}, null: false",
        )

        # Step 3: Next upgrade query retrieves the verified fix
        results = retriever.retrieve("rails migration jsonb column not null default")

        verified = [r for r in results if r["metadata"].get("fix_worked") == "True"]
        assert len(verified) > 0
        assert "jsonb" in verified[0]["text"]

    @pytest.mark.asyncio
    @pytest.mark.network
    async def test_agent_responds_even_with_empty_knowledge_base(self, retriever, real_llm):
        """LLM still produces a response when the knowledge base has no documents."""
        agent = build_upgrade_agent(retriever, real_llm)
        result = run_upgrade(
            agent,
            library="rails",
            from_version="7.0",
            to_version="7.1",
            task="How do I upgrade?",
        )

        assert result["error"] is None
        assert len(result["response"]) > 50
