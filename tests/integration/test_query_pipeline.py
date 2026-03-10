"""
Integration tests for retrieval + error memory pipeline.

Uses real SentenceTransformer embeddings, real ChromaDB, real ErrorStore,
and real HybridRetriever — no mocks.

Run with: pytest -m integration
"""
import pytest
from gemlift.memory.error_store import ErrorStore
from gemlift.retrieval.retriever import HybridRetriever
from gemlift.indexing.vector_store import ChromaVectorStore


@pytest.fixture
def error_vs(tmp_chroma_path, real_embedding_fn):
    store = ChromaVectorStore(
        chroma_path=tmp_chroma_path,
        collection_name="test_errors",
        embedding_fn=real_embedding_fn,
    )
    yield store
    store.delete_collection()


@pytest.fixture
def error_store(error_vs):
    return ErrorStore(vector_store=error_vs)


@pytest.fixture
def kb_store(tmp_chroma_path, real_embedding_fn):
    store = ChromaVectorStore(
        chroma_path=tmp_chroma_path,
        collection_name="test_kb",
        embedding_fn=real_embedding_fn,
    )
    store.upsert(
        ids=["doc1", "doc2", "doc3"],
        texts=[
            "Rails 7.1 upgrade: run bundle update rails and update config.load_defaults to 7.1",
            "ActiveRecord changes in Rails 7.1 require explicit column types in migrations",
            "Bundler 2 upgrade requires running gem update --system before bundle install",
        ],
        metadatas=[
            {"source": "rails_guide", "library": "rails"},
            {"source": "changelog", "library": "rails"},
            {"source": "bundler_guide", "library": "bundler"},
        ],
    )
    yield store
    store.delete_collection()


@pytest.mark.integration
class TestQueryPipeline:
    def test_store_and_retrieve_error_by_similarity(self, error_store):
        """Stored error is retrievable via semantic similarity search."""
        error_store.store_error(
            library="rails",
            from_version="7.0",
            to_version="7.1",
            error_message="Gemfile conflict with puma gem version constraint",
            context_code="gem 'puma', '~> 5.0'",
        )
        results = error_store.search_similar("rails puma Gemfile version conflict")

        assert len(results) > 0
        assert any("puma" in r["text"] for r in results)

    def test_confirm_fix_updates_stored_error(self, error_store):
        """confirm_fix() rewrites the document to VERIFIED WORKING status."""
        uid = error_store.store_error(
            library="rails",
            from_version="7.0",
            to_version="7.1",
            error_message="Asset pipeline broke after upgrade",
        )
        error_store.confirm_fix(uid, "Add propshaft to Gemfile instead of sprockets")

        col = error_store.vector_store._get_collection()
        result = col.get(ids=[uid])
        assert "VERIFIED WORKING" in result["documents"][0]
        assert "propshaft" in result["documents"][0]

    def test_hybrid_retriever_returns_results_from_both_stores(self, kb_store, error_store):
        """HybridRetriever merges KB results and error memory results."""
        error_store.store_error(
            library="rails",
            from_version="7.0",
            to_version="7.1",
            error_message="config.load_defaults 7.1 not set causes deprecation warnings",
            fix_applied="Add config.load_defaults 7.1 to application.rb",
            fix_worked=True,
        )
        retriever = HybridRetriever(
            kb_store=kb_store,
            error_store=error_store,
            verified_fix_boost=0.2,
        )
        results = retriever.retrieve("rails config load defaults upgrade 7.1")

        sources = {r["source"] for r in results}
        assert "knowledge_base" in sources
        assert "error_memory" in sources

    def test_verified_fix_outscores_unverified_at_same_semantic_distance(self, kb_store, error_store):
        """A verified fix receives a 0.2 score boost over an unverified error."""
        error_store.store_error(
            library="rails",
            from_version="7.0",
            to_version="7.1",
            error_message="ActiveRecord strict loading raises StrictLoadingViolationError",
            fix_worked=False,
        )
        verified_id = error_store.store_error(
            library="rails",
            from_version="7.0",
            to_version="7.1",
            error_message="ActiveRecord strict loading raises StrictLoadingViolationError",
            fix_applied="Set strict_loading: false on the association",
            fix_worked=True,
        )
        retriever = HybridRetriever(
            kb_store=kb_store,
            error_store=error_store,
            verified_fix_boost=0.2,
        )
        results = retriever.retrieve("ActiveRecord strict loading violation")

        verified_results = [r for r in results if r["metadata"].get("fix_worked") == "True"]
        unverified_results = [r for r in results if r["source"] == "error_memory"
                              and r["metadata"].get("fix_worked") == "False"]
        assert len(verified_results) > 0
        if unverified_results:
            assert verified_results[0]["score"] > unverified_results[0]["score"]

    def test_library_filter_scopes_kb_results(self, kb_store, error_store):
        """Retrieval with library='bundler' returns bundler-tagged docs."""
        retriever = HybridRetriever(kb_store=kb_store, error_store=error_store)
        results = retriever.retrieve("gem upgrade install", library="bundler", n_results=6)

        kb_results = [r for r in results if r["source"] == "knowledge_base"]
        if kb_results:
            assert all(r["metadata"].get("library") == "bundler" for r in kb_results)

    def test_results_sorted_by_score_descending(self, kb_store, error_store):
        """Retriever always returns results in descending score order."""
        error_store.store_error(
            library="rails", from_version="7.0", to_version="7.1",
            error_message="migration column type error", fix_worked=True,
        )
        retriever = HybridRetriever(kb_store=kb_store, error_store=error_store)
        results = retriever.retrieve("rails migration column type")

        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)
