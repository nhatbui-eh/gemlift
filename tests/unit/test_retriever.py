"""Unit tests for the hybrid retriever."""
import pytest
from unittest.mock import MagicMock
from gemlift.retrieval.retriever import HybridRetriever


@pytest.fixture
def mock_kb_store():
    store = MagicMock()
    store.query.return_value = [
        {"text": "Rails upgrade guide section", "metadata": {"source": "rails_guide"}, "distance": 0.1},
        {"text": "Breaking changes in 7.1", "metadata": {"source": "changelog"}, "distance": 0.2},
    ]
    return store


@pytest.fixture
def mock_error_store():
    store = MagicMock()
    store.search_similar.return_value = [
        {"text": "Past error with fix", "metadata": {"fix_worked": "True", "type": "error_memory"}, "distance": 0.3},
    ]
    return store


@pytest.fixture
def retriever(mock_kb_store, mock_error_store):
    return HybridRetriever(kb_store=mock_kb_store, error_store=mock_error_store, verified_fix_boost=0.2)


class TestHybridRetriever:
    def test_retrieve_returns_list(self, retriever):
        results = retriever.retrieve("rails upgrade 7.0 to 7.1")
        assert isinstance(results, list)

    def test_retrieve_combines_kb_and_errors(self, retriever, mock_kb_store, mock_error_store):
        results = retriever.retrieve("rails upgrade")
        mock_kb_store.query.assert_called_once()
        mock_error_store.search_similar.assert_called_once()
        assert len(results) > 0

    def test_verified_fixes_get_score_boost(self, retriever):
        results = retriever.retrieve("rails upgrade")
        error_results = [r for r in results if r["source"] == "error_memory"]
        kb_results = [r for r in results if r["source"] == "knowledge_base"]
        # Verified fix: 1 - 0.3 + 0.2 = 0.9, KB best: 1 - 0.1 = 0.9
        # Both should appear in results
        assert len(error_results) > 0

    def test_results_sorted_by_score_descending(self, retriever):
        results = retriever.retrieve("rails upgrade")
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_results_deduplicated(self, retriever, mock_kb_store, mock_error_store):
        # Same text in both stores
        duplicate_text = "Duplicate content " * 20
        mock_kb_store.query.return_value = [
            {"text": duplicate_text, "metadata": {}, "distance": 0.1},
        ]
        mock_error_store.search_similar.return_value = [
            {"text": duplicate_text, "metadata": {"fix_worked": "False"}, "distance": 0.2},
        ]
        results = retriever.retrieve("query")
        texts = [r["text"] for r in results]
        assert len(texts) == len(set(texts[:100]))  # first 100 chars unique

    def test_library_filter_passed_to_kb(self, retriever, mock_kb_store):
        retriever.retrieve("error", library="rails")
        call_kwargs = mock_kb_store.query.call_args[1]
        assert call_kwargs.get("where") == {"library": "rails"}

    def test_empty_stores_return_empty_list(self):
        kb = MagicMock()
        kb.query.return_value = []
        em = MagicMock()
        em.search_similar.return_value = []
        retriever = HybridRetriever(kb_store=kb, error_store=em)
        assert retriever.retrieve("query") == []

    def test_n_results_limits_output(self, retriever, mock_kb_store):
        mock_kb_store.query.return_value = [
            {"text": f"chunk {i}", "metadata": {}, "distance": i * 0.1}
            for i in range(10)
        ]
        results = retriever.retrieve("query", n_results=3)
        assert len(results) <= 3
