"""Unit tests for ChromaDB vector store."""
import pytest
from unittest.mock import MagicMock, patch
from gemlift.indexing.vector_store import ChromaVectorStore


@pytest.fixture
def mock_chroma(tmp_path):
    store = ChromaVectorStore(
        chroma_path=str(tmp_path / "chroma"),
        collection_name="test_collection",
    )
    mock_col = MagicMock()
    store._collection = mock_col
    return store, mock_col


class TestChromaVectorStore:
    def test_upsert_calls_collection(self, mock_chroma):
        store, mock_col = mock_chroma
        store.upsert(
            ids=["id1", "id2"],
            texts=["text1", "text2"],
            metadatas=[{"key": "val"}, {"key": "val2"}],
        )
        mock_col.upsert.assert_called_once()

    def test_upsert_sanitizes_metadata(self, mock_chroma):
        store, mock_col = mock_chroma
        store.upsert(
            ids=["id1"],
            texts=["text"],
            metadatas=[{"list_val": [1, 2, 3], "str_val": "ok", "int_val": 42}],
        )
        call_kwargs = mock_col.upsert.call_args
        metadatas = call_kwargs[1]["metadatas"] if call_kwargs[1] else call_kwargs[0][2]
        assert metadatas[0]["str_val"] == "ok"
        assert metadatas[0]["int_val"] == 42
        # list should be stringified
        assert isinstance(metadatas[0]["list_val"], str)

    def test_query_returns_list_of_dicts(self, mock_chroma):
        store, mock_col = mock_chroma
        mock_col.count.return_value = 5
        mock_col.query.return_value = {
            "documents": [["doc1", "doc2"]],
            "metadatas": [[{"source": "x"}, {"source": "y"}]],
            "distances": [[0.1, 0.3]],
        }
        results = store.query("test query", n_results=2)
        assert len(results) == 2
        assert results[0]["text"] == "doc1"
        assert results[0]["distance"] == 0.1

    def test_query_returns_empty_when_no_documents(self, mock_chroma):
        store, mock_col = mock_chroma
        mock_col.count.return_value = 0
        results = store.query("test query")
        assert results == []

    def test_count_returns_integer(self, mock_chroma):
        store, mock_col = mock_chroma
        mock_col.count.return_value = 42
        assert store.count() == 42

    def test_query_handles_exception(self, mock_chroma):
        store, mock_col = mock_chroma
        mock_col.count.side_effect = Exception("DB error")
        results = store.query("test")
        assert results == []
