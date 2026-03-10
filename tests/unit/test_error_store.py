"""Unit tests for the error memory store."""
import pytest
from unittest.mock import MagicMock
from gemlift.memory.error_store import ErrorStore


@pytest.fixture
def mock_vector_store():
    vs = MagicMock()
    vs.query.return_value = []
    return vs


@pytest.fixture
def error_store(mock_vector_store):
    return ErrorStore(vector_store=mock_vector_store)


class TestErrorStore:
    def test_store_error_returns_id(self, error_store):
        uid = error_store.store_error(
            library="rails",
            from_version="7.0",
            to_version="7.1",
            error_message="Something broke",
        )
        assert isinstance(uid, str)
        assert len(uid) == 32  # MD5 hex

    def test_store_error_calls_upsert(self, error_store, mock_vector_store):
        error_store.store_error(
            library="rails",
            from_version="7.0",
            to_version="7.1",
            error_message="Something broke",
        )
        mock_vector_store.upsert.assert_called_once()

    def test_stored_document_contains_error_info(self, error_store, mock_vector_store):
        error_store.store_error(
            library="rails",
            from_version="7.0",
            to_version="7.1",
            error_message="NameError: something",
            context_code="gem 'rails'",
        )
        call = mock_vector_store.upsert.call_args
        texts = call[1]["texts"] if call[1] else call[0][1]
        assert "rails" in texts[0]
        assert "7.0" in texts[0]
        assert "7.1" in texts[0]
        assert "NameError: something" in texts[0]

    def test_unverified_error_marked_unverified(self, error_store, mock_vector_store):
        error_store.store_error(
            library="rails", from_version="7.0", to_version="7.1",
            error_message="error", fix_worked=False,
        )
        call = mock_vector_store.upsert.call_args
        texts = call[1]["texts"] if call[1] else call[0][1]
        assert "UNVERIFIED" in texts[0]

    def test_verified_fix_marked_correctly(self, error_store, mock_vector_store):
        error_store.store_error(
            library="rails", from_version="7.0", to_version="7.1",
            error_message="error", fix_applied="the fix", fix_worked=True,
        )
        call = mock_vector_store.upsert.call_args
        texts = call[1]["texts"] if call[1] else call[0][1]
        assert "VERIFIED WORKING" in texts[0]

    def test_same_error_produces_same_id(self, error_store):
        uid1 = error_store.store_error("rails", "7.0", "7.1", "same error")
        uid2 = error_store.store_error("rails", "7.0", "7.1", "same error")
        assert uid1 == uid2

    def test_confirm_fix_updates_document(self, error_store, mock_vector_store):
        mock_vector_store._get_collection = MagicMock()
        mock_col = MagicMock()
        mock_vector_store._get_collection.return_value = mock_col
        mock_col.get.return_value = {
            "documents": ["UPGRADE ERROR...\nFIX STATUS: UNVERIFIED\nFIX APPLIED:\nNone yet"],
            "metadatas": [{"fix_worked": "False"}],
        }
        error_store.confirm_fix("abc123", "Use this fix")
        mock_col.upsert.assert_called_once()
        upserted_doc = mock_col.upsert.call_args[1]["documents"][0]
        assert "VERIFIED WORKING" in upserted_doc

    def test_search_similar_delegates_to_vector_store(self, error_store, mock_vector_store):
        mock_vector_store.query.return_value = [{"text": "past error", "metadata": {}, "distance": 0.2}]
        results = error_store.search_similar("rails upgrade error")
        mock_vector_store.query.assert_called_once()
        assert len(results) == 1

    def test_metadata_contains_type_field(self, error_store, mock_vector_store):
        error_store.store_error("rails", "7.0", "7.1", "error")
        call = mock_vector_store.upsert.call_args
        metadatas = call[1]["metadatas"] if call[1] else call[0][2]
        assert metadatas[0]["type"] == "error_memory"
