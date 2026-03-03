"""Tests for document loaders — written before implementation (TDD)."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from gemlift.ingestion.loaders import load_documents
from gemlift.ingestion.sources import SOURCES, get_sources_for_library


def test_sources_registry_is_not_empty():
    assert len(SOURCES) > 0


def test_sources_have_required_fields():
    for source in SOURCES:
        assert "url" in source
        assert "library" in source
        assert "doc_type" in source


def test_get_sources_for_rails():
    sources = get_sources_for_library("rails")
    assert len(sources) > 0
    for s in sources:
        assert s["library"] == "rails"


def test_get_sources_for_ruby():
    sources = get_sources_for_library("ruby")
    assert len(sources) > 0


def test_get_sources_for_all():
    sources = get_sources_for_library("all")
    assert len(sources) >= len(SOURCES)


def test_load_documents_returns_documents(mocker):
    mock_doc = Document(
        page_content="Rails 7.1 release notes content here",
        metadata={"source": "https://guides.rubyonrails.org/7_1_release_notes.html"},
    )

    mock_loader = MagicMock()
    mock_loader.load.return_value = [mock_doc]

    mocker.patch(
        "gemlift.ingestion.loaders.WebBaseLoader",
        return_value=mock_loader,
    )

    source = {
        "url": "https://guides.rubyonrails.org/7_1_release_notes.html",
        "library": "rails",
        "doc_type": "release_notes",
    }
    docs = load_documents([source])

    assert len(docs) > 0
    assert all(isinstance(d, Document) for d in docs)


def test_load_documents_sets_metadata(mocker):
    mock_doc = Document(
        page_content="Rails upgrade content",
        metadata={"source": "https://example.com/rails"},
    )

    mock_loader = MagicMock()
    mock_loader.load.return_value = [mock_doc]

    mocker.patch(
        "gemlift.ingestion.loaders.WebBaseLoader",
        return_value=mock_loader,
    )

    source = {
        "url": "https://example.com/rails",
        "library": "rails",
        "doc_type": "upgrade_guide",
    }
    docs = load_documents([source])

    for doc in docs:
        assert doc.metadata.get("library") == "rails"
        assert doc.metadata.get("doc_type") == "upgrade_guide"
        assert "source" in doc.metadata


def test_load_documents_handles_loader_error(mocker):
    mock_loader = MagicMock()
    mock_loader.load.side_effect = Exception("Network error")

    mocker.patch(
        "gemlift.ingestion.loaders.WebBaseLoader",
        return_value=mock_loader,
    )

    source = {
        "url": "https://example.com/broken",
        "library": "rails",
        "doc_type": "release_notes",
    }
    # Should not raise, should return empty list or handle gracefully
    docs = load_documents([source])
    assert isinstance(docs, list)
