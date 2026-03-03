"""Integration tests for the ingestion pipeline."""

import pytest
from langchain_core.documents import Document

from gemlift.ingestion.pipeline import run_ingestion


def test_ingestion_pipeline_indexes_documents(mocker, tmp_chroma_dir):
    """Test full crawl→chunk→index flow."""
    mock_docs = [
        Document(
            page_content="Rails 7.1 release notes. " * 30,
            metadata={
                "source": "https://guides.rubyonrails.org/7_1_release_notes.html",
                "library": "rails",
                "doc_type": "release_notes",
            },
        ),
        Document(
            page_content="Upgrading to Rails 7.1. " * 30,
            metadata={
                "source": "https://guides.rubyonrails.org/upgrading_ruby_on_rails.html",
                "library": "rails",
                "doc_type": "upgrade_guide",
            },
        ),
    ]

    mocker.patch("gemlift.ingestion.pipeline.load_documents", return_value=mock_docs)

    state = run_ingestion(
        library="rails",
        splitter_strategy="recursive",
        persist_directory=tmp_chroma_dir,
    )

    assert state["indexed_count"] > 0
    assert len(state["chunked_docs"]) > 0


def test_ingestion_pipeline_returns_state(mocker, tmp_chroma_dir):
    mock_docs = [
        Document(
            page_content="Ruby 3.2 features. " * 30,
            metadata={"source": "https://ruby-lang.org", "library": "ruby", "doc_type": "release_notes"},
        )
    ]
    mocker.patch("gemlift.ingestion.pipeline.load_documents", return_value=mock_docs)

    state = run_ingestion(
        library="ruby",
        splitter_strategy="recursive",
        persist_directory=tmp_chroma_dir,
    )

    assert "raw_docs" in state
    assert "chunked_docs" in state
    assert "indexed_count" in state
    assert state["indexed_count"] == len(state["chunked_docs"])
