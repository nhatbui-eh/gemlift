"""Tests for text splitter implementations — written before implementation (TDD)."""

import pytest
from langchain_core.documents import Document

from gemlift.indexing.splitter.recursive import get_splitter


def test_get_splitter_returns_recursive_by_default():
    splitter = get_splitter()
    assert splitter is not None


def test_get_splitter_recursive_strategy():
    splitter = get_splitter(strategy="recursive")
    assert splitter is not None


def test_get_splitter_unknown_strategy_raises():
    with pytest.raises(ValueError, match="Unknown splitter"):
        get_splitter(strategy="nonexistent")


def test_recursive_splitter_respects_chunk_size(sample_docs):
    chunk_size = 200
    splitter = get_splitter(strategy="recursive", chunk_size=chunk_size, chunk_overlap=0)
    chunks = splitter.split_documents(sample_docs)

    assert len(chunks) > 0
    for chunk in chunks:
        # Allow some tolerance for the splitter
        assert len(chunk.page_content) <= chunk_size * 1.5, (
            f"Chunk too large: {len(chunk.page_content)} > {chunk_size * 1.5}"
        )


def test_recursive_splitter_preserves_metadata(sample_docs):
    splitter = get_splitter(strategy="recursive", chunk_size=200, chunk_overlap=20)
    chunks = splitter.split_documents(sample_docs)

    for chunk in chunks:
        assert "library" in chunk.metadata
        assert "source" in chunk.metadata
        assert "doc_type" in chunk.metadata


def test_recursive_splitter_produces_multiple_chunks(sample_docs):
    splitter = get_splitter(strategy="recursive", chunk_size=200, chunk_overlap=20)
    chunks = splitter.split_documents(sample_docs)
    # Each doc is ~1000 chars so with chunk_size=200 we get several chunks
    assert len(chunks) > len(sample_docs)


def test_recursive_splitter_chunk_overlap(sample_docs):
    splitter_no_overlap = get_splitter(
        strategy="recursive", chunk_size=300, chunk_overlap=0
    )
    splitter_with_overlap = get_splitter(
        strategy="recursive", chunk_size=300, chunk_overlap=100
    )

    chunks_no_overlap = splitter_no_overlap.split_documents(sample_docs)
    chunks_with_overlap = splitter_with_overlap.split_documents(sample_docs)

    # With overlap we get at least as many chunks
    assert len(chunks_with_overlap) >= len(chunks_no_overlap)


def test_recursive_splitter_metadata_library_values(sample_docs):
    splitter = get_splitter(strategy="recursive", chunk_size=200, chunk_overlap=20)
    chunks = splitter.split_documents(sample_docs)

    libraries = {chunk.metadata["library"] for chunk in chunks}
    assert "rails" in libraries
    assert "ruby" in libraries
