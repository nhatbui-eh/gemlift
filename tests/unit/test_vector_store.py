"""Tests for vector store implementations — written before implementation (TDD)."""

import pytest
from langchain_core.documents import Document

from gemlift.indexing.repository.chroma import get_vector_store


def test_get_vector_store_chroma(tmp_chroma_dir):
    store = get_vector_store(backend="chroma", persist_directory=tmp_chroma_dir)
    assert store is not None


def test_get_vector_store_unknown_backend_raises(tmp_chroma_dir):
    with pytest.raises(ValueError, match="Unknown backend"):
        get_vector_store(backend="nonexistent", persist_directory=tmp_chroma_dir)


def test_add_and_search_documents(tmp_chroma_dir):
    store = get_vector_store(backend="chroma", persist_directory=tmp_chroma_dir)
    docs = [
        Document(
            page_content="Rails 7.1 upgrade guide with new features",
            metadata={"library": "rails", "version": "7.1"},
        ),
        Document(
            page_content="Ruby 3.2 performance improvements with YJIT",
            metadata={"library": "ruby", "version": "3.2"},
        ),
    ]
    store.add_documents(docs)

    results = store.similarity_search("Rails upgrade", k=2)
    assert len(results) > 0
    # Should find the Rails document
    texts = [r.page_content for r in results]
    assert any("Rails" in t for t in texts)


def test_similarity_search_returns_k_results(tmp_chroma_dir):
    store = get_vector_store(backend="chroma", persist_directory=tmp_chroma_dir)
    docs = [
        Document(
            page_content=f"Document {i} about gem upgrades and Ruby on Rails",
            metadata={"library": "rails", "index": i},
        )
        for i in range(5)
    ]
    store.add_documents(docs)

    results = store.similarity_search("gem upgrade", k=3)
    assert len(results) == 3


def test_similarity_search_metadata_preserved(tmp_chroma_dir):
    store = get_vector_store(backend="chroma", persist_directory=tmp_chroma_dir)
    docs = [
        Document(
            page_content="Rails 7.1 upgrade from 7.0",
            metadata={"library": "rails", "version": "7.1", "doc_type": "upgrade_guide"},
        )
    ]
    store.add_documents(docs)

    results = store.similarity_search("Rails upgrade", k=1)
    assert len(results) > 0
    assert results[0].metadata["library"] == "rails"
    assert results[0].metadata["version"] == "7.1"


def test_similarity_search_with_filter(tmp_chroma_dir):
    store = get_vector_store(backend="chroma", persist_directory=tmp_chroma_dir)
    docs = [
        Document(
            page_content="Rails 7.1 upgrade guide steps and migration",
            metadata={"library": "rails"},
        ),
        Document(
            page_content="Ruby 3.2 new features and performance with YJIT enabled",
            metadata={"library": "ruby"},
        ),
        Document(
            page_content="Rails asset pipeline configuration and changes",
            metadata={"library": "rails"},
        ),
    ]
    store.add_documents(docs)

    results = store.similarity_search(
        "upgrade guide", k=5, filter={"library": "rails"}
    )
    assert all(r.metadata["library"] == "rails" for r in results)


def test_as_retriever_returns_retriever(tmp_chroma_dir):
    store = get_vector_store(backend="chroma", persist_directory=tmp_chroma_dir)
    docs = [
        Document(
            page_content="Rails upgrade documentation",
            metadata={"library": "rails"},
        )
    ]
    store.add_documents(docs)
    retriever = store.as_retriever(search_kwargs={"k": 2})
    assert retriever is not None
