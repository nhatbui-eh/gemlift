"""Tests for retriever — written before implementation (TDD)."""

import pytest
from langchain_core.documents import Document

from gemlift.indexing.repository.chroma import get_vector_store
from gemlift.retrieval.retriever import build_retriever


def test_build_retriever_returns_retriever(tmp_chroma_dir):
    store = get_vector_store(backend="chroma", persist_directory=tmp_chroma_dir)
    docs = [
        Document(
            page_content="Rails 7.1 upgrade guide detailed instructions",
            metadata={"library": "rails"},
        )
    ]
    store.add_documents(docs)
    retriever = build_retriever(store, k=2)
    assert retriever is not None


def test_retriever_returns_top_k_docs(tmp_chroma_dir):
    store = get_vector_store(backend="chroma", persist_directory=tmp_chroma_dir)
    docs = [
        Document(
            page_content=f"Rails upgrade document {i} with important information",
            metadata={"library": "rails", "idx": i},
        )
        for i in range(5)
    ]
    store.add_documents(docs)

    retriever = build_retriever(store, k=3)
    results = retriever.invoke("Rails upgrade")

    assert len(results) <= 3


def test_retriever_preserves_metadata(tmp_chroma_dir):
    store = get_vector_store(backend="chroma", persist_directory=tmp_chroma_dir)
    docs = [
        Document(
            page_content="Rails 7.1 release notes and new features introduced",
            metadata={
                "library": "rails",
                "version": "7.1",
                "doc_type": "release_notes",
                "source": "https://example.com",
            },
        )
    ]
    store.add_documents(docs)

    retriever = build_retriever(store, k=1)
    results = retriever.invoke("Rails release notes")

    assert len(results) > 0
    doc = results[0]
    assert doc.metadata["library"] == "rails"
    assert doc.metadata["version"] == "7.1"


def test_retriever_with_filter(tmp_chroma_dir):
    store = get_vector_store(backend="chroma", persist_directory=tmp_chroma_dir)
    docs = [
        Document(
            page_content="Rails 7.1 upgrade guide steps and migration notes",
            metadata={"library": "rails"},
        ),
        Document(
            page_content="Ruby 3.2 new features performance improvements YJIT",
            metadata={"library": "ruby"},
        ),
    ]
    store.add_documents(docs)

    retriever = build_retriever(store, k=5, filter={"library": "rails"})
    results = retriever.invoke("upgrade")

    assert all(r.metadata["library"] == "rails" for r in results)


def test_retriever_returns_empty_for_no_match(tmp_chroma_dir):
    store = get_vector_store(backend="chroma", persist_directory=tmp_chroma_dir)
    # Add docs about a completely different topic
    docs = [
        Document(
            page_content="Rails upgrade documentation and migration guide",
            metadata={"library": "rails"},
        )
    ]
    store.add_documents(docs)

    retriever = build_retriever(store, k=5, filter={"library": "nonexistent"})
    results = retriever.invoke("Rails upgrade")

    assert len(results) == 0
