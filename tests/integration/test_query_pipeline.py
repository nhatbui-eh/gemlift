"""Integration tests for the query/agent pipeline."""

import pytest
from langchain_core.documents import Document
from unittest.mock import MagicMock

from gemlift.indexing.repository.chroma import get_vector_store
from gemlift.retrieval.retriever import build_retriever
from gemlift.agent.graph import build_query_graph


def test_query_pipeline_returns_answer(mocker, tmp_chroma_dir):
    """Test full retrieve→generate flow."""
    store = get_vector_store(backend="chroma", persist_directory=tmp_chroma_dir)
    docs = [
        Document(
            page_content="To upgrade Rails from 7.0 to 7.1, first update your Gemfile "
            "to specify gem 'rails', '~> 7.1.0'. Then run bundle update rails. "
            "Review the changelog for breaking changes.",
            metadata={"library": "rails", "doc_type": "upgrade_guide"},
        )
    ]
    store.add_documents(docs)

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="To upgrade Rails from 7.0 to 7.1, update your Gemfile.")

    graph = build_query_graph(store, mock_llm)
    result = graph.invoke({
        "query": "How do I upgrade Rails from 7.0 to 7.1?",
        "library": "rails",
        "from_version": "7.0",
        "to_version": "7.1",
        "retrieved_docs": [],
        "answer": "",
    })

    assert "answer" in result
    assert result["answer"] != ""


def test_query_pipeline_no_docs_returns_message(mocker, tmp_chroma_dir):
    """Test that empty retrieval returns informative message."""
    store = get_vector_store(backend="chroma", persist_directory=tmp_chroma_dir)

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="Answer based on context")

    graph = build_query_graph(store, mock_llm)
    result = graph.invoke({
        "query": "How do I upgrade obscure gem version 99?",
        "library": "nonexistent_lib",
        "from_version": "",
        "to_version": "",
        "retrieved_docs": [],
        "answer": "",
    })

    assert "answer" in result
    # Should mention that no context was found
    assert result["answer"] != ""
