"""RAG evaluation tests using ragas metrics."""

import json
import os

import pytest
from langchain_core.documents import Document
from unittest.mock import MagicMock, patch

from gemlift.evaluation.metrics import precision_at_k, mean_reciprocal_rank
from gemlift.indexing.repository.chroma import get_vector_store
from gemlift.retrieval.retriever import build_retriever


# ---- Unit tests for manual retrieval metrics ----

def test_precision_at_k_perfect():
    retrieved = ["doc1", "doc2", "doc3"]
    relevant = {"doc1", "doc2", "doc3"}
    assert precision_at_k(retrieved, relevant, k=3) == 1.0


def test_precision_at_k_none():
    retrieved = ["doc4", "doc5", "doc6"]
    relevant = {"doc1", "doc2", "doc3"}
    assert precision_at_k(retrieved, relevant, k=3) == 0.0


def test_precision_at_k_partial():
    retrieved = ["doc1", "doc4", "doc2"]
    relevant = {"doc1", "doc2", "doc3"}
    assert abs(precision_at_k(retrieved, relevant, k=3) - 2 / 3) < 1e-9


def test_precision_at_k_respects_k():
    retrieved = ["doc1", "doc2", "doc4", "doc5"]
    relevant = {"doc1", "doc2", "doc3"}
    # k=2: only check first 2, both relevant → 1.0
    assert precision_at_k(retrieved, relevant, k=2) == 1.0
    # k=4: 2 out of 4 relevant → 0.5
    assert precision_at_k(retrieved, relevant, k=4) == 0.5


def test_mrr_first_hit():
    retrieved = ["doc1", "doc2", "doc3"]
    relevant = {"doc1"}
    assert mean_reciprocal_rank(retrieved, relevant) == 1.0


def test_mrr_second_hit():
    retrieved = ["doc4", "doc1", "doc2"]
    relevant = {"doc1"}
    assert abs(mean_reciprocal_rank(retrieved, relevant) - 0.5) < 1e-9


def test_mrr_no_hit():
    retrieved = ["doc4", "doc5", "doc6"]
    relevant = {"doc1", "doc2"}
    assert mean_reciprocal_rank(retrieved, relevant) == 0.0


# ---- Integration: retrieval quality on sample data ----

def test_retrieval_precision_on_sample_data(tmp_chroma_dir):
    store = get_vector_store(backend="chroma", persist_directory=tmp_chroma_dir)
    docs = [
        Document(
            page_content="Rails 7.1 upgrade guide: update Gemfile, run bundle update rails.",
            metadata={"library": "rails", "doc_id": "rails_upgrade"},
        ),
        Document(
            page_content="Ruby 3.2 release notes: YJIT enabled by default, pattern matching improvements.",
            metadata={"library": "ruby", "doc_id": "ruby_3_2"},
        ),
        Document(
            page_content="Bundler gem management: use bundle install to install gems.",
            metadata={"library": "bundler", "doc_id": "bundler_docs"},
        ),
        Document(
            page_content="Rails asset pipeline: configure in config/initializers.",
            metadata={"library": "rails", "doc_id": "rails_assets"},
        ),
        Document(
            page_content="Ruby on Rails ActiveRecord migration guide for database changes.",
            metadata={"library": "rails", "doc_id": "rails_migrations"},
        ),
    ]
    store.add_documents(docs)

    retriever = build_retriever(store, k=3)
    results = retriever.invoke("How to upgrade Rails?")

    retrieved_ids = [r.metadata.get("doc_id", "") for r in results]
    relevant_ids = {"rails_upgrade", "rails_assets", "rails_migrations"}

    precision = precision_at_k(retrieved_ids, relevant_ids, k=3)
    assert precision > 0.0, f"Expected precision > 0, got {precision}"
