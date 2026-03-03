"""Tests for embedding implementations — written before implementation (TDD)."""

import math
from pathlib import Path

import pytest

from gemlift import config
from gemlift.indexing.embedding.huggingface import get_embedder

# Local model path (downloaded via curl -k to avoid corporate proxy SSL issues)
LOCAL_MODEL_PATH = str(Path(config.BASE_DIR) / "data" / "models" / "all-MiniLM-L6-v2")


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x**2 for x in a))
    norm_b = math.sqrt(sum(x**2 for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def test_get_embedder_returns_embedder():
    embedder = get_embedder()
    assert embedder is not None


def test_get_embedder_accepts_model_name():
    embedder = get_embedder(model_name=LOCAL_MODEL_PATH)
    assert embedder is not None


def test_get_embedder_unknown_model_raises():
    with pytest.raises((ValueError, Exception, OSError)):
        embedder = get_embedder(model_name="/nonexistent/model/path/xyz")
        # Force loading by actually embedding something
        embedder.embed_query("test")


def test_embed_documents_returns_list_of_vectors():
    embedder = get_embedder()
    texts = ["Rails 7.1 release notes", "Ruby 3.2 performance improvements"]
    embeddings = embedder.embed_documents(texts)

    assert isinstance(embeddings, list)
    assert len(embeddings) == len(texts)
    for emb in embeddings:
        assert isinstance(emb, list)
        assert all(isinstance(x, float) for x in emb)


def test_embed_documents_correct_dimensionality():
    embedder = get_embedder(model_name=LOCAL_MODEL_PATH)
    texts = ["test text"]
    embeddings = embedder.embed_documents(texts)

    # all-MiniLM-L6-v2 produces 384-dimensional embeddings
    assert len(embeddings[0]) == 384


def test_embed_query_returns_vector():
    embedder = get_embedder()
    vector = embedder.embed_query("How to upgrade Rails?")

    assert isinstance(vector, list)
    assert all(isinstance(x, float) for x in vector)
    assert len(vector) == 384


def test_similar_texts_have_higher_cosine_similarity():
    embedder = get_embedder()

    rails_text_1 = "How to upgrade Rails from 7.0 to 7.1"
    rails_text_2 = "Rails upgrade guide from version 7.0 to 7.1"
    unrelated_text = "Python machine learning neural networks deep learning"

    vec1 = embedder.embed_query(rails_text_1)
    vec2 = embedder.embed_query(rails_text_2)
    vec_unrelated = embedder.embed_query(unrelated_text)

    sim_similar = cosine_similarity(vec1, vec2)
    sim_dissimilar = cosine_similarity(vec1, vec_unrelated)

    assert sim_similar > sim_dissimilar, (
        f"Similar texts should have higher cosine similarity: "
        f"similar={sim_similar:.3f}, dissimilar={sim_dissimilar:.3f}"
    )


def test_embed_documents_batch_consistency():
    embedder = get_embedder()
    texts = ["Rails upgrade guide", "Ruby performance tips", "Gem dependency management"]
    embeddings = embedder.embed_documents(texts)

    assert len(embeddings) == 3
    # All vectors should have the same dimensionality
    dims = [len(e) for e in embeddings]
    assert len(set(dims)) == 1, f"All embeddings should have same dim, got: {dims}"
