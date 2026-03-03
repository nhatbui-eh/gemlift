"""Embedding implementations wrapping HuggingFace sentence-transformers."""

from __future__ import annotations

from gemlift import config
from gemlift.interfaces import EmbedderProtocol


def get_embedder(model_name: str | None = None) -> EmbedderProtocol:
    """Return an embedder for the given model.

    Args:
        model_name: HuggingFace model name. Defaults to config.EMBEDDING_MODEL.

    Returns:
        An EmbedderProtocol-compatible embedder.
    """
    from langchain_huggingface import HuggingFaceEmbeddings

    _model = model_name if model_name is not None else config.EMBEDDING_MODEL
    return HuggingFaceEmbeddings(model_name=_model)
