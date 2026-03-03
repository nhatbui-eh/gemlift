"""HuggingFace sentence-transformers embedding implementation."""

from __future__ import annotations

from langchain_huggingface import HuggingFaceEmbeddings

from gemlift import config
from gemlift.indexing.embedding.embedder import EmbedderProtocol


def get_embedder(model_name: str | None = None) -> EmbedderProtocol:
    """Return a HuggingFace embedder.

    Args:
        model_name: HuggingFace model name or local path.
                    Defaults to config.EMBEDDING_MODEL.

    Returns:
        An EmbedderProtocol-compatible embedder.
    """
    _model = model_name if model_name is not None else config.EMBEDDING_MODEL
    return HuggingFaceEmbeddings(model_name=_model)
