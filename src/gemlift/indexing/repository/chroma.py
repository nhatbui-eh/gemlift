"""Chroma vector store implementation."""

from __future__ import annotations

import sys

from gemlift import config
from gemlift.indexing.repository.vector_store import VectorStoreProtocol

# Patch pydantic.v1 BEFORE importing langchain_chroma/chromadb.
# chromadb uses pydantic.v1 compat which doesn't handle `type=Undefined`
# for fields defaulting to None on Python 3.14+.
if sys.version_info >= (3, 14):
    try:
        import pydantic.v1.fields as _pf
        from pydantic.v1.fields import Undefined as _Undefined

        _original_set_default = _pf.ModelField._set_default_and_type

        def _patched_set_default(self: _pf.ModelField) -> None:
            if self.type_ is _Undefined and self.default is None:
                self.type_ = type(None)
                self.outer_type_ = self.type_
                self.annotation = self.type_
                return
            _original_set_default(self)

        _pf.ModelField._set_default_and_type = _patched_set_default
    except Exception:
        pass

from langchain_chroma import Chroma  # noqa: E402 — must come after patch

from gemlift.indexing.embedding.huggingface import get_embedder  # noqa: E402


def get_vector_store(
    backend: str = "chroma",
    persist_directory: str | None = None,
    collection_name: str | None = None,
) -> VectorStoreProtocol:
    """Return a vector store for the given backend.

    Args:
        backend: "chroma" (default). Extend here to add "faiss", etc.
        persist_directory: Path for Chroma persistence.
        collection_name: Chroma collection name.

    Returns:
        A VectorStoreProtocol-compatible store.
    """
    if backend == "chroma":
        _persist_dir = persist_directory or config.CHROMA_DB_PATH
        _collection = collection_name or config.CHROMA_COLLECTION
        return Chroma(
            collection_name=_collection,
            embedding_function=get_embedder(),
            persist_directory=_persist_dir,
        )

    raise ValueError(
        f"Unknown backend: {backend!r}. Supported: 'chroma'."
    )
