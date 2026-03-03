"""Vector store implementations — Chroma-backed, swappable via factory."""

from __future__ import annotations

from gemlift import config
from gemlift.interfaces import VectorStoreProtocol


def _patch_pydantic_v1_for_python314() -> None:
    """Patch pydantic.v1 to handle untyped None fields on Python 3.14+.

    chromadb uses pydantic v1 compat which doesn't handle `type=Undefined`
    for fields defaulting to None on Python 3.14.
    """
    import sys
    if sys.version_info < (3, 14):
        return
    try:
        import pydantic.v1.fields as pf
        from pydantic.v1.fields import Undefined

        original = pf.ModelField._set_default_and_type

        def _patched(self: pf.ModelField) -> None:
            if self.type_ is Undefined and self.default is None:
                self.type_ = type(None)
                self.outer_type_ = self.type_
                self.annotation = self.type_
                return
            original(self)

        pf.ModelField._set_default_and_type = _patched
    except Exception:
        pass  # If pydantic.v1 is not available, skip


_patch_pydantic_v1_for_python314()


def get_vector_store(
    backend: str = "chroma",
    persist_directory: str | None = None,
    collection_name: str | None = None,
) -> VectorStoreProtocol:
    """Return a vector store for the given backend.

    Args:
        backend: "chroma" (default) or "faiss".
        persist_directory: Path for Chroma persistence.
        collection_name: Chroma collection name.

    Returns:
        A VectorStoreProtocol-compatible store.
    """
    if backend == "chroma":
        from langchain_chroma import Chroma

        from gemlift.indexing.embeddings import get_embedder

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
