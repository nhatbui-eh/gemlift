"""Text splitter implementations: recursive character and semantic."""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from gemlift import config
from gemlift.indexing.splitter.text_splitter import TextSplitterProtocol

try:
    from langchain_experimental.text_splitter import SemanticChunker
except ImportError:
    SemanticChunker = None  # type: ignore[assignment,misc]


def get_splitter(
    strategy: str = "recursive",
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> TextSplitterProtocol:
    """Return a text splitter for the given strategy.

    Args:
        strategy: "recursive" or "semantic".
        chunk_size: Override default chunk size.
        chunk_overlap: Override default chunk overlap.

    Returns:
        A TextSplitterProtocol-compatible splitter.
    """
    _chunk_size = chunk_size if chunk_size is not None else config.CHUNK_SIZE
    _chunk_overlap = chunk_overlap if chunk_overlap is not None else config.CHUNK_OVERLAP

    if strategy == "recursive":
        return RecursiveCharacterTextSplitter(
            chunk_size=_chunk_size,
            chunk_overlap=_chunk_overlap,
        )

    if strategy == "semantic":
        if SemanticChunker is None:
            raise ImportError(
                "langchain-experimental is required for semantic splitting. "
                "Run: uv add langchain-experimental"
            )
        from gemlift.indexing.embedding.huggingface import get_embedder
        return SemanticChunker(embeddings=get_embedder())

    raise ValueError(
        f"Unknown splitter: {strategy!r}. Choose 'recursive' or 'semantic'."
    )
