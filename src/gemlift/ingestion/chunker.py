"""Document chunking strategies using langchain text splitters."""
import logging
from typing import Any

logger = logging.getLogger(__name__)


class DocumentChunker:
    """Splits documents using markdown-header-aware chunking."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _get_splitters(self):
        try:
            from langchain_text_splitters import (
                MarkdownHeaderTextSplitter,
                RecursiveCharacterTextSplitter,
            )
        except ImportError:
            from langchain.text_splitter import (  # type: ignore[no-redef]
                MarkdownHeaderTextSplitter,
                RecursiveCharacterTextSplitter,
            )
        header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
            strip_headers=False,
        )
        char_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", "```", " "],
        )
        return header_splitter, char_splitter

    def split(self, doc: dict) -> list[dict]:
        """Split a crawled document into chunks with metadata."""
        content = doc.get("content", "")
        if not content.strip():
            return []

        header_splitter, char_splitter = self._get_splitters()

        try:
            header_chunks = header_splitter.split_text(content)
        except Exception as exc:
            logger.warning("Header split failed, falling back: %s", exc)
            header_chunks = []

        if not header_chunks:
            # Fallback: plain recursive split
            from langchain_core.documents import Document
            header_chunks = [Document(page_content=content, metadata={})]

        final_chunks = []
        for chunk in header_chunks:
            sub_chunks = char_splitter.split_documents([chunk])
            for sc in sub_chunks:
                merged_meta = {**doc.get("metadata", {}), **sc.metadata}
                final_chunks.append({"text": sc.page_content, "metadata": merged_meta})

        return final_chunks
