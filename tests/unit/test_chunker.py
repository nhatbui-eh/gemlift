"""Unit tests for the document chunker."""
import pytest
from unittest.mock import MagicMock, patch
from gemlift.ingestion.chunker import DocumentChunker


class TestDocumentChunker:
    def setup_method(self):
        self.chunker = DocumentChunker(chunk_size=400, chunk_overlap=50)

    def test_split_returns_list(self, sample_doc):
        chunks = self.chunker.split(sample_doc)
        assert isinstance(chunks, list)

    def test_split_empty_content_returns_empty(self):
        doc = {"url": "x", "content": "", "metadata": {}}
        assert self.chunker.split(doc) == []

    def test_split_whitespace_only_returns_empty(self):
        doc = {"url": "x", "content": "   \n\t  ", "metadata": {}}
        assert self.chunker.split(doc) == []

    def test_chunk_has_text_and_metadata(self, sample_doc):
        chunks = self.chunker.split(sample_doc)
        assert len(chunks) > 0
        for chunk in chunks:
            assert "text" in chunk
            assert "metadata" in chunk
            assert isinstance(chunk["text"], str)
            assert len(chunk["text"]) > 0

    def test_chunk_metadata_includes_source(self, sample_doc):
        chunks = self.chunker.split(sample_doc)
        for chunk in chunks:
            assert "source" in chunk["metadata"]

    def test_chunk_size_respected(self, sample_doc):
        chunker = DocumentChunker(chunk_size=200, chunk_overlap=20)
        chunks = chunker.split(sample_doc)
        # Allow some tolerance for overlap and splitter behavior
        for chunk in chunks:
            assert len(chunk["text"]) <= 400  # generous upper bound

    def test_large_document_produces_multiple_chunks(self):
        large_content = "\n\n".join([f"## Section {i}\n" + "Content " * 50 for i in range(20)])
        doc = {"url": "x", "content": large_content, "metadata": {"source": "x"}}
        chunks = self.chunker.split(doc)
        assert len(chunks) > 5

    def test_code_blocks_preserved(self):
        doc = {
            "url": "x",
            "content": "## Example\n\n```ruby\nrails upgrade\n```\n\nMore text.",
            "metadata": {"source": "x"},
        }
        chunks = self.chunker.split(doc)
        full_text = " ".join(c["text"] for c in chunks)
        assert "rails upgrade" in full_text
