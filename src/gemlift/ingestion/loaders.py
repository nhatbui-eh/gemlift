"""Document loaders — WebBaseLoader wrappers with metadata injection."""

from __future__ import annotations

import logging

from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def load_documents(sources: list[dict]) -> list[Document]:
    """Load documents from a list of source metadata dicts.

    Each source dict must have keys: url, library, doc_type.
    Optional keys: version.

    Returns:
        List of Document objects with enriched metadata.
    """
    all_docs: list[Document] = []

    for source in sources:
        url = source["url"]
        try:
            loader = WebBaseLoader(url)
            docs = loader.load()
            for doc in docs:
                doc.metadata.setdefault("source", url)
                doc.metadata["library"] = source["library"]
                doc.metadata["doc_type"] = source["doc_type"]
                if "version" in source:
                    doc.metadata["version"] = source["version"]
            all_docs.extend(docs)
            logger.info("Loaded %d docs from %s", len(docs), url)
        except Exception as exc:
            logger.warning("Failed to load %s: %s", url, exc)

    return all_docs
