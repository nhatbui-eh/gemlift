"""Hybrid retriever: combines knowledge base + error memory with scoring."""
import logging

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Retrieves from knowledge base and error memory, boosting verified fixes.
    Score = 1 - cosine_distance. Verified fixes get an additional boost.
    """

    def __init__(self, kb_store, error_store, verified_fix_boost: float = 0.2):
        self.kb_store = kb_store
        self.error_store = error_store
        self.verified_fix_boost = verified_fix_boost

    def retrieve(
        self,
        query: str,
        library: str | None = None,
        n_results: int = 6,
    ) -> list[dict]:
        where = None
        if library:
            where = {"library": library}

        # Knowledge base results
        kb_chunks = self.kb_store.query(query_text=query, n_results=n_results, where=where)
        results = []
        for chunk in kb_chunks:
            results.append({
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "score": 1.0 - chunk["distance"],
                "source": "knowledge_base",
            })

        # Error memory results
        error_chunks = self.error_store.search_similar(query, n_results=4)
        for chunk in error_chunks:
            meta = chunk["metadata"]
            boost = self.verified_fix_boost if meta.get("fix_worked") == "True" else 0.0
            results.append({
                "text": chunk["text"],
                "metadata": meta,
                "score": (1.0 - chunk["distance"]) + boost,
                "source": "error_memory",
            })

        # Sort by score descending, deduplicate by text prefix
        seen = set()
        deduped = []
        for r in sorted(results, key=lambda x: x["score"], reverse=True):
            key = r["text"][:100]
            if key not in seen:
                seen.add(key)
                deduped.append(r)

        return deduped[:n_results]
