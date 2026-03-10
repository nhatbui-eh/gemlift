"""ChromaDB vector store wrapper."""
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def _patch_pydantic_v1_for_python314():
    """Fix chromadb/pydantic.v1 compatibility on Python 3.14+."""
    if sys.version_info < (3, 14):
        return
    try:
        import pydantic.v1 as pydantic_v1
        import sys as _sys
        _sys.modules.setdefault("pydantic.v1", pydantic_v1)
    except ImportError:
        pass


class ChromaVectorStore:
    def __init__(self, chroma_path: str, collection_name: str, embedding_fn=None):
        _patch_pydantic_v1_for_python314()
        self.chroma_path = chroma_path
        self.collection_name = collection_name
        self._embedding_fn = embedding_fn
        self._collection = None

    def _get_collection(self):
        if self._collection is not None:
            return self._collection
        import chromadb
        Path(self.chroma_path).mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=self.chroma_path)
        kwargs = {"name": self.collection_name, "metadata": {"hnsw:space": "cosine"}}
        if self._embedding_fn:
            kwargs["embedding_function"] = self._embedding_fn
        self._collection = client.get_or_create_collection(**kwargs)
        return self._collection

    def upsert(self, ids: list[str], texts: list[str], metadatas: list[dict]) -> None:
        col = self._get_collection()
        # Sanitize metadatas — chromadb only accepts str/int/float/bool
        clean_meta = []
        for m in metadatas:
            clean_meta.append({k: str(v) if not isinstance(v, (str, int, float, bool)) else v
                                for k, v in m.items()})
        col.upsert(ids=ids, documents=texts, metadatas=clean_meta)

    def query(self, query_text: str, n_results: int = 6, where: dict | None = None) -> list[dict]:
        col = self._get_collection()
        try:
            count = col.count()
            actual_n = min(n_results, count) if count > 0 else 0
            if actual_n == 0:
                return []
            kw: dict = dict(query_texts=[query_text], n_results=actual_n,
                            include=["documents", "metadatas", "distances"])
            if where:
                kw["where"] = where
            results = col.query(**kw)
            chunks = []
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                chunks.append({"text": doc, "metadata": meta, "distance": dist})
            return chunks
        except Exception as exc:
            logger.warning("Query failed: %s", exc)
            return []

    def count(self) -> int:
        try:
            return self._get_collection().count()
        except Exception:
            return 0

    def delete_collection(self) -> None:
        import chromadb
        client = chromadb.PersistentClient(path=self.chroma_path)
        try:
            client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = None
