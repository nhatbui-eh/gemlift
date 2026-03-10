"""Sentence-transformer embedder (local, free)."""
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class SentenceTransformerEmbedder:
    def __init__(self, model_path: str | None = None, model_name: str = "all-MiniLM-L6-v2"):
        self._model_path = model_path
        self._model_name = model_name
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer
        path = self._model_path
        if path and Path(path).exists():
            logger.info("Loading embedding model from %s", path)
            self._model = SentenceTransformer(path)
        else:
            logger.info("Downloading embedding model %s", self._model_name)
            self._model = SentenceTransformer(self._model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        self._load()
        embeddings = self._model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]
