"""Unit tests for the embedder."""
import pytest
from unittest.mock import MagicMock, patch
from gemlift.indexing.embeddings import SentenceTransformerEmbedder


class TestSentenceTransformerEmbedder:
    def test_embed_returns_list_of_lists(self):
        with patch("sentence_transformers.SentenceTransformer") as MockST:
            import numpy as np
            mock_model = MagicMock()
            mock_model.encode.return_value = np.array([[0.1] * 384, [0.2] * 384])
            MockST.return_value = mock_model

            embedder = SentenceTransformerEmbedder(model_name="test-model")
            result = embedder.embed(["text one", "text two"])

        assert isinstance(result, list)
        assert len(result) == 2
        assert isinstance(result[0], list)
        assert len(result[0]) == 384

    def test_embed_query_returns_single_vector(self):
        with patch("sentence_transformers.SentenceTransformer") as MockST:
            import numpy as np
            mock_model = MagicMock()
            mock_model.encode.return_value = np.array([[0.1] * 384])
            MockST.return_value = mock_model

            embedder = SentenceTransformerEmbedder(model_name="test-model")
            result = embedder.embed_query("hello")

        assert isinstance(result, list)
        assert len(result) == 384

    def test_loads_from_local_path_if_exists(self, tmp_path):
        model_dir = tmp_path / "model"
        model_dir.mkdir()

        with patch("sentence_transformers.SentenceTransformer") as MockST:
            import numpy as np
            mock_model = MagicMock()
            mock_model.encode.return_value = np.array([[0.1] * 384])
            MockST.return_value = mock_model

            embedder = SentenceTransformerEmbedder(
                model_path=str(model_dir),
                model_name="fallback-model"
            )
            embedder.embed(["test"])

            MockST.assert_called_once_with(str(model_dir))

    def test_lazy_loads_model(self):
        embedder = SentenceTransformerEmbedder(model_name="test")
        assert embedder._model is None  # not loaded yet
