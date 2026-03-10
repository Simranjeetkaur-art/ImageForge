"""Unit tests for SearchEngine."""
import pytest
import numpy as np
from unittest.mock import MagicMock, patch
from PIL import Image
from src.core.search_engine import SearchEngine


@pytest.fixture
def mock_search_engine():
    faiss = MagicMock()
    faiss.search.return_value = [(1, 0.85), (2, 0.72)]

    embedder = MagicMock()
    embedder.embed_clip.return_value = np.random.randn(1, 512).astype("float32")
    embedder.embed_dinov2.return_value = np.random.randn(1, 768).astype("float32")
    embedder.embed_siglip2.return_value = np.random.randn(1, 768).astype("float32")

    face_eng = MagicMock()
    face_eng.detect_and_embed.return_value = []

    return SearchEngine(faiss, embedder, face_eng)


class TestSearchEngine:
    def test_search_similar_no_face(self, mock_search_engine):
        img = Image.new("RGB", (224, 224))
        results = mock_search_engine.search_similar(img, top_k=10, threshold=0.0)
        assert isinstance(results, list)

    def test_search_face_raises_when_no_face(self, mock_search_engine):
        img = Image.new("RGB", (224, 224))
        with pytest.raises(ValueError, match="No face detected"):
            mock_search_engine.search_face(img)

    def test_search_face_with_detected_face(self, mock_search_engine):
        mock_search_engine.face_eng.detect_and_embed.return_value = [{
            "face_index": 0,
            "bbox": [10, 10, 100, 100],
            "landmarks": None,
            "embedding": np.random.randn(512).astype("float32"),
            "det_score": 0.95,
            "age": 30,
            "gender": "M",
        }]
        img = Image.new("RGB", (224, 224))
        faces, matches = mock_search_engine.search_face(img, threshold=0.0)
        assert len(faces) == 1
        assert isinstance(matches, list)

    def test_compare_images(self, mock_search_engine):
        img_a = Image.new("RGB", (224, 224), color=(255, 0, 0))
        img_b = Image.new("RGB", (224, 224), color=(0, 255, 0))

        # Set consistent return values for comparison
        mock_search_engine.embedder.embed_clip.return_value = np.array(
            [[1.0, 0.0] + [0.0]*510, [0.0, 1.0] + [0.0]*510], dtype="float32"
        )
        mock_search_engine.embedder.embed_dinov2.return_value = np.random.randn(2, 768).astype("float32")
        mock_search_engine.embedder.embed_siglip2.return_value = np.random.randn(2, 768).astype("float32")

        result = mock_search_engine.compare_images(img_a, img_b)
        assert "scores" in result
        assert "ensemble_score" in result
        assert "confidence" in result
