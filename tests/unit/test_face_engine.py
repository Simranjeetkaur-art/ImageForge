"""Unit tests for FaceEngine."""
import pytest
import numpy as np
from unittest.mock import MagicMock
from PIL import Image
from src.core.face_engine import FaceEngine


def make_mock_face(det_score=0.95):
    face = MagicMock()
    face.bbox = np.array([10.0, 20.0, 100.0, 120.0])
    face.embedding = np.random.randn(512).astype("float32")
    face.det_score = det_score
    face.age = 30
    face.gender = 1
    face.kps = np.zeros((5, 2))
    face.landmark_2d_106 = None
    return face


class TestFaceEngine:
    def test_detect_and_embed_no_faces(self):
        mock_app = MagicMock()
        mock_app.get.return_value = []
        engine = FaceEngine(mock_app)

        img = Image.new("RGB", (224, 224))
        results = engine.detect_and_embed(img)
        assert results == []

    def test_detect_and_embed_one_face(self):
        mock_app = MagicMock()
        mock_app.get.return_value = [make_mock_face(0.95)]
        engine = FaceEngine(mock_app)

        img = Image.new("RGB", (224, 224))
        results = engine.detect_and_embed(img)

        assert len(results) == 1
        face = results[0]
        assert face["face_index"] == 0
        assert len(face["embedding"]) == 512
        assert face["det_score"] == 0.95
        assert face["gender"] == "M"

    def test_embedding_is_normalized(self):
        mock_app = MagicMock()
        mock_app.get.return_value = [make_mock_face()]
        engine = FaceEngine(mock_app)

        img = Image.new("RGB", (224, 224))
        results = engine.detect_and_embed(img)

        emb = results[0]["embedding"]
        norm = np.linalg.norm(emb)
        assert abs(norm - 1.0) < 1e-5, f"Embedding not normalized, norm={norm}"

    def test_rgba_image_handled(self):
        mock_app = MagicMock()
        mock_app.get.return_value = []
        engine = FaceEngine(mock_app)

        img = Image.new("RGBA", (224, 224), color=(255, 128, 0, 200))
        # Should not raise
        results = engine.detect_and_embed(img)
        assert results == []
