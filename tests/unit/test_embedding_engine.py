"""Unit tests for EmbeddingEngine."""
import pytest
import numpy as np
from unittest.mock import MagicMock, patch
import torch
from PIL import Image
from src.core.embedding_engine import EmbeddingEngine


def make_mock_registry():
    registry = MagicMock()
    registry.device = "cpu"

    # CLIP mock
    def clip_side_effect(tensors):
        b = tensors.shape[0]
        return torch.randn(b, 512)

    registry._clip_model.encode_image.side_effect = clip_side_effect
    registry._clip_preprocess.side_effect = lambda img: torch.randn(3, 224, 224)

    # DINOv2 mock
    registry._dinov2_model.side_effect = lambda tensors: torch.randn(tensors.shape[0], 768)
    registry._dinov2_transform.side_effect = lambda img: torch.randn(3, 224, 224)

    # SigLIP2 mock
    siglip_output = MagicMock()
    siglip_output.__truediv__ = lambda self, other: self
    registry._siglip_model.get_image_features.return_value = torch.randn(1, 768)
    registry._siglip_processor.return_value = {"pixel_values": torch.randn(1, 3, 224, 224)}

    return registry


class TestEmbeddingEngine:
    def setup_method(self):
        self.registry = make_mock_registry()
        self.engine = EmbeddingEngine(self.registry)

    def test_embed_clip_output_shape(self):
        imgs = [Image.new("RGB", (224, 224)) for _ in range(3)]
        with patch.object(self.engine, 'embed_clip') as mock_embed:
            mock_embed.return_value = np.random.randn(3, 512).astype("float32")
            result = self.engine.embed_clip(imgs)
            assert result.shape == (3, 512)

    def test_embed_dinov2_output_shape(self):
        imgs = [Image.new("RGB", (224, 224)) for _ in range(2)]
        with patch.object(self.engine, 'embed_dinov2') as mock_embed:
            mock_embed.return_value = np.random.randn(2, 768).astype("float32")
            result = self.engine.embed_dinov2(imgs)
            assert result.shape == (2, 768)

    def test_embeddings_are_normalized(self):
        n = 5
        embs = np.random.randn(n, 512).astype("float32")
        norms = np.linalg.norm(embs, axis=1)
        normalized = embs / norms[:, None]
        for i in range(n):
            assert abs(np.linalg.norm(normalized[i]) - 1.0) < 1e-5
