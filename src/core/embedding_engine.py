"""
Embedding Engine - Multi-model embedding computation.

CRITICAL: All embeddings are L2-normalized before return.
FAISS IndexFlatIP with normalized vectors = cosine similarity.
"""
import numpy as np
import torch
from typing import List
from PIL import Image
import structlog

logger = structlog.get_logger()


class EmbeddingEngine:
    """Computes image embeddings using multiple models."""

    def __init__(self, registry):
        self.registry = registry

    @property
    def batch_size(self) -> int:
        from src.config import get_settings
        return get_settings().embedding_batch_size

    @torch.no_grad()
    def embed_clip(self, images: List[Image.Image]) -> np.ndarray:
        """Returns (N, 512) float32 L2-normalized embeddings."""
        all_emb = []
        for i in range(0, len(images), self.batch_size):
            batch = images[i:i + self.batch_size]
            tensors = torch.stack([
                self.registry._clip_preprocess(img) for img in batch
            ]).to(self.registry.device)

            features = self.registry._clip_model.encode_image(tensors)
            features = features / features.norm(dim=-1, keepdim=True)
            all_emb.append(features.cpu().float().numpy())

        return np.vstack(all_emb).astype("float32")

    @torch.no_grad()
    def embed_dinov2(self, images: List[Image.Image]) -> np.ndarray:
        """Returns (N, 768) float32 L2-normalized embeddings."""
        all_emb = []
        for i in range(0, len(images), self.batch_size):
            batch = images[i:i + self.batch_size]
            tensors = torch.stack([
                self.registry._dinov2_transform(img) for img in batch
            ]).to(self.registry.device)

            features = self.registry._dinov2_model(tensors)
            # DINOv2 returns CLS token directly
            features = features / features.norm(dim=-1, keepdim=True)
            all_emb.append(features.cpu().float().numpy())

        return np.vstack(all_emb).astype("float32")

    @torch.no_grad()
    def embed_siglip2(self, images: List[Image.Image]) -> np.ndarray:
        """Returns (N, 768) float32 L2-normalized embeddings."""
        all_emb = []
        for i in range(0, len(images), self.batch_size):
            batch = images[i:i + self.batch_size]
            inputs = self.registry._siglip_processor(
                images=batch, return_tensors="pt", padding=True
            ).to(self.registry.device)

            outputs = self.registry._siglip_model.get_image_features(**inputs)
            features = outputs / outputs.norm(dim=-1, keepdim=True)
            all_emb.append(features.cpu().float().numpy())

        return np.vstack(all_emb).astype("float32")

    def embed_all(self, images: List[Image.Image]) -> dict:
        """Compute embeddings from all models. Returns dict of model_name -> ndarray."""
        return {
            "clip": self.embed_clip(images),
            "dinov2": self.embed_dinov2(images),
            "siglip2": self.embed_siglip2(images),
        }

    def embed_single(self, image: Image.Image, model: str) -> np.ndarray:
        """Compute embedding for a single image from specified model."""
        fn = {
            "clip": self.embed_clip,
            "dinov2": self.embed_dinov2,
            "siglip2": self.embed_siglip2,
        }.get(model)
        if fn is None:
            raise ValueError(f"Unknown model: {model}")
        return fn([image])[0]
