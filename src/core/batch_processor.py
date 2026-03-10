"""
Batch Processor - Handles bulk image ingestion and indexing.
"""
import asyncio
from typing import List, Tuple
from PIL import Image
import numpy as np
import structlog
from src.utils.vector_utils import serialize_vector

logger = structlog.get_logger()


class BatchProcessor:
    """Processes batches of images for embedding and indexing."""

    def __init__(self, embedding_engine, face_engine, faiss_engine, db_session):
        self.embedder = embedding_engine
        self.face_eng = face_engine
        self.faiss = faiss_engine
        self.db = db_session

    def process_images_for_indexing(
        self,
        images: List[Tuple[int, Image.Image]],  # [(image_id, pil_image), ...]
    ) -> Dict:
        """
        Compute all embeddings for a batch of images.
        Returns stats dict.
        """
        image_ids = [item[0] for item in images]
        pil_images = [item[1] for item in images]

        # Compute scene embeddings
        logger.info("Computing CLIP embeddings", n=len(pil_images))
        clip_embs = self.embedder.embed_clip(pil_images)

        logger.info("Computing DINOv2 embeddings", n=len(pil_images))
        dino_embs = self.embedder.embed_dinov2(pil_images)

        logger.info("Computing SigLIP2 embeddings", n=len(pil_images))
        siglip_embs = self.embedder.embed_siglip2(pil_images)

        # Face detection per image
        logger.info("Running face detection", n=len(pil_images))
        all_face_data = []
        for img_id, img in zip(image_ids, pil_images):
            faces = self.face_eng.detect_and_embed(img)
            all_face_data.append((img_id, faces))

        return {
            "image_ids": image_ids,
            "clip_embeddings": clip_embs,
            "dinov2_embeddings": dino_embs,
            "siglip2_embeddings": siglip_embs,
            "face_data": all_face_data,
        }
