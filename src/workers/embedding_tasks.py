"""
Embedding computation tasks - GPU-bound, runs in Celery workers.
"""
import asyncio
import io
import numpy as np
from typing import List
from PIL import Image
from celery import shared_task
import structlog

from src.workers.celery_app import celery_app
from src.utils.vector_utils import serialize_vector

logger = structlog.get_logger()


def _get_db_sync():
    """Get a synchronous database session for Celery tasks."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from src.config import get_settings

    settings = get_settings()
    # Use sync URL for Celery
    sync_url = settings.database_url.replace("postgresql+asyncpg://", "postgresql+psycopg2://")
    engine = create_engine(sync_url, pool_pre_ping=True)
    Session = sessionmaker(bind=engine)
    return Session()


@celery_app.task(
    name="src.workers.embedding_tasks.process_image_task",
    bind=True,
    max_retries=3,
    default_retry_delay=60,
)
def process_image_task(self, image_id: int):
    """
    Full pipeline for a single image:
    1. Download from storage
    2. Compute CLIP, DINOv2, SigLIP2 embeddings
    3. Run face detection + ArcFace embedding
    4. Store all embeddings in PostgreSQL
    5. Add to FAISS indexes
    6. Update image status to 'indexed'
    """
    from src.infrastructure.model_registry import ModelRegistry
    from src.infrastructure.faiss_store import get_faiss_engine
    from src.infrastructure.storage import get_storage
    from src.core.embedding_engine import EmbeddingEngine
    from src.core.face_engine import FaceEngine
    from src.models.image import Image as ImageModel
    from src.models.embedding import Embedding
    from src.models.face import Face
    from datetime import datetime

    logger.info("Processing image", image_id=image_id)

    db = _get_db_sync()
    try:
        image_record = db.query(ImageModel).filter(ImageModel.id == image_id).first()
        if image_record is None:
            logger.error("Image not found", image_id=image_id)
            return {"status": "error", "message": "Image not found"}

        # Update status
        image_record.status = "processing"
        db.commit()

        # Download from storage
        storage = get_storage()
        img_bytes = storage.download_file(image_record.storage_path)
        pil_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        # Get ML models
        registry = ModelRegistry.get_instance()
        embedder = EmbeddingEngine(registry)
        face_eng = FaceEngine(registry._face_app)
        faiss = get_faiss_engine()

        # Compute scene embeddings
        clip_emb = embedder.embed_clip([pil_image])[0]
        dino_emb = embedder.embed_dinov2([pil_image])[0]
        siglip_emb = embedder.embed_siglip2([pil_image])[0]

        # Store embeddings
        for model_name, emb in [("clip", clip_emb), ("dinov2", dino_emb), ("siglip2", siglip_emb)]:
            existing = db.query(Embedding).filter(
                Embedding.image_id == image_id,
                Embedding.model_type == model_name,
            ).first()

            if existing:
                existing.vector = serialize_vector(emb)
                existing.dimension = len(emb)
            else:
                embedding_record = Embedding(
                    image_id=image_id,
                    model_type=model_name,
                    vector=serialize_vector(emb),
                    dimension=len(emb),
                )
                db.add(embedding_record)

        db.flush()

        # Add to FAISS indexes (incremental)
        faiss.add_vectors("clip", clip_emb.reshape(1, -1), [image_id])
        faiss.add_vectors("dinov2", dino_emb.reshape(1, -1), [image_id])
        faiss.add_vectors("siglip2", siglip_emb.reshape(1, -1), [image_id])

        # Face detection
        detected_faces = face_eng.detect_and_embed(pil_image)
        image_record.face_count = len(detected_faces)

        for face_data in detected_faces:
            face_record = Face(
                image_id=image_id,
                face_index=face_data["face_index"],
                bbox=face_data["bbox"],
                landmarks=face_data["landmarks"],
                embedding=serialize_vector(face_data["embedding"]),
                det_score=face_data["det_score"],
                age=face_data.get("age"),
                gender=face_data.get("gender"),
            )
            db.add(face_record)

        db.flush()

        # Add face embeddings to FAISS
        for face_data in detected_faces:
            faiss.add_vectors(
                "face",
                face_data["embedding"].reshape(1, -1),
                [image_id],
            )

        # Mark as indexed
        image_record.status = "indexed"
        image_record.indexed_at = datetime.utcnow()
        db.commit()

        logger.info(
            "Image indexed",
            image_id=image_id,
            faces_found=len(detected_faces),
        )
        return {
            "status": "success",
            "image_id": image_id,
            "faces_found": len(detected_faces),
        }

    except Exception as exc:
        db.rollback()
        logger.error("Failed to process image", image_id=image_id, error=str(exc))
        # Update status to failed
        try:
            image_record = db.query(ImageModel).filter(ImageModel.id == image_id).first()
            if image_record:
                image_record.status = "failed"
                db.commit()
        except Exception:
            pass
        raise self.retry(exc=exc)
    finally:
        db.close()
