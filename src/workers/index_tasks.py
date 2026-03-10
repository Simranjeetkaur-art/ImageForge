"""
FAISS index management tasks.
"""
import numpy as np
from src.workers.celery_app import celery_app
import structlog

logger = structlog.get_logger()


@celery_app.task(name="src.workers.index_tasks.rebuild_all_indexes_task")
def rebuild_all_indexes_task():
    """
    Full FAISS index rebuild from PostgreSQL embeddings.
    Use after bulk imports or model changes.
    """
    from src.infrastructure.model_registry import ModelRegistry
    from src.infrastructure.faiss_store import get_faiss_engine
    from src.models.embedding import Embedding
    from src.models.face import Face
    from src.utils.vector_utils import deserialize_vector
    from src.workers.embedding_tasks import _get_db_sync

    logger.info("Starting full index rebuild")
    db = _get_db_sync()

    try:
        faiss = get_faiss_engine()

        # Rebuild scene embeddings per model
        for model_name in ["clip", "dinov2", "siglip2"]:
            records = db.query(Embedding).filter(
                Embedding.model_type == model_name
            ).all()

            if not records:
                logger.warning("No embeddings found for model", model=model_name)
                continue

            embeddings = np.vstack([
                deserialize_vector(r.vector, r.dimension)
                for r in records
            ])
            image_ids = [r.image_id for r in records]

            faiss.build_index(model_name, embeddings, image_ids)
            logger.info("Rebuilt index", model=model_name, n=len(records))

        # Rebuild face index
        face_records = db.query(Face).all()
        if face_records:
            face_embs = np.vstack([
                deserialize_vector(f.embedding, 512) for f in face_records
            ])
            face_image_ids = [f.image_id for f in face_records]
            faiss.build_index("face", face_embs, face_image_ids)
            logger.info("Rebuilt face index", n=len(face_records))

        logger.info("Full index rebuild complete")
        return {"status": "success", "message": "All indexes rebuilt"}

    except Exception as e:
        logger.error("Index rebuild failed", error=str(e))
        raise
    finally:
        db.close()
