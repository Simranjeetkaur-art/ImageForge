"""
Face-specific Celery tasks.
"""
import io
import numpy as np
from PIL import Image
from src.workers.celery_app import celery_app
import structlog

logger = structlog.get_logger()


@celery_app.task(name="src.workers.face_tasks.reprocess_faces_task")
def reprocess_faces_task(image_id: int):
    """Re-run face detection on an already-indexed image."""
    from src.infrastructure.model_registry import ModelRegistry
    from src.infrastructure.faiss_store import get_faiss_engine
    from src.infrastructure.storage import get_storage
    from src.core.face_engine import FaceEngine
    from src.models.image import Image as ImageModel
    from src.models.face import Face
    from src.utils.vector_utils import serialize_vector
    from src.workers.embedding_tasks import _get_db_sync

    db = _get_db_sync()
    try:
        image_record = db.query(ImageModel).filter(ImageModel.id == image_id).first()
        if not image_record:
            return {"status": "error", "message": "Image not found"}

        storage = get_storage()
        img_bytes = storage.download_file(image_record.storage_path)
        pil_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        registry = ModelRegistry.get_instance()
        face_eng = FaceEngine(registry._face_app)
        faiss = get_faiss_engine()

        # Delete existing face records
        db.query(Face).filter(Face.image_id == image_id).delete()
        db.flush()

        faces = face_eng.detect_and_embed(pil_image)
        image_record.face_count = len(faces)

        for face_data in faces:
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

        db.commit()
        logger.info("Reprocessed faces", image_id=image_id, face_count=len(faces))
        return {"status": "success", "image_id": image_id, "faces_found": len(faces)}
    except Exception as e:
        db.rollback()
        logger.error("Face reprocessing failed", image_id=image_id, error=str(e))
        raise
    finally:
        db.close()
