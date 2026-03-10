"""
Periodic cleanup tasks.
"""
from src.workers.celery_app import celery_app
import structlog

logger = structlog.get_logger()


@celery_app.task(name="src.workers.cleanup_tasks.cleanup_orphan_images")
def cleanup_orphan_images():
    """Remove images stuck in 'processing' or 'failed' state older than 24h."""
    from src.models.image import Image as ImageModel
    from src.workers.embedding_tasks import _get_db_sync
    from datetime import datetime, timedelta

    db = _get_db_sync()
    try:
        cutoff = datetime.utcnow() - timedelta(hours=24)
        orphans = db.query(ImageModel).filter(
            ImageModel.status.in_(["processing", "failed"]),
            ImageModel.created_at < cutoff,
        ).all()

        count = len(orphans)
        for img in orphans:
            img.status = "failed"  # Mark definitively failed

        db.commit()
        logger.info("Cleanup complete", orphans_marked=count)
        return {"cleaned": count}
    except Exception as e:
        db.rollback()
        logger.error("Cleanup failed", error=str(e))
        raise
    finally:
        db.close()
