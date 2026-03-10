"""
Celery application configuration.
"""
from celery import Celery
from celery.signals import worker_process_init
from src.config import get_settings

settings = get_settings()

celery_app = Celery(
    "imageforge",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=[
        "src.workers.embedding_tasks",
        "src.workers.face_tasks",
        "src.workers.index_tasks",
        "src.workers.cleanup_tasks",
    ],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_soft_time_limit=settings.celery_task_timeout,
    task_time_limit=settings.celery_task_timeout + 30,
    worker_prefetch_multiplier=1,  # Don't prefetch - GPU tasks are heavy
    task_acks_late=True,  # Ack after task completes (safer for GPU tasks)
    task_reject_on_worker_lost=True,
    result_expires=3600,
    broker_connection_retry_on_startup=True,
    # Beat schedule for periodic tasks
    beat_schedule={
        "cleanup-orphan-files": {
            "task": "src.workers.cleanup_tasks.cleanup_orphan_images",
            "schedule": 3600.0,  # Every hour
        },
    },
)


@worker_process_init.connect
def init_worker_models(**kwargs):
    """
    Load ML models when each Celery worker process starts.
    CRITICAL: This runs in each worker process, not the main process.
    Models must be loaded here, not at module import time.
    """
    from src.infrastructure.model_registry import ModelRegistry
    from src.infrastructure.faiss_store import get_faiss_engine
    import structlog
    logger = structlog.get_logger()

    logger.info("Celery worker process initializing ML models...")
    registry = ModelRegistry.get_instance()
    registry.load_all()

    faiss = get_faiss_engine()
    faiss.load_all()
    logger.info("Celery worker models ready")
