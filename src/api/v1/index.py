from fastapi import APIRouter, Depends, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import Dict

from src.infrastructure.database import get_db
from src.infrastructure.faiss_store import get_faiss_engine, FAISSSearchEngine
from src.dependencies import get_current_user
from src.workers.index_tasks import rebuild_all_indexes_task

router = APIRouter(prefix="/index", tags=["index"])


@router.post("/rebuild")
async def rebuild_index(
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    faiss: FAISSSearchEngine = Depends(get_faiss_engine),
    user=Depends(get_current_user),
):
    """Trigger async FAISS index rebuild from all DB embeddings."""
    task = rebuild_all_indexes_task.delay()
    return {
        "task_id": task.id,
        "status": "queued",
        "message": "Index rebuild started. Monitor via task ID.",
    }


@router.get("/stats")
async def index_stats(
    faiss: FAISSSearchEngine = Depends(get_faiss_engine),
):
    """Return current FAISS index statistics."""
    return {
        "indexes": faiss.get_stats(),
        "index_dir": str(faiss.index_dir),
    }
