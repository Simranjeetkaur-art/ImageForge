from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text
from datetime import datetime
import redis.asyncio as aioredis
from src.infrastructure.database import get_db
from src.infrastructure.redis_client import get_redis
from src.infrastructure.model_registry import ModelRegistry
from src.schemas.common import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(db: AsyncSession = Depends(get_db)):
    components = {}

    # Database
    try:
        await db.execute(text("SELECT 1"))
        components["database"] = "ok"
    except Exception as e:
        components["database"] = f"error: {str(e)[:50]}"

    # Redis
    try:
        redis = await get_redis()
        await redis.ping()
        components["redis"] = "ok"
    except Exception as e:
        components["redis"] = f"error: {str(e)[:50]}"

    # ML Models
    registry = ModelRegistry.get_instance()
    components["models"] = "loaded" if registry.is_loaded else "not_loaded"

    status = "ok" if all(v in ("ok", "loaded") for v in components.values()) else "degraded"

    return HealthResponse(
        status=status,
        components=components,
        timestamp=datetime.utcnow(),
    )


@router.get("/ready")
async def readiness_check():
    """Kubernetes readiness probe - checks models are loaded."""
    registry = ModelRegistry.get_instance()
    if not registry.is_loaded:
        from fastapi import HTTPException
        raise HTTPException(status_code=503, detail="Models not yet loaded")
    return {"status": "ready"}
