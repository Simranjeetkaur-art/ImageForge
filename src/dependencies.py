"""
FastAPI dependency injection - provides shared resources to route handlers.
"""
from fastapi import Depends, HTTPException, Header, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.ext.asyncio import AsyncSession
from typing import Optional, Annotated
import redis.asyncio as aioredis
from jose import JWTError, jwt

from src.infrastructure.database import get_db
from src.infrastructure.redis_client import get_redis
from src.infrastructure.storage import get_storage, StorageClient
from src.infrastructure.faiss_store import get_faiss_engine, FAISSSearchEngine
from src.infrastructure.model_registry import ModelRegistry
from src.core.embedding_engine import EmbeddingEngine
from src.core.face_engine import FaceEngine
from src.core.search_engine import SearchEngine
from src.config import get_settings

settings = get_settings()
security = HTTPBearer(auto_error=False)


async def get_current_user(
    db: AsyncSession = Depends(get_db),
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
    x_api_key: Optional[str] = Header(default=None),
):
    """Authenticate via JWT Bearer token or X-API-Key header."""
    from sqlalchemy import select
    from src.models.user import User

    if credentials:
        try:
            payload = jwt.decode(
                credentials.credentials,
                settings.api_secret_key,
                algorithms=["HS256"],
            )
            user_id = payload.get("sub")
            if user_id is None:
                raise HTTPException(status_code=401, detail="Invalid token")
            result = await db.execute(select(User).where(User.id == int(user_id)))
            user = result.scalar_one_or_none()
            if user is None or not user.is_active:
                raise HTTPException(status_code=401, detail="User not found or inactive")
            return user
        except JWTError:
            pass

    if x_api_key:
        from sqlalchemy import select
        from src.models.user import User
        result = await db.execute(select(User).where(User.api_key == x_api_key))
        user = result.scalar_one_or_none()
        if user and user.is_active:
            return user

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def get_optional_user(
    db: AsyncSession = Depends(get_db),
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
    x_api_key: Optional[str] = Header(default=None),
):
    """Optional auth - returns None if not authenticated."""
    try:
        return await get_current_user(db, credentials, x_api_key)
    except HTTPException:
        return None


def get_registry() -> ModelRegistry:
    return ModelRegistry.get_instance()


def get_embedding_engine(registry: ModelRegistry = Depends(get_registry)) -> EmbeddingEngine:
    return EmbeddingEngine(registry)


def get_face_engine(registry: ModelRegistry = Depends(get_registry)) -> FaceEngine:
    return FaceEngine(registry._face_app)


def get_search_engine(
    faiss: FAISSSearchEngine = Depends(get_faiss_engine),
    embedder: EmbeddingEngine = Depends(get_embedding_engine),
    face_eng: FaceEngine = Depends(get_face_engine),
) -> SearchEngine:
    return SearchEngine(faiss, embedder, face_eng)
