"""
Test fixtures - shared across unit and integration tests.
"""
import pytest
import asyncio
import io
import numpy as np
from PIL import Image
from unittest.mock import MagicMock, patch
from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.pool import StaticPool

from src.main import app
from src.infrastructure.database import Base, get_db
from src.config import get_settings

settings = get_settings()

# Use in-memory SQLite for tests
TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"


@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session")
async def test_engine():
    engine = create_async_engine(
        TEST_DATABASE_URL,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest.fixture
async def db_session(test_engine):
    async_session = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    async with async_session() as session:
        yield session
        await session.rollback()


@pytest.fixture
def sample_image() -> Image.Image:
    """Create a simple test image."""
    img = Image.new("RGB", (224, 224), color=(128, 64, 192))
    return img


@pytest.fixture
def sample_image_bytes(sample_image) -> bytes:
    buf = io.BytesIO()
    sample_image.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def mock_registry():
    """Mock ModelRegistry with fake models."""
    registry = MagicMock()
    registry.device = "cpu"
    registry.is_loaded = True
    registry._face_app = MagicMock()
    return registry


@pytest.fixture
def mock_faiss_engine():
    """Mock FAISSSearchEngine."""
    engine = MagicMock()
    engine.search.return_value = [(1, 0.85), (2, 0.72), (3, 0.61)]
    engine.get_stats.return_value = {
        "clip": {"total_vectors": 100, "dimension": 512},
        "dinov2": {"total_vectors": 100, "dimension": 768},
    }
    return engine


@pytest.fixture
def sample_embedding_512() -> np.ndarray:
    """Random normalized 512-D embedding."""
    emb = np.random.randn(512).astype("float32")
    return emb / np.linalg.norm(emb)


@pytest.fixture
def sample_embedding_768() -> np.ndarray:
    """Random normalized 768-D embedding."""
    emb = np.random.randn(768).astype("float32")
    return emb / np.linalg.norm(emb)
