"""
Seed database with test users and sample images.

Usage:
    python scripts/seed_database.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import secrets
import asyncio
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from src.config import get_settings
from src.models.user import User
from src.infrastructure.database import Base

settings = get_settings()


async def seed():
    engine = create_async_engine(settings.database_url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as session:
        # Create test admin user
        api_key = secrets.token_hex(32)
        user = User(
            email="admin@imageforge.local",
            api_key=api_key,
            rate_limit=1000,
            is_active=True,
        )
        session.add(user)
        await session.commit()
        print(f"Created admin user: admin@imageforge.local")
        print(f"API Key: {api_key}")

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(seed())
