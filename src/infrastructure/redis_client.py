import redis.asyncio as aioredis
from redis.asyncio import ConnectionPool
from src.config import get_settings
from typing import Optional, Any
import json

settings = get_settings()

_pool: Optional[ConnectionPool] = None


def get_redis_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool.from_url(
            settings.redis_url,
            max_connections=50,
            decode_responses=True,
        )
    return _pool


async def get_redis() -> aioredis.Redis:
    pool = get_redis_pool()
    return aioredis.Redis(connection_pool=pool)


class RedisCache:
    def __init__(self, redis: aioredis.Redis):
        self.redis = redis

    async def get(self, key: str) -> Optional[Any]:
        value = await self.redis.get(key)
        if value is None:
            return None
        try:
            return json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return value

    async def set(self, key: str, value: Any, ttl: int = 3600) -> None:
        serialized = json.dumps(value) if not isinstance(value, str) else value
        await self.redis.setex(key, ttl, serialized)

    async def delete(self, key: str) -> None:
        await self.redis.delete(key)

    async def exists(self, key: str) -> bool:
        return bool(await self.redis.exists(key))

    async def get_bytes(self, key: str) -> Optional[bytes]:
        r = aioredis.Redis(connection_pool=get_redis_pool(), decode_responses=False)
        return await r.get(key)

    async def set_bytes(self, key: str, value: bytes, ttl: int = 86400) -> None:
        r = aioredis.Redis(connection_pool=get_redis_pool(), decode_responses=False)
        await r.setex(key, ttl, value)
