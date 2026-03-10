"""
Token bucket rate limiter using Redis.
Limits: 60 searches/min per user, 10 uploads/min per user.
"""
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
import time
import structlog

logger = structlog.get_logger()

RATE_LIMITS = {
    "/api/v1/search": (60, 60),   # 60 requests per 60 seconds
    "/api/v1/images": (10, 60),   # 10 requests per 60 seconds
    "/api/v1/compare": (30, 60),  # 30 requests per 60 seconds
}
DEFAULT_LIMIT = (120, 60)


class RateLimiterMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, redis_url: str):
        super().__init__(app)
        self.redis_url = redis_url

    async def dispatch(self, request: Request, call_next):
        # Get client identifier
        client_ip = request.client.host if request.client else "unknown"
        api_key = request.headers.get("X-API-Key", "")
        identifier = api_key if api_key else client_ip

        # Find applicable limit
        path = request.url.path
        limit, window = DEFAULT_LIMIT
        for prefix, (lim, win) in RATE_LIMITS.items():
            if path.startswith(prefix):
                limit, window = lim, win
                break

        # Check rate limit using Redis sliding window
        try:
            from src.infrastructure.redis_client import get_redis
            redis = await get_redis()
            key = f"ratelimit:{identifier}:{path.split('/')[3] if len(path.split('/')) > 3 else 'global'}"
            now = int(time.time())
            window_start = now - window

            pipe = redis.pipeline()
            pipe.zremrangebyscore(key, 0, window_start)
            pipe.zadd(key, {str(now): now})
            pipe.zcard(key)
            pipe.expire(key, window)
            results = await pipe.execute()

            count = results[2]
            if count > limit:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": "Rate limit exceeded",
                        "detail": f"Max {limit} requests per {window}s",
                        "retry_after": window,
                    },
                    headers={"Retry-After": str(window)},
                )
        except Exception as e:
            logger.warning("Rate limiter error (allowing request)", error=str(e))

        return await call_next(request)
