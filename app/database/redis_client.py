"""
Redis async connection pool and client singleton.
Uses redis.asyncio with connection pooling for performance.
"""
from functools import lru_cache
from typing import Any

import redis.asyncio as aioredis

from app.config.settings import get_settings

settings = get_settings()


_pool: aioredis.ConnectionPool | None = None


def _create_pool() -> aioredis.ConnectionPool:
    kwargs: dict[str, Any] = {
        "max_connections": settings.redis_max_connections,
        "decode_responses": True,
        "socket_connect_timeout": 5,
        "socket_timeout": 5,
        "retry_on_timeout": True,
    }
    if settings.redis_ssl:
        kwargs["ssl_cert_reqs"] = "required"
    return aioredis.ConnectionPool.from_url(settings.redis_url, **kwargs)


@lru_cache(maxsize=1)
def get_redis_client() -> Any:
    """Return the singleton Redis client (cached).
    Typed as Any to silence typecheckers complaining about Awaitable unions in redis-py.
    """
    global _pool
    _pool = _create_pool()
    return aioredis.Redis(connection_pool=_pool)
