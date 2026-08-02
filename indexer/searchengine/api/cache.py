"""
searchengine.api.cache
~~~~~~~~~~~~~~~~~~~~~~~
Redis-backed query result cache (synchronous).
"""
from __future__ import annotations

import hashlib
import json
import re
import redis

from searchengine.config import get_settings

_settings = get_settings()
_WHITESPACE_RE = re.compile(r"\s+")


def _make_cache_key(query: str) -> str:
    """Normalise *query* and return its SHA-256 hex digest as the cache key."""
    normalised = _WHITESPACE_RE.sub(" ", query.lower().strip())
    return "q:" + hashlib.sha256(normalised.encode()).hexdigest()


class QueryCache:
    """Thin wrapper around Redis for query result caching."""

    def __init__(self, redis_client: redis.Redis) -> None:
        self._redis = redis_client
        self._ttl = _settings.redis_query_ttl_seconds

    def get(self, query: str) -> dict | None:
        """Return cached results for *query*, or ``None`` on cache miss."""
        key = _make_cache_key(query)
        raw = self._redis.get(key)
        if raw is None:
            return None
        # Convert bytes to string if needed
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw)

    def set(self, query: str, results: dict) -> None:
        """Cache *results* for *query* with the configured TTL."""
        key = _make_cache_key(query)
        self._redis.setex(key, self._ttl, json.dumps(results))

    def invalidate(self, query: str) -> None:
        """Delete the cached entry for *query*."""
        key = _make_cache_key(query)
        self._redis.delete(key)

    def flush_all(self) -> None:
        """Clear the entire query cache.  Use after bulk re-indexing."""
        self._redis.flushdb()


def get_redis_client() -> redis.Redis:
    """Create and return a connected Redis client."""
    return redis.from_url(
        _settings.redis_url,
        encoding="utf-8",
        decode_responses=True,  # standard json works with str, not bytes
    )
