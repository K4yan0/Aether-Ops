from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx
import redis

logger = logging.getLogger(__name__)


def default_redis_client(redis_url: str = "redis://localhost:6379/0") -> redis.Redis:
    """Create a Redis client with short timeouts so unavailable Redis fails fast."""
    return redis.Redis.from_url(
        redis_url,
        decode_responses=True,
        socket_connect_timeout=1.0,
        socket_timeout=1.0,
    )


def cache_get_json(client: redis.Redis | None, key: str) -> Any | None:
    """Return decoded JSON from Redis, or None on miss or Redis failure."""
    if client is None:
        return None
    try:
        raw = client.get(key)
    except redis.RedisError as exc:
        logger.warning("Redis read failed for key %s: %s", key, exc)
        return None
    if raw is None or not isinstance(raw, str | bytes):
        return None
    return json.loads(raw)


def cache_set_json(
    client: redis.Redis | None,
    key: str,
    value: Any,
    ttl_seconds: int,
) -> None:
    """Store JSON-serializable data in Redis, ignoring Redis outages."""
    if client is None:
        return
    try:
        client.setex(key, ttl_seconds, json.dumps(value))
    except redis.RedisError as exc:
        logger.warning("Redis write failed for key %s: %s", key, exc)


def get_json_with_backoff(
    client: httpx.Client,
    url: str,
    *,
    params: dict[str, str | int] | None = None,
    max_retries: int = 3,
    base_delay: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Perform HTTP GET with exponential backoff on 5xx responses and transport errors."""
    for attempt in range(max_retries + 1):
        try:
            response = client.get(url, params=params)
        except httpx.TransportError:
            if attempt >= max_retries:
                raise
            sleep_fn(base_delay * (2**attempt))
            continue

        if 500 <= response.status_code < 600 and attempt < max_retries:
            sleep_fn(base_delay * (2**attempt))
            continue

        response.raise_for_status()
        if not response.content:
            return []
        return response.json()

    raise AssertionError("Unreachable retry state")
