"""Small in-memory TTL cache."""

from __future__ import annotations

import time
from typing import Any


class InMemoryCache:
    """Simple TTL cache using a plain Python dict.

    Fast enough for local development.

    Why not Redis? Redis requires a running server. For a local
    learning project this in-memory version is identical in
    interface - swap it for Redis in Phase 6 with zero changes
    to the code that uses it.
    """

    def __init__(self, ttl_seconds: int = 300) -> None:
        """Create an empty cache with a default TTL."""

        self._store: dict[str, tuple[Any, float]] = {}
        self.ttl = ttl_seconds
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any | None:
        """Return a cached value if present and unexpired."""

        item = self._store.get(key)
        if item is None:
            self.misses += 1
            return None
        value, expires_at = item
        if expires_at < time.time():
            del self._store[key]
            self.misses += 1
            return None
        self.hits += 1
        return value

    def set(self, key: str, value: Any) -> None:
        """Store a value until the configured TTL expires."""

        self._store[key] = (value, time.time() + self.ttl)

    def hit_ratio(self) -> float:
        """Return cache hits divided by all cache lookups."""

        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def clear(self) -> None:
        """Remove every cache entry while leaving hit counters intact."""

        self._store.clear()
