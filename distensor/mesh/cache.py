"""TTL-based cache for mesh information."""

import threading
import time
from dataclasses import dataclass, field
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass
class CacheEntry(Generic[T]):
    """Cache entry with expiration time."""

    value: T
    expires_at: float


@dataclass
class TTLCache(Generic[T]):
    """Thread-safe TTL-based cache.

    Attributes:
        default_ttl: Default time-to-live in seconds
    """

    default_ttl: float = 30.0
    _entries: dict[str, CacheEntry[T]] = field(default_factory=dict, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def get(self, key: str) -> T | None:
        """Get cached value if not expired.

        Args:
            key: Cache key

        Returns:
            Cached value or None if not found/expired
        """
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if time.time() > entry.expires_at:
                del self._entries[key]
                return None
            return entry.value

    def set(self, key: str, value: T, ttl: float | None = None) -> None:
        """Store value in cache with TTL.

        Args:
            key: Cache key
            value: Value to cache
            ttl: Time-to-live in seconds (uses default if None)
        """
        expires_at = time.time() + (ttl if ttl is not None else self.default_ttl)
        with self._lock:
            self._entries[key] = CacheEntry(value=value, expires_at=expires_at)

    def invalidate(self, key: str) -> bool:
        """Remove entry from cache.

        Args:
            key: Cache key

        Returns:
            True if entry was removed, False if not found
        """
        with self._lock:
            if key in self._entries:
                del self._entries[key]
                return True
            return False

    def invalidate_all(self) -> int:
        """Remove all entries from cache.

        Returns:
            Number of entries removed
        """
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            return count

    def cleanup_expired(self) -> int:
        """Remove all expired entries.

        Returns:
            Number of entries removed
        """
        now = time.time()
        with self._lock:
            expired = [k for k, v in self._entries.items() if now > v.expires_at]
            for key in expired:
                del self._entries[key]
            return len(expired)

    def __len__(self) -> int:
        """Return number of entries (including possibly expired)."""
        with self._lock:
            return len(self._entries)


# Module-level cache instance for mesh info
_mesh_cache: TTLCache = TTLCache(default_ttl=30.0)


def get_mesh_cache() -> TTLCache:
    """Get the global mesh info cache."""
    return _mesh_cache
