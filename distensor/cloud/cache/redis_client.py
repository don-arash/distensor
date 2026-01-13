"""Redis client for disTensor cloud ephemeral state.

This module provides a Redis client wrapper for managing:
- Worker heartbeats (TTL-based liveness)
- Allocation lease TTLs
- API session tokens
- Rate limiting counters
- Pub/sub for real-time events
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import redis

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)


# Key prefixes for different data types
class RedisKeyPrefix:
    """Redis key prefixes for namespacing."""

    HEARTBEAT = "heartbeat:"
    LEASE = "lease:"
    TOKEN = "token:"
    RATE_LIMIT = "ratelimit:"
    SESSION = "session:"
    RUN_EVENTS = "events:run:"


@dataclass
class LeaseInfo:
    """Information about an allocation lease."""

    run_id: str
    worker_id: str
    expires_at: float
    metadata: dict[str, Any]


class RedisClient:
    """Redis client wrapper for disTensor cloud.

    Provides high-level operations for heartbeats, leases, tokens,
    rate limiting, and pub/sub messaging.
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        decode_responses: bool = True,
    ) -> None:
        """Initialize the Redis client.

        Args:
            redis_url: Redis connection URL.
            decode_responses: Whether to decode byte responses to strings.
        """
        self._url = redis_url
        self._client: redis.Redis = redis.from_url(
            redis_url, decode_responses=decode_responses
        )
        self._pubsub: redis.client.PubSub | None = None
        self._subscriptions: dict[str, list[Callable[[dict], None]]] = {}

    @property
    def client(self) -> redis.Redis:
        """Get the underlying Redis client."""
        return self._client

    def ping(self) -> bool:
        """Check if Redis is available.

        Returns:
            True if Redis responds, False otherwise.
        """
        try:
            return self._client.ping()
        except redis.RedisError:
            return False

    # =========================================================================
    # Heartbeat Operations
    # =========================================================================

    def set_heartbeat(self, node_id: str, ttl: int = 30) -> None:
        """Set or refresh a worker heartbeat.

        Args:
            node_id: Worker node ID.
            ttl: Time-to-live in seconds.
        """
        key = f"{RedisKeyPrefix.HEARTBEAT}{node_id}"
        self._client.setex(key, ttl, str(time.time()))

    def is_alive(self, node_id: str) -> bool:
        """Check if a worker is alive (has valid heartbeat).

        Args:
            node_id: Worker node ID.

        Returns:
            True if heartbeat exists, False otherwise.
        """
        key = f"{RedisKeyPrefix.HEARTBEAT}{node_id}"
        return self._client.exists(key) > 0

    def delete_heartbeat(self, node_id: str) -> bool:
        """Delete a worker heartbeat.

        Args:
            node_id: Worker node ID.

        Returns:
            True if deleted, False if not found.
        """
        key = f"{RedisKeyPrefix.HEARTBEAT}{node_id}"
        return self._client.delete(key) > 0

    def get_alive_nodes(self) -> list[str]:
        """Get all nodes with valid heartbeats.

        Returns:
            List of alive node IDs.
        """
        pattern = f"{RedisKeyPrefix.HEARTBEAT}*"
        keys = self._client.keys(pattern)
        prefix_len = len(RedisKeyPrefix.HEARTBEAT)
        return [k[prefix_len:] for k in keys]

    def get_heartbeat_ttl(self, node_id: str) -> int:
        """Get remaining TTL for a heartbeat.

        Args:
            node_id: Worker node ID.

        Returns:
            TTL in seconds, -2 if key doesn't exist, -1 if no expiry.
        """
        key = f"{RedisKeyPrefix.HEARTBEAT}{node_id}"
        return self._client.ttl(key)

    # =========================================================================
    # Lease Operations
    # =========================================================================

    def acquire_lease(
        self,
        run_id: str,
        worker_id: str,
        ttl: int = 3600,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Acquire an allocation lease for a worker.

        Uses SET NX (set if not exists) for atomic lease acquisition.

        Args:
            run_id: Run ID.
            worker_id: Worker node ID.
            ttl: Lease TTL in seconds.
            metadata: Optional lease metadata.

        Returns:
            True if lease acquired, False if already held.
        """
        key = f"{RedisKeyPrefix.LEASE}{run_id}:{worker_id}"
        value = json.dumps(
            {
                "run_id": run_id,
                "worker_id": worker_id,
                "acquired_at": time.time(),
                "metadata": metadata or {},
            }
        )

        # SET NX with expiry for atomic acquisition
        acquired = self._client.set(key, value, nx=True, ex=ttl)
        return acquired is not None

    def extend_lease(self, run_id: str, worker_id: str, ttl: int = 3600) -> bool:
        """Extend an existing lease.

        Args:
            run_id: Run ID.
            worker_id: Worker node ID.
            ttl: New TTL in seconds.

        Returns:
            True if extended, False if lease doesn't exist.
        """
        key = f"{RedisKeyPrefix.LEASE}{run_id}:{worker_id}"
        if not self._client.exists(key):
            return False
        return self._client.expire(key, ttl)

    def release_lease(self, run_id: str, worker_id: str) -> bool:
        """Release an allocation lease.

        Args:
            run_id: Run ID.
            worker_id: Worker node ID.

        Returns:
            True if released, False if not found.
        """
        key = f"{RedisKeyPrefix.LEASE}{run_id}:{worker_id}"
        return self._client.delete(key) > 0

    def get_lease(self, run_id: str, worker_id: str) -> LeaseInfo | None:
        """Get lease information.

        Args:
            run_id: Run ID.
            worker_id: Worker node ID.

        Returns:
            LeaseInfo or None if not found.
        """
        key = f"{RedisKeyPrefix.LEASE}{run_id}:{worker_id}"
        value = self._client.get(key)
        if not value:
            return None

        data = json.loads(value)
        ttl = self._client.ttl(key)
        expires_at = time.time() + ttl if ttl > 0 else 0

        return LeaseInfo(
            run_id=data["run_id"],
            worker_id=data["worker_id"],
            expires_at=expires_at,
            metadata=data.get("metadata", {}),
        )

    def get_run_leases(self, run_id: str) -> list[LeaseInfo]:
        """Get all leases for a run.

        Args:
            run_id: Run ID.

        Returns:
            List of LeaseInfo for the run.
        """
        pattern = f"{RedisKeyPrefix.LEASE}{run_id}:*"
        keys = self._client.keys(pattern)

        leases = []
        for key in keys:
            value = self._client.get(key)
            if value:
                data = json.loads(value)
                ttl = self._client.ttl(key)
                expires_at = time.time() + ttl if ttl > 0 else 0
                leases.append(
                    LeaseInfo(
                        run_id=data["run_id"],
                        worker_id=data["worker_id"],
                        expires_at=expires_at,
                        metadata=data.get("metadata", {}),
                    )
                )

        return leases

    # =========================================================================
    # Token Operations
    # =========================================================================

    def store_token(
        self,
        token_id: str,
        token_data: dict[str, Any],
        ttl: int = 3600,
    ) -> None:
        """Store a session or run token.

        Args:
            token_id: Token identifier.
            token_data: Token data to store.
            ttl: Time-to-live in seconds.
        """
        key = f"{RedisKeyPrefix.TOKEN}{token_id}"
        self._client.setex(key, ttl, json.dumps(token_data))

    def get_token(self, token_id: str) -> dict[str, Any] | None:
        """Get token data.

        Args:
            token_id: Token identifier.

        Returns:
            Token data or None if not found/expired.
        """
        key = f"{RedisKeyPrefix.TOKEN}{token_id}"
        value = self._client.get(key)
        if not value:
            return None
        return json.loads(value)

    def revoke_token(self, token_id: str) -> bool:
        """Revoke a token.

        Args:
            token_id: Token identifier.

        Returns:
            True if revoked, False if not found.
        """
        key = f"{RedisKeyPrefix.TOKEN}{token_id}"
        return self._client.delete(key) > 0

    def refresh_token(self, token_id: str, ttl: int = 3600) -> bool:
        """Refresh token expiry.

        Args:
            token_id: Token identifier.
            ttl: New TTL in seconds.

        Returns:
            True if refreshed, False if not found.
        """
        key = f"{RedisKeyPrefix.TOKEN}{token_id}"
        if not self._client.exists(key):
            return False
        return self._client.expire(key, ttl)

    # =========================================================================
    # Rate Limiting
    # =========================================================================

    def check_rate_limit(
        self,
        key: str,
        limit: int,
        window_seconds: int = 60,
    ) -> tuple[bool, int]:
        """Check and increment rate limit counter.

        Uses sliding window rate limiting.

        Args:
            key: Rate limit key (e.g., "api:user:123").
            limit: Maximum requests allowed in window.
            window_seconds: Window size in seconds.

        Returns:
            Tuple of (allowed: bool, remaining: int).
        """
        full_key = f"{RedisKeyPrefix.RATE_LIMIT}{key}"
        now = time.time()

        # Use a pipeline for atomicity
        pipe = self._client.pipeline()

        # Remove old entries outside the window
        pipe.zremrangebyscore(full_key, 0, now - window_seconds)

        # Count current entries
        pipe.zcard(full_key)

        # Add current request
        pipe.zadd(full_key, {str(now): now})

        # Set expiry
        pipe.expire(full_key, window_seconds)

        results = pipe.execute()
        current_count = results[1]

        allowed = current_count < limit
        remaining = max(0, limit - current_count - 1) if allowed else 0

        return allowed, remaining

    def get_rate_limit_remaining(self, key: str, limit: int) -> int:
        """Get remaining rate limit quota.

        Args:
            key: Rate limit key.
            limit: Maximum requests allowed.

        Returns:
            Remaining requests.
        """
        full_key = f"{RedisKeyPrefix.RATE_LIMIT}{key}"
        count = self._client.zcard(full_key)
        return max(0, limit - count)

    # =========================================================================
    # Pub/Sub Operations
    # =========================================================================

    def publish_event(self, channel: str, event: dict[str, Any]) -> int:
        """Publish an event to a channel.

        Args:
            channel: Channel name.
            event: Event data.

        Returns:
            Number of subscribers that received the message.
        """
        return self._client.publish(channel, json.dumps(event))

    def publish_run_event(
        self,
        run_id: str,
        event_type: str,
        data: dict[str, Any],
    ) -> int:
        """Publish a run-specific event.

        Args:
            run_id: Run ID.
            event_type: Event type (e.g., "progress", "status_change").
            data: Event data.

        Returns:
            Number of subscribers.
        """
        channel = f"{RedisKeyPrefix.RUN_EVENTS}{run_id}"
        event = {
            "type": event_type,
            "run_id": run_id,
            "timestamp": time.time(),
            "data": data,
        }
        return self.publish_event(channel, event)

    def subscribe(
        self,
        channel: str,
        callback: Callable[[dict], None],
    ) -> None:
        """Subscribe to a channel.

        Args:
            channel: Channel name or pattern.
            callback: Callback function for messages.
        """
        if self._pubsub is None:
            self._pubsub = self._client.pubsub()

        if channel not in self._subscriptions:
            self._subscriptions[channel] = []
            self._pubsub.subscribe(**{channel: self._handle_message})

        self._subscriptions[channel].append(callback)

    def subscribe_to_run(
        self,
        run_id: str,
        callback: Callable[[dict], None],
    ) -> None:
        """Subscribe to run events.

        Args:
            run_id: Run ID.
            callback: Callback for run events.
        """
        channel = f"{RedisKeyPrefix.RUN_EVENTS}{run_id}"
        self.subscribe(channel, callback)

    def unsubscribe(self, channel: str) -> None:
        """Unsubscribe from a channel.

        Args:
            channel: Channel name.
        """
        if self._pubsub and channel in self._subscriptions:
            self._pubsub.unsubscribe(channel)
            del self._subscriptions[channel]

    def _handle_message(self, message: dict) -> None:
        """Handle incoming pub/sub message.

        Args:
            message: Redis message dict.
        """
        if message["type"] != "message":
            return

        channel = message["channel"]
        if isinstance(channel, bytes):
            channel = channel.decode()

        data = message["data"]
        if isinstance(data, bytes):
            data = data.decode()

        try:
            event = json.loads(data)
        except json.JSONDecodeError:
            logger.warning(f"Failed to decode message on {channel}: {data}")
            return

        callbacks = self._subscriptions.get(channel, [])
        for callback in callbacks:
            try:
                callback(event)
            except Exception as e:
                logger.error(f"Callback error on {channel}: {e}")

    def listen(self, timeout: float | None = None) -> None:
        """Listen for pub/sub messages (blocking).

        Args:
            timeout: Timeout in seconds (None for indefinite).
        """
        if self._pubsub is None:
            return

        if timeout:
            self._pubsub.get_message(timeout=timeout)
        else:
            for message in self._pubsub.listen():
                self._handle_message(message)

    # =========================================================================
    # Session Management
    # =========================================================================

    def create_session(
        self,
        session_id: str,
        user_id: str,
        scopes: list[str],
        ttl: int = 86400,
    ) -> None:
        """Create a user session.

        Args:
            session_id: Session identifier.
            user_id: User ID.
            scopes: Permission scopes.
            ttl: Session TTL in seconds.
        """
        key = f"{RedisKeyPrefix.SESSION}{session_id}"
        data = {
            "user_id": user_id,
            "scopes": scopes,
            "created_at": time.time(),
        }
        self._client.setex(key, ttl, json.dumps(data))

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Get session data.

        Args:
            session_id: Session identifier.

        Returns:
            Session data or None.
        """
        key = f"{RedisKeyPrefix.SESSION}{session_id}"
        value = self._client.get(key)
        if not value:
            return None
        return json.loads(value)

    def invalidate_session(self, session_id: str) -> bool:
        """Invalidate a session.

        Args:
            session_id: Session identifier.

        Returns:
            True if invalidated.
        """
        key = f"{RedisKeyPrefix.SESSION}{session_id}"
        return self._client.delete(key) > 0

    # =========================================================================
    # Cleanup
    # =========================================================================

    def close(self) -> None:
        """Close Redis connections."""
        if self._pubsub:
            self._pubsub.close()
        self._client.close()
