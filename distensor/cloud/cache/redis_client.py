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
    WORKER_EVENTS = "events:worker:"
    WORKER_METRICS = "worker_metrics:"
    WORKER_HEALTH = "worker:health:"
    # Worker state (active workers stored as Redis hashes)
    WORKER = "worker:"
    WORKERS_ACTIVE = "workers:active"
    WORKERS_BY_REGION = "workers:by_region:"
    WORKERS_BY_BACKEND = "workers:by_backend:"
    WORKERS_BY_STATUS = "workers:by_status:"
    CACHE = "cache:"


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
        self._client: redis.Redis = redis.from_url(redis_url, decode_responses=decode_responses)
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
    # Worker State Operations (Active Workers in Redis)
    # =========================================================================
    #
    # This section manages active worker state for fast O(1) lookups.
    # Workers are stored as Redis hashes with index sets for filtering.
    #
    # Key structure:
    #   worker:{node_id}          - Hash with worker state
    #   workers:active            - Set of all active node_ids
    #   workers:by_region:{r}     - Set of node_ids in region r
    #   workers:by_backend:{b}    - Set of node_ids with backend b
    #   workers:by_status:{s}     - Set of node_ids with status s
    #
    # Postgres stores durable data: provider_id, capabilities, trust_score
    # Redis stores ephemeral data: endpoint, status, heartbeat timestamp

    def set_worker(
        self,
        node_id: str,
        endpoint: str,
        p2p_endpoint: str,
        status: str,
        region: str,
        compute_backend: str,
        gpu_type: str,
        gpu_memory_gb: float,
        distensor_version: str,
        protocol_version: int,
        heartbeat_ttl: int = 30,
    ) -> None:
        """Store active worker state in Redis.

        This is called by the Hub on RegisterNode. Worker metadata (provider_id,
        capabilities, trust_score) is stored in Postgres separately.

        Args:
            node_id: Unique worker identifier.
            endpoint: gRPC endpoint (host:port).
            p2p_endpoint: P2P endpoint for direct communication.
            status: Current status (idle, busy, draining).
            region: Geographic region.
            compute_backend: Backend type (cuda, mps, cpu).
            gpu_type: GPU type (A100, RTX4090, etc).
            gpu_memory_gb: GPU memory in GB.
            distensor_version: Package version.
            protocol_version: Protocol version.
            heartbeat_ttl: TTL for heartbeat key.
        """
        worker_key = f"{RedisKeyPrefix.WORKER}{node_id}"
        now = time.time()

        # Get old values for index cleanup
        old_region = self._client.hget(worker_key, "region")
        old_backend = self._client.hget(worker_key, "compute_backend")
        old_status = self._client.hget(worker_key, "status")

        # Use pipeline for atomicity
        pipe = self._client.pipeline()

        # Store worker hash
        pipe.hset(
            worker_key,
            mapping={
                "node_id": node_id,
                "endpoint": endpoint,
                "p2p_endpoint": p2p_endpoint,
                "status": status,
                "region": region,
                "compute_backend": compute_backend,
                "gpu_type": gpu_type,
                "gpu_memory_gb": str(gpu_memory_gb),
                "distensor_version": distensor_version,
                "protocol_version": str(protocol_version),
                "last_heartbeat": str(now),
                "registered_at": str(now),
            },
        )

        # Update index sets - remove from old indices if changed
        if old_region and old_region != region:
            pipe.srem(f"{RedisKeyPrefix.WORKERS_BY_REGION}{old_region}", node_id)
        if old_backend and old_backend != compute_backend:
            pipe.srem(f"{RedisKeyPrefix.WORKERS_BY_BACKEND}{old_backend}", node_id)
        if old_status and old_status != status:
            pipe.srem(f"{RedisKeyPrefix.WORKERS_BY_STATUS}{old_status}", node_id)

        # Add to index sets
        pipe.sadd(RedisKeyPrefix.WORKERS_ACTIVE, node_id)
        pipe.sadd(f"{RedisKeyPrefix.WORKERS_BY_REGION}{region}", node_id)
        pipe.sadd(f"{RedisKeyPrefix.WORKERS_BY_BACKEND}{compute_backend}", node_id)
        pipe.sadd(f"{RedisKeyPrefix.WORKERS_BY_STATUS}{status}", node_id)

        # Set heartbeat with TTL
        pipe.setex(f"{RedisKeyPrefix.HEARTBEAT}{node_id}", heartbeat_ttl, str(now))

        pipe.execute()

    def get_worker(self, node_id: str) -> dict[str, Any] | None:
        """Get active worker state from Redis.

        Args:
            node_id: Worker node ID.

        Returns:
            Worker state dict or None if not found.
        """
        worker_key = f"{RedisKeyPrefix.WORKER}{node_id}"
        data = self._client.hgetall(worker_key)

        if not data:
            return None

        # Convert numeric fields
        return {
            "node_id": data.get("node_id", node_id),
            "endpoint": data.get("endpoint", ""),
            "p2p_endpoint": data.get("p2p_endpoint", ""),
            "status": data.get("status", "unknown"),
            "region": data.get("region", "unknown"),
            "compute_backend": data.get("compute_backend", "cpu"),
            "gpu_type": data.get("gpu_type", "unknown"),
            "gpu_memory_gb": float(data.get("gpu_memory_gb", 0)),
            "distensor_version": data.get("distensor_version", ""),
            "protocol_version": int(data.get("protocol_version", 0)),
            "last_heartbeat": float(data.get("last_heartbeat", 0)),
            "registered_at": float(data.get("registered_at", 0)),
            "is_alive": self.is_alive(node_id),
        }

    def delete_worker(self, node_id: str) -> bool:
        """Remove worker from Redis.

        Args:
            node_id: Worker node ID.

        Returns:
            True if deleted, False if not found.
        """
        worker_key = f"{RedisKeyPrefix.WORKER}{node_id}"

        # Get current values for index cleanup
        data = self._client.hgetall(worker_key)
        if not data:
            return False

        region = data.get("region")
        backend = data.get("compute_backend")
        status = data.get("status")

        # Use pipeline for atomicity
        pipe = self._client.pipeline()

        # Remove from all indices
        pipe.srem(RedisKeyPrefix.WORKERS_ACTIVE, node_id)
        if region:
            pipe.srem(f"{RedisKeyPrefix.WORKERS_BY_REGION}{region}", node_id)
        if backend:
            pipe.srem(f"{RedisKeyPrefix.WORKERS_BY_BACKEND}{backend}", node_id)
        if status:
            pipe.srem(f"{RedisKeyPrefix.WORKERS_BY_STATUS}{status}", node_id)

        # Remove worker hash and heartbeat
        pipe.delete(worker_key)
        pipe.delete(f"{RedisKeyPrefix.HEARTBEAT}{node_id}")

        pipe.execute()
        return True

    def update_worker_heartbeat(self, node_id: str, heartbeat_ttl: int = 30) -> bool:
        """Update worker heartbeat timestamp.

        Fast path for heartbeats - only updates timestamp and TTL key.

        Args:
            node_id: Worker node ID.
            heartbeat_ttl: TTL for heartbeat key.

        Returns:
            True if worker exists, False otherwise.
        """
        worker_key = f"{RedisKeyPrefix.WORKER}{node_id}"

        # Check worker exists
        if not self._client.exists(worker_key):
            return False

        now = time.time()
        pipe = self._client.pipeline()
        pipe.hset(worker_key, "last_heartbeat", str(now))
        pipe.setex(f"{RedisKeyPrefix.HEARTBEAT}{node_id}", heartbeat_ttl, str(now))
        pipe.execute()
        return True

    def update_worker_status(self, node_id: str, status: str) -> bool:
        """Update worker status.

        Args:
            node_id: Worker node ID.
            status: New status (idle, busy, draining).

        Returns:
            True if updated, False if worker not found.
        """
        worker_key = f"{RedisKeyPrefix.WORKER}{node_id}"

        # Get old status for index update
        old_status = self._client.hget(worker_key, "status")
        if old_status is None:
            return False

        if old_status == status:
            return True  # No change needed

        pipe = self._client.pipeline()
        pipe.hset(worker_key, "status", status)
        pipe.srem(f"{RedisKeyPrefix.WORKERS_BY_STATUS}{old_status}", node_id)
        pipe.sadd(f"{RedisKeyPrefix.WORKERS_BY_STATUS}{status}", node_id)
        pipe.execute()
        return True

    def get_active_worker_ids(self) -> list[str]:
        """Get all active worker IDs.

        Returns:
            List of node_ids for all registered workers.
        """
        return list(self._client.smembers(RedisKeyPrefix.WORKERS_ACTIVE))

    def get_active_worker_count(self) -> int:
        """Get count of active workers.

        Returns:
            Number of active workers.
        """
        return self._client.scard(RedisKeyPrefix.WORKERS_ACTIVE)

    def get_workers_by_region(self, region: str) -> list[str]:
        """Get worker IDs in a region.

        Args:
            region: Geographic region.

        Returns:
            List of node_ids in the region.
        """
        return list(self._client.smembers(f"{RedisKeyPrefix.WORKERS_BY_REGION}{region}"))

    def get_workers_by_backend(self, backend: str) -> list[str]:
        """Get worker IDs with a compute backend.

        Args:
            backend: Compute backend (cuda, mps, cpu).

        Returns:
            List of node_ids with the backend.
        """
        return list(self._client.smembers(f"{RedisKeyPrefix.WORKERS_BY_BACKEND}{backend}"))

    def get_workers_by_status(self, status: str) -> list[str]:
        """Get worker IDs with a status.

        Args:
            status: Worker status (idle, busy, draining).

        Returns:
            List of node_ids with the status.
        """
        return list(self._client.smembers(f"{RedisKeyPrefix.WORKERS_BY_STATUS}{status}"))

    def get_available_workers(self) -> list[dict[str, Any]]:
        """Get all available (idle + alive) workers.

        Uses pipeline batching for O(N) Redis calls instead of O(N) round trips.

        Returns:
            List of worker state dicts for available workers.
        """
        # Get idle workers from status index
        idle_ids = self.get_workers_by_status("idle")
        if not idle_ids:
            return []

        # Batch check liveness with pipeline
        pipe = self._client.pipeline()
        for node_id in idle_ids:
            pipe.exists(f"{RedisKeyPrefix.HEARTBEAT}{node_id}")
        alive_results = pipe.execute()

        # Filter to alive node_ids
        alive_ids = [
            node_id for node_id, is_alive in zip(idle_ids, alive_results, strict=True) if is_alive
        ]

        if not alive_ids:
            return []

        # Batch fetch worker data with pipeline
        return self._batch_get_workers(alive_ids)

    def get_all_workers(self) -> list[dict[str, Any]]:
        """Get all active workers with their state.

        Uses pipeline batching for O(N) Redis calls instead of O(N) round trips.

        Returns:
            List of worker state dicts.
        """
        node_ids = self.get_active_worker_ids()
        if not node_ids:
            return []
        return self._batch_get_workers(node_ids)

    def _batch_get_workers(self, node_ids: list[str]) -> list[dict[str, Any]]:
        """Batch fetch worker data using pipeline.

        Args:
            node_ids: List of node IDs to fetch.

        Returns:
            List of worker state dicts.
        """
        if not node_ids:
            return []

        # Batch HGETALL with pipeline
        pipe = self._client.pipeline()
        for node_id in node_ids:
            pipe.hgetall(f"{RedisKeyPrefix.WORKER}{node_id}")

        # Batch EXISTS for liveness
        for node_id in node_ids:
            pipe.exists(f"{RedisKeyPrefix.HEARTBEAT}{node_id}")

        results = pipe.execute()
        n = len(node_ids)
        hash_results = results[:n]
        alive_results = results[n:]

        workers = []
        for node_id, data, is_alive in zip(node_ids, hash_results, alive_results, strict=True):
            if data:
                workers.append(
                    {
                        "node_id": data.get("node_id", node_id),
                        "endpoint": data.get("endpoint", ""),
                        "p2p_endpoint": data.get("p2p_endpoint", ""),
                        "status": data.get("status", "unknown"),
                        "region": data.get("region", "unknown"),
                        "compute_backend": data.get("compute_backend", "cpu"),
                        "gpu_type": data.get("gpu_type", "unknown"),
                        "gpu_memory_gb": float(data.get("gpu_memory_gb", 0)),
                        "distensor_version": data.get("distensor_version", ""),
                        "protocol_version": int(data.get("protocol_version", 0)),
                        "last_heartbeat": float(data.get("last_heartbeat", 0)),
                        "registered_at": float(data.get("registered_at", 0)),
                        "is_alive": bool(is_alive),
                    }
                )
        return workers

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

    def publish_worker_event(
        self,
        node_id: str,
        event_type: str,
        data: dict[str, Any],
    ) -> int:
        """Publish a worker-specific event for live dashboards.

        Args:
            node_id: Worker node ID.
            event_type: Event type (e.g., "metrics", "status").
            data: Event data.

        Returns:
            Number of subscribers.
        """
        channel = f"{RedisKeyPrefix.WORKER_EVENTS}{node_id}"
        event = {
            "type": event_type,
            "node_id": node_id,
            "timestamp": time.time(),
            "data": data,
        }
        return self.publish_event(channel, event)

    # =========================================================================
    # Worker Metrics Time-Series
    # =========================================================================

    def store_worker_metrics(
        self,
        node_id: str,
        gpu_utilization: float,
        memory_utilization: float,
        memory_allocated_bytes: int,
        cpu_utilization: float,
        max_points: int = 360,
        ttl: int = 3600,
    ) -> None:
        """Append a metrics snapshot to a worker's time-series list.

        Stored as a Redis list bounded to ``max_points`` entries (LTRIM).
        At a 10s heartbeat interval, 360 points = 1 hour of history.

        Args:
            node_id: Worker node ID.
            gpu_utilization: 0.0-1.0
            memory_utilization: 0.0-1.0
            memory_allocated_bytes: bytes currently allocated by the backend
            cpu_utilization: 0.0-1.0
            max_points: Maximum points retained.
            ttl: Key expiry in seconds (refreshed on every write).
        """
        key = f"{RedisKeyPrefix.WORKER_METRICS}{node_id}"
        point = {
            "timestamp": time.time(),
            "gpu_utilization": float(gpu_utilization),
            "memory_utilization": float(memory_utilization),
            "memory_allocated_bytes": int(memory_allocated_bytes),
            "cpu_utilization": float(cpu_utilization),
        }
        # transaction=True wraps the rpush+ltrim+expire in MULTI/EXEC so
        # concurrent writers from multiple hub instances cannot interleave
        # and temporarily exceed max_points.
        pipe = self._client.pipeline(transaction=True)
        pipe.rpush(key, json.dumps(point))
        pipe.ltrim(key, -max_points, -1)
        pipe.expire(key, ttl)
        pipe.execute()

    def get_worker_metrics(
        self,
        node_id: str,
        since: float | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Read stored metrics points for a worker (oldest → newest).

        Args:
            node_id: Worker node ID.
            since: If provided, return only points with ``timestamp > since``.
                Filtering happens after Redis returns the slice; for very
                large windows prefer ``limit``.
            limit: If provided, return at most this many of the *newest*
                points (uses LRANGE with a negative start index so Redis
                only ships the tail).

        Returns:
            List of point dicts. Empty list if none stored.
        """
        key = f"{RedisKeyPrefix.WORKER_METRICS}{node_id}"
        start = -int(limit) if limit and limit > 0 else 0
        raw = self._client.lrange(key, start, -1)
        points = [json.loads(r) for r in raw]
        if since is not None:
            points = [p for p in points if p.get("timestamp", 0) > since]
        return points

    def store_worker_health(
        self,
        node_id: str,
        *,
        checks: list[dict],
        captured_at: float,
        ttl: int = 3600,
    ) -> None:
        """Store the latest health snapshot for a worker.

        Last-writer-wins (single JSON blob). TTL refreshed on every write so a
        silent node expires automatically.

        Args:
            node_id: Worker node ID.
            checks: List of {"name", "ok", "detail"} dicts.
            captured_at: Unix seconds from the worker's Timestamp proto.
            ttl: Key expiry in seconds (refreshed on every write).
        """
        key = f"{RedisKeyPrefix.WORKER_HEALTH}{node_id}"
        payload = {"checks": checks, "captured_at": captured_at}
        self._client.set(key, json.dumps(payload), ex=ttl)

    def get_worker_health(self, node_id: str) -> dict | None:
        """Return the most recent health snapshot for a worker, or None.

        Args:
            node_id: Worker node ID.

        Returns:
            Dict with "checks" and "captured_at", or None if no snapshot stored.
        """
        key = f"{RedisKeyPrefix.WORKER_HEALTH}{node_id}"
        raw = self._client.get(key)
        if raw is None:
            return None
        return json.loads(raw)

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
    # Generic JSON cache (short-TTL response caching)
    # =========================================================================

    def get_cached_json(self, name: str) -> dict | None:
        """Read a cached JSON blob, or None if missing/expired."""
        raw = self._client.get(f"{RedisKeyPrefix.CACHE}{name}")
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return None

    def set_cached_json(self, name: str, value: dict, ttl: int = 60) -> None:
        """Write a JSON blob with TTL."""
        self._client.set(f"{RedisKeyPrefix.CACHE}{name}", json.dumps(value), ex=ttl)

    def invalidate_cached_json(self, name: str) -> None:
        """Delete a cached JSON blob."""
        self._client.delete(f"{RedisKeyPrefix.CACHE}{name}")

    # =========================================================================
    # Cleanup
    # =========================================================================

    def close(self) -> None:
        """Close Redis connections."""
        if self._pubsub:
            self._pubsub.close()
        self._client.close()
