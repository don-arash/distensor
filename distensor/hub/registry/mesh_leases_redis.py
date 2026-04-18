"""Redis-backed mesh allocation lease store.

Second half of audit item #20. The in-memory ``MeshLeaseStore`` loses
every lease when the hub process dies; for the cloud hub
(HybridNodeRegistry + Redis) leases need to survive hub restart so a
reaper sweep on the new hub can flip orphaned ``"busy"`` workers back
to ``"idle"`` based on expiry timestamps written by the previous hub.

**Design note — no Redis TTL.** We deliberately do *not* use Redis
key expiration. TTL would auto-drop expired lease keys, which is
convenient but loses the run/node mapping the reaper needs to flip
worker status. Instead, leases are stored as plain keys with a
``lease_expires_at`` field inside the value; the caller's
``expired()`` sweep does a pull-based scan. This matches the in-memory
semantics exactly so ``MeshServiceImpl.expire_stale_leases`` works the
same against either backend.

**Schema.**

- ``mesh-lease:{allocation_id}`` → JSON payload
  ``{"allocation_id", "run_id", "node_id", "lease_expires_at"}``
- ``mesh-lease-run:{run_id}`` → Redis SET of allocation_ids for fast
  run-level release

Writes use a pipelined MULTI/EXEC transaction so the lease value and
the run-index are updated atomically.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from distensor.hub.registry.mesh_leases import MeshLease

if TYPE_CHECKING:
    from collections.abc import Iterable

    from distensor.cloud.cache.redis_client import RedisClient


_LEASE_PREFIX = "mesh-lease:"
_RUN_INDEX_PREFIX = "mesh-lease-run:"


def _lease_key(allocation_id: str) -> str:
    return f"{_LEASE_PREFIX}{allocation_id}"


def _run_index_key(run_id: str) -> str:
    return f"{_RUN_INDEX_PREFIX}{run_id}"


def _encode(lease: MeshLease) -> str:
    return json.dumps(
        {
            "allocation_id": lease.allocation_id,
            "run_id": lease.run_id,
            "node_id": lease.node_id,
            "lease_expires_at": lease.lease_expires_at,
        }
    )


def _decode(payload: str | bytes | None) -> MeshLease | None:
    if payload is None:
        return None
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8")
    data = json.loads(payload)
    return MeshLease(
        allocation_id=data["allocation_id"],
        run_id=data["run_id"],
        node_id=data["node_id"],
        lease_expires_at=float(data["lease_expires_at"]),
    )


class RedisMeshLeaseStore:
    """Redis-backed mesh lease store (``MeshLeaseStoreProtocol``)."""

    def __init__(self, redis_client: RedisClient) -> None:
        """Initialize with an already-connected ``RedisClient``.

        Args:
            redis_client: The cloud hub's Redis wrapper. We use its
                ``.client`` property for low-level ops (SET, DEL, SADD,
                SMEMBERS, SCAN) rather than extending the wrapper with
                mesh-specific methods.
        """
        self._redis = redis_client
        self._raw = redis_client.client

    # --- write path ------------------------------------------------------
    def acquire(
        self,
        *,
        run_id: str,
        allocation_id: str,
        node_id: str,
        lease_expires_at: float,
    ) -> MeshLease:
        """Record a new lease atomically with run-index membership.

        Duplicate acquire on the same ``allocation_id`` replaces the
        prior lease (legitimate on retry); ``SET`` overwrite + ``SADD``
        being set-union makes this idempotent at the Redis level.
        """
        lease = MeshLease(
            allocation_id=allocation_id,
            run_id=run_id,
            node_id=node_id,
            lease_expires_at=lease_expires_at,
        )
        pipe = self._raw.pipeline(transaction=True)
        pipe.set(_lease_key(allocation_id), _encode(lease))
        pipe.sadd(_run_index_key(run_id), allocation_id)
        pipe.execute()
        return lease

    def release(self, allocation_id: str) -> str | None:
        """Remove a lease; return its node_id or None if not found."""
        lease = _decode(self._raw.get(_lease_key(allocation_id)))
        if lease is None:
            return None
        pipe = self._raw.pipeline(transaction=True)
        pipe.delete(_lease_key(allocation_id))
        pipe.srem(_run_index_key(lease.run_id), allocation_id)
        pipe.execute()
        return lease.node_id

    def release_run(self, run_id: str) -> list[str]:
        """Remove every lease for ``run_id``; return their node_ids."""
        members = self._raw.smembers(_run_index_key(run_id))
        if not members:
            return []
        allocation_ids = [m.decode("utf-8") if isinstance(m, bytes) else m for m in members]

        node_ids: list[str] = []
        pipe = self._raw.pipeline(transaction=True)
        for alloc_id in allocation_ids:
            lease = _decode(self._raw.get(_lease_key(alloc_id)))
            if lease is not None:
                node_ids.append(lease.node_id)
            pipe.delete(_lease_key(alloc_id))
        pipe.delete(_run_index_key(run_id))
        pipe.execute()
        return node_ids

    def remove(self, allocation_id: str) -> None:
        """Remove a lease without returning its contents. Idempotent."""
        lease = _decode(self._raw.get(_lease_key(allocation_id)))
        pipe = self._raw.pipeline(transaction=True)
        pipe.delete(_lease_key(allocation_id))
        if lease is not None:
            pipe.srem(_run_index_key(lease.run_id), allocation_id)
        pipe.execute()

    # --- read path -------------------------------------------------------
    def expired(self, now: float | None = None) -> list[MeshLease]:
        """Return leases whose ``lease_expires_at`` is in the past.

        Pure: does not mutate Redis. The caller flips worker status and
        then calls ``remove(allocation_id)`` per expired lease, matching
        the in-memory store contract.
        """
        import time as _time

        threshold = now if now is not None else _time.time()
        expired: list[MeshLease] = []
        for lease in self._iter_all():
            if lease.lease_expires_at < threshold:
                expired.append(lease)
        return expired

    def get_by_run(self, run_id: str) -> list[MeshLease]:
        """Return all active leases for ``run_id`` (may be empty)."""
        members = self._raw.smembers(_run_index_key(run_id))
        if not members:
            return []
        leases: list[MeshLease] = []
        for m in members:
            alloc_id = m.decode("utf-8") if isinstance(m, bytes) else m
            lease = _decode(self._raw.get(_lease_key(alloc_id)))
            if lease is not None:
                leases.append(lease)
        return leases

    def active_count(self) -> int:
        """Total number of active leases across all runs."""
        count = 0
        for _ in self._iter_all():
            count += 1
        return count

    def all_leases(self) -> Iterable[MeshLease]:
        """Return a snapshot of every active lease."""
        return list(self._iter_all())

    # --- private ---------------------------------------------------------
    def _iter_all(self) -> Iterable[MeshLease]:
        """Iterate every ``mesh-lease:*`` key via SCAN.

        SCAN avoids the ``KEYS *`` Redis anti-pattern (O(n) but
        incremental; safe against large keyspaces). For each key, GET +
        decode; yield decoded leases, skipping any that race-deleted
        between SCAN and GET.
        """
        for key in self._raw.scan_iter(match=f"{_LEASE_PREFIX}*"):
            key_str = key.decode("utf-8") if isinstance(key, bytes) else key
            lease = _decode(self._raw.get(key_str))
            if lease is not None:
                yield lease
