"""In-memory lease store for ``MeshService.RequestAllocation``.

Addresses audit item #20 (same-process half). Previously the hub flipped
worker status to ``"busy"`` with no durable record of which run the
worker was busy for or when the lease expired. If a caller never sent a
``ReleaseAllocation`` and the lease's natural expiry passed, the worker
was stuck ``"busy"`` forever with no mechanism to reclaim it.

This store lives in-process and protects itself with a lock. It
supports atomic acquire / release by ``allocation_id`` (matches the
``run_id:node_id`` convention in ``MeshService``), run-level bulk
release, and an ``expired()`` sweep that returns leases whose
``lease_expires_at`` is in the past without mutating state — the
caller flips worker status to ``"idle"`` and then calls
``remove(allocation_id)`` per expired lease.

**Cross-restart durability** — the in-memory store loses every lease
when the hub process dies. For the cloud hub (HybridNodeRegistry
backed by Redis + Postgres) a Redis-backed implementation with native
TTL is the right follow-up; its interface should match this one so
``MeshService`` stays agnostic.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Iterable


@dataclass(frozen=True)
class MeshLease:
    """A single allocation lease.

    Attributes:
        allocation_id: Stable identifier, convention ``f"{run_id}:{node_id}"``.
        run_id: Run the worker is allocated to.
        node_id: Worker node identifier.
        lease_expires_at: Unix timestamp (seconds) after which this lease
            is considered stale and the worker should be returned to the
            idle pool.
    """

    allocation_id: str
    run_id: str
    node_id: str
    lease_expires_at: float


class MeshLeaseStoreProtocol(Protocol):
    """Structural interface for mesh allocation lease stores.

    Implementations may be in-memory (``MeshLeaseStore``, the default,
    suitable for standalone hubs), Redis-backed
    (``RedisMeshLeaseStore`` in ``mesh_leases_redis.py``, suitable for
    cloud hubs where leases must survive hub restart), or any other
    store that provides these operations with the same semantics.
    ``MeshServiceImpl`` accepts any implementation by structural typing
    so the service stays agnostic to the durability layer.
    """

    def acquire(
        self,
        *,
        run_id: str,
        allocation_id: str,
        node_id: str,
        lease_expires_at: float,
    ) -> MeshLease: ...

    def release(self, allocation_id: str) -> str | None: ...

    def release_run(self, run_id: str) -> list[str]: ...

    def remove(self, allocation_id: str) -> None: ...

    def expired(self, now: float | None = None) -> list[MeshLease]: ...

    def get_by_run(self, run_id: str) -> list[MeshLease]: ...

    def active_count(self) -> int: ...

    def all_leases(self) -> Iterable[MeshLease]: ...


class MeshLeaseStore:
    """Thread-safe in-memory store of active allocation leases."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # Keyed by allocation_id for O(1) release. A duplicate acquire
        # with the same id replaces the prior lease (legitimate on retry).
        self._leases: dict[str, MeshLease] = {}

    def acquire(
        self,
        *,
        run_id: str,
        allocation_id: str,
        node_id: str,
        lease_expires_at: float,
    ) -> MeshLease:
        """Record a new lease (or replace an existing lease with same id)."""
        lease = MeshLease(
            allocation_id=allocation_id,
            run_id=run_id,
            node_id=node_id,
            lease_expires_at=lease_expires_at,
        )
        with self._lock:
            self._leases[allocation_id] = lease
        return lease

    def release(self, allocation_id: str) -> str | None:
        """Remove a lease; return its node_id or None if not found."""
        with self._lock:
            lease = self._leases.pop(allocation_id, None)
        return lease.node_id if lease else None

    def release_run(self, run_id: str) -> list[str]:
        """Remove every lease for ``run_id``; return their node_ids."""
        with self._lock:
            to_release = [
                alloc_id for alloc_id, lease in self._leases.items() if lease.run_id == run_id
            ]
            released = [self._leases.pop(alloc_id).node_id for alloc_id in to_release]
        return released

    def remove(self, allocation_id: str) -> None:
        """Remove a lease without returning its contents. Idempotent."""
        with self._lock:
            self._leases.pop(allocation_id, None)

    def expired(self, now: float | None = None) -> list[MeshLease]:
        """Return leases whose ``lease_expires_at`` is in the past.

        Pure: does not mutate the store. The caller flips worker status
        and then calls ``remove(allocation_id)`` per expired lease.
        """
        threshold = now if now is not None else time.time()
        with self._lock:
            return [lease for lease in self._leases.values() if lease.lease_expires_at < threshold]

    def get_by_run(self, run_id: str) -> list[MeshLease]:
        """Return all active leases for ``run_id`` (may be empty)."""
        with self._lock:
            return [lease for lease in self._leases.values() if lease.run_id == run_id]

    def active_count(self) -> int:
        """Total number of active leases across all runs."""
        with self._lock:
            return len(self._leases)

    def all_leases(self) -> Iterable[MeshLease]:
        """Return a snapshot of every active lease."""
        with self._lock:
            return list(self._leases.values())
