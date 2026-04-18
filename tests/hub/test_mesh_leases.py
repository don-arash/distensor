"""Tests for hub MeshLeaseStore.

Audit item #20 (lease-durability half): `MeshService.RequestAllocation`
used to set worker status to ``"busy"`` with no durable record of which
run the worker was busy for or when the lease expired. If the hub
crashed after the status flip but before a checkpoint, workers were
orphaned ``"busy"`` forever. The lease store closes the same-process
part of that gap (in-memory, thread-safe). Cross-restart durability
needs a Redis-backed implementation — tracked separately.
"""

from __future__ import annotations

import time

from absl.testing import absltest

from distensor.hub.registry.mesh_leases import MeshLeaseStore


class MeshLeaseStoreTest(absltest.TestCase):
    def test_acquire_then_release_by_allocation_id(self) -> None:
        store = MeshLeaseStore()
        expires = time.time() + 60
        store.acquire(
            run_id="run-1", allocation_id="run-1:node-a", node_id="node-a", lease_expires_at=expires
        )

        node_id = store.release("run-1:node-a")
        self.assertEqual(node_id, "node-a")
        # Second release is a no-op.
        self.assertIsNone(store.release("run-1:node-a"))

    def test_release_run_returns_all_node_ids(self) -> None:
        store = MeshLeaseStore()
        expires = time.time() + 60
        store.acquire(
            run_id="run-1", allocation_id="run-1:a", node_id="a", lease_expires_at=expires
        )
        store.acquire(
            run_id="run-1", allocation_id="run-1:b", node_id="b", lease_expires_at=expires
        )
        store.acquire(
            run_id="run-2", allocation_id="run-2:c", node_id="c", lease_expires_at=expires
        )

        released = store.release_run("run-1")
        self.assertEqual(sorted(released), ["a", "b"])
        # run-2 untouched.
        self.assertEqual(store.active_count(), 1)

    def test_expired_returns_only_past_due_leases(self) -> None:
        store = MeshLeaseStore()
        now = time.time()
        store.acquire(
            run_id="run-1", allocation_id="run-1:stale", node_id="stale", lease_expires_at=now - 10
        )
        store.acquire(
            run_id="run-1", allocation_id="run-1:fresh", node_id="fresh", lease_expires_at=now + 60
        )

        expired = store.expired(now=now)
        self.assertEqual(len(expired), 1)
        self.assertEqual(expired[0].node_id, "stale")
        # Fresh lease still active after the sweep (expired() is pure).
        self.assertEqual(store.active_count(), 2)

    def test_remove_drops_lease_without_returning_anything(self) -> None:
        store = MeshLeaseStore()
        store.acquire(
            run_id="run-1", allocation_id="run-1:a", node_id="a", lease_expires_at=time.time() + 60
        )
        store.remove("run-1:a")
        self.assertEqual(store.active_count(), 0)

    def test_active_count_and_get_by_run(self) -> None:
        store = MeshLeaseStore()
        expires = time.time() + 60
        store.acquire(
            run_id="run-1", allocation_id="run-1:a", node_id="a", lease_expires_at=expires
        )
        store.acquire(
            run_id="run-1", allocation_id="run-1:b", node_id="b", lease_expires_at=expires
        )
        self.assertEqual(store.active_count(), 2)

        leases = store.get_by_run("run-1")
        self.assertEqual(sorted(lease.node_id for lease in leases), ["a", "b"])
        self.assertEqual(store.get_by_run("nonexistent"), [])

    def test_duplicate_acquire_overwrites(self) -> None:
        """Re-acquiring the same allocation_id replaces the prior lease.

        Happens legitimately on a retry: caller didn't hear back from the
        first RequestAllocation, sends the same run+node pair again. The
        store should not grow unbounded.
        """
        store = MeshLeaseStore()
        store.acquire(run_id="run-1", allocation_id="run-1:a", node_id="a", lease_expires_at=100.0)
        store.acquire(run_id="run-1", allocation_id="run-1:a", node_id="a", lease_expires_at=200.0)
        self.assertEqual(store.active_count(), 1)
        leases = store.get_by_run("run-1")
        self.assertEqual(leases[0].lease_expires_at, 200.0)


if __name__ == "__main__":
    absltest.main()
