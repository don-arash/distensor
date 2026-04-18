"""Integration test for MeshServiceImpl.expire_stale_leases.

Audit item #20. Constructs a real NodeRegistry, puts a worker in it,
marks the worker "busy" with a past-due lease in the store, then calls
expire_stale_leases and asserts the worker's registry status flipped
back to "idle" and the lease was removed. This is the invariant that
rescues workers from being orphaned "busy" forever when the allocator
never sent ReleaseAllocation.
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock

from absl.testing import absltest

from distensor.hub.config import NodeInfo
from distensor.hub.registry.mesh_leases import MeshLeaseStore
from distensor.hub.registry.mesh_leases_redis import RedisMeshLeaseStore
from distensor.hub.registry.nodes import NodeRegistry
from distensor.hub.services.mesh import MeshServiceImpl


def _make_registry_with_worker(node_id: str, status: str = "busy") -> NodeRegistry:
    registry = NodeRegistry()
    registry.register(
        node_id,
        NodeInfo(
            node_id=node_id,
            endpoint=f"{node_id}:50052",
            p2p_endpoint=f"{node_id}:50053",
            status=status,
            gpu_type="test",
            gpu_memory_gb=0.0,
            compute_backend="cpu",
            region="test",
        ),
    )
    return registry


class MeshLeaseExpiryTest(absltest.TestCase):
    def test_expire_stale_leases_flips_registry_and_removes_lease(self) -> None:
        node_id = "node-a"
        registry = _make_registry_with_worker(node_id, status="busy")
        store = MeshLeaseStore()
        store.acquire(
            run_id="run-1",
            allocation_id=f"run-1:{node_id}",
            node_id=node_id,
            lease_expires_at=time.time() - 10,  # already past-due
        )
        mesh = MeshServiceImpl(registry=registry, lease_store=store)

        expired = mesh.expire_stale_leases()

        self.assertEqual(expired, 1)
        self.assertEqual(registry.get(node_id).status, "idle")
        self.assertEqual(store.active_count(), 0)

    def test_expire_stale_leases_leaves_fresh_leases_alone(self) -> None:
        node_id = "node-b"
        registry = _make_registry_with_worker(node_id, status="busy")
        store = MeshLeaseStore()
        store.acquire(
            run_id="run-1",
            allocation_id=f"run-1:{node_id}",
            node_id=node_id,
            lease_expires_at=time.time() + 600,  # far future
        )
        mesh = MeshServiceImpl(registry=registry, lease_store=store)

        expired = mesh.expire_stale_leases()

        self.assertEqual(expired, 0)
        # Still busy, lease still held.
        self.assertEqual(registry.get(node_id).status, "busy")
        self.assertEqual(store.active_count(), 1)

    def test_expire_stale_leases_deterministic_with_explicit_now(self) -> None:
        """The ``now`` override lets tests drive expiration without sleeping."""
        node_id = "node-c"
        registry = _make_registry_with_worker(node_id, status="busy")
        store = MeshLeaseStore()
        store.acquire(
            run_id="run-1",
            allocation_id=f"run-1:{node_id}",
            node_id=node_id,
            lease_expires_at=500.0,
        )
        mesh = MeshServiceImpl(registry=registry, lease_store=store)

        # Before expiry cutoff — lease survives.
        self.assertEqual(mesh.expire_stale_leases(now=400.0), 0)
        self.assertEqual(store.active_count(), 1)

        # After expiry cutoff — lease swept.
        self.assertEqual(mesh.expire_stale_leases(now=600.0), 1)
        self.assertEqual(store.active_count(), 0)
        self.assertEqual(registry.get(node_id).status, "idle")


class MeshLeaseStoreAutoSelectionTest(absltest.TestCase):
    """Lock the constructor's lease-store auto-selection policy.

    When no explicit ``lease_store`` is passed, ``MeshServiceImpl``
    must pick Redis if a ``redis`` client is available (cloud hub
    durability) and in-memory only as a last-resort standalone
    fallback. Regression net: a well-meaning refactor that reverts
    to unconditional in-memory would break cross-restart lease
    durability silently — this test catches it.
    """

    def test_redis_client_auto_selects_redis_store(self) -> None:
        registry = _make_registry_with_worker("any", status="idle")
        fake_redis = MagicMock()
        fake_redis.client = MagicMock()  # RedisMeshLeaseStore reaches in via .client

        mesh = MeshServiceImpl(registry=registry, redis=fake_redis)

        self.assertIsInstance(mesh._lease_store, RedisMeshLeaseStore)

    def test_no_redis_falls_back_to_in_memory(self) -> None:
        registry = _make_registry_with_worker("any", status="idle")
        mesh = MeshServiceImpl(registry=registry, redis=None)
        self.assertIsInstance(mesh._lease_store, MeshLeaseStore)

    def test_explicit_lease_store_wins_over_redis(self) -> None:
        registry = _make_registry_with_worker("any", status="idle")
        fake_redis = MagicMock()
        fake_redis.client = MagicMock()
        explicit = MeshLeaseStore()

        mesh = MeshServiceImpl(registry=registry, redis=fake_redis, lease_store=explicit)

        self.assertIs(mesh._lease_store, explicit)


class MeshLeaseReaperTest(absltest.TestCase):
    """Tests for the background lease reaper on MeshServiceImpl."""

    def test_start_stop_is_idempotent_and_joinable(self) -> None:
        """Double-start is a no-op; stop cleanly joins the thread."""
        mesh = MeshServiceImpl(registry=_make_registry_with_worker("node-x"))

        mesh.start_lease_reaper(interval_seconds=0.01)
        first_thread = mesh._reaper_thread
        self.assertIsNotNone(first_thread)
        self.assertTrue(first_thread.is_alive())

        # Double-start must not replace the running thread.
        mesh.start_lease_reaper(interval_seconds=0.01)
        self.assertIs(mesh._reaper_thread, first_thread)

        mesh.stop_lease_reaper(join_timeout=2.0)
        self.assertIsNone(mesh._reaper_thread)
        self.assertFalse(first_thread.is_alive())

        # Double-stop is also a no-op.
        mesh.stop_lease_reaper()

    def test_reaper_sweeps_expired_leases_periodically(self) -> None:
        """Put an expired lease in the store, start the reaper, wait briefly,
        assert the lease was swept and the worker returned to idle."""
        node_id = "reaper-node"
        registry = _make_registry_with_worker(node_id, status="busy")
        store = MeshLeaseStore()
        store.acquire(
            run_id="run-1",
            allocation_id=f"run-1:{node_id}",
            node_id=node_id,
            lease_expires_at=time.time() - 10,  # already past-due
        )
        mesh = MeshServiceImpl(registry=registry, lease_store=store)

        try:
            # Short interval — reaper should sweep within the first tick.
            mesh.start_lease_reaper(interval_seconds=0.05)

            # Poll up to 2 s for the sweep to land. Bounded busy-wait so
            # the test doesn't hang even if the reaper never runs.
            deadline = time.time() + 2.0
            while time.time() < deadline and store.active_count() > 0:
                time.sleep(0.02)

            self.assertEqual(store.active_count(), 0, "reaper did not sweep the expired lease")
            self.assertEqual(registry.get(node_id).status, "idle")
        finally:
            mesh.stop_lease_reaper(join_timeout=2.0)

    def test_reaper_survives_transient_sweep_failure(self) -> None:
        """A raise inside expire_stale_leases must not kill the reaper.

        Uses a store whose first ``expired()`` call raises; second call
        returns empty. After start+stop the reaper thread should have
        exited cleanly without propagating the exception.
        """
        mesh = MeshServiceImpl(registry=_make_registry_with_worker("x"))

        call_count = {"n": 0}
        original_expired = mesh._lease_store.expired

        def flaky_expired(now: float | None = None):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("transient Redis blip")
            return original_expired(now=now)

        mesh._lease_store.expired = flaky_expired  # type: ignore[method-assign]

        try:
            mesh.start_lease_reaper(interval_seconds=0.02)
            # Wait for at least two sweeps (one raising, one succeeding).
            deadline = time.time() + 2.0
            while time.time() < deadline and call_count["n"] < 2:
                time.sleep(0.02)
            self.assertGreaterEqual(call_count["n"], 2, "reaper died after first exception")
        finally:
            mesh.stop_lease_reaper(join_timeout=2.0)


if __name__ == "__main__":
    absltest.main()
