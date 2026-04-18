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

from absl.testing import absltest

from distensor.hub.config import NodeInfo
from distensor.hub.registry.mesh_leases import MeshLeaseStore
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


if __name__ == "__main__":
    absltest.main()
