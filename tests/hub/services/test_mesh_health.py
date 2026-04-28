"""MeshService.HeartbeatNode: health snapshot persistence.

Locks the contract that a ``HeartbeatNodeRequest`` containing a ``WorkerHealth``
field causes the hub to call ``store_worker_health`` on the Redis client, and
that requests without a health field do not trigger a store.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from absl.testing import absltest

from distensor.hub.config import NodeInfo
from distensor.hub.registry.nodes import NodeRegistry
from distensor.hub.services.mesh import MeshServiceImpl
from distensor.proto import (
    HealthCheck,
    HeartbeatNodeRequest,
    Timestamp,
    VersionHeader,
    WorkerHealth,
)


def _make_registry_with_node(node_id: str) -> NodeRegistry:
    registry = NodeRegistry()
    registry.register(
        node_id,
        NodeInfo(
            node_id=node_id,
            endpoint=f"{node_id}:50052",
            p2p_endpoint=f"{node_id}:50053",
            status="idle",
            gpu_type="test",
            gpu_memory_gb=0.0,
            compute_backend="cpu",
            region="test",
        ),
    )
    return registry


class HeartbeatHealthPersistenceTest(absltest.TestCase):
    def test_heartbeat_persists_health(self) -> None:
        node_id = "worker-health-1"
        registry = _make_registry_with_node(node_id)
        redis = MagicMock()

        service = MeshServiceImpl(registry=registry, redis=redis)

        health = WorkerHealth(
            checks=[
                HealthCheck(name="gpu", ok=True, detail=""),
                HealthCheck(name="disk", ok=False, detail="low space"),
            ],
            captured_at=Timestamp(seconds=1_700_000_000, nanos=500_000_000),
        )
        request = HeartbeatNodeRequest(
            version=VersionHeader(protocol_version=0, distensor_version=""),
            node_id=node_id,
            health=health,
        )

        resp = service.HeartbeatNode(request, context=MagicMock())

        self.assertTrue(resp.success)
        redis.store_worker_health.assert_called_once_with(
            node_id=node_id,
            checks=[
                {"name": "gpu", "ok": True, "detail": ""},
                {"name": "disk", "ok": False, "detail": "low space"},
            ],
            captured_at=1_700_000_000.5,
        )

    def test_heartbeat_without_health_does_not_store(self) -> None:
        node_id = "worker-health-2"
        registry = _make_registry_with_node(node_id)
        redis = MagicMock()

        service = MeshServiceImpl(registry=registry, redis=redis)

        request = HeartbeatNodeRequest(
            version=VersionHeader(protocol_version=0, distensor_version=""),
            node_id=node_id,
        )

        resp = service.HeartbeatNode(request, context=MagicMock())

        self.assertTrue(resp.success)
        redis.store_worker_health.assert_not_called()


if __name__ == "__main__":
    absltest.main()
