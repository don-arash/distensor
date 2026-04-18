"""MeshService.RegisterNode: registry persistence failure mapping.

Locks the contract that a ``RegistryPersistenceError`` raised by the registry
surfaces as a structured ``RegisterNodeResponse(success=False)`` with
``ERROR_CODE_UNAVAILABLE`` and the failing ``backend`` in details, instead of
letting the underlying driver exception escape as ``StatusCode.UNKNOWN``.
See GitHub issue #33.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from distensor.core.exceptions import RegistryPersistenceError
from distensor.hub.services.mesh import MeshServiceImpl
from distensor.proto import (
    ErrorCode,
    NodeRegistration,
    RegisterNodeRequest,
    VersionHeader,
)


def _make_request() -> RegisterNodeRequest:
    return RegisterNodeRequest(
        version=VersionHeader(protocol_version=0, distensor_version=""),
        node=NodeRegistration(
            node_id="worker-a",
            endpoint="worker-a:50052",
            p2p_endpoint="worker-a:50053",
            gpu_type="none",
            gpu_memory_gb=0,
            compute_backend="cpu",
            region="test",
            status="idle",
            capabilities={},
        ),
    )


class TestRegisterNodePersistenceFailure:
    def _service_with_registry_raising(self, err: RegistryPersistenceError) -> MeshServiceImpl:
        registry = MagicMock()
        registry.register.side_effect = err
        # inspect.signature() on a MagicMock picks up **kwargs — good enough
        # for the provider_id_override probe.
        return MeshServiceImpl(registry=registry)

    def test_redis_failure_returns_unavailable(self) -> None:
        err = RegistryPersistenceError("redis down", backend="redis")
        service = self._service_with_registry_raising(err)

        resp = service.RegisterNode(_make_request(), context=MagicMock())

        assert resp.success is False
        assert resp.error.code == ErrorCode.ERROR_CODE_UNAVAILABLE
        assert resp.error.details["backend"] == "redis"
        assert resp.error.details["node_id"] == "worker-a"

    def test_postgres_failure_returns_unavailable(self) -> None:
        err = RegistryPersistenceError("postgres down", backend="postgres")
        service = self._service_with_registry_raising(err)

        resp = service.RegisterNode(_make_request(), context=MagicMock())

        assert resp.success is False
        assert resp.error.code == ErrorCode.ERROR_CODE_UNAVAILABLE
        assert resp.error.details["backend"] == "postgres"
