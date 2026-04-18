"""Tests for HybridNodeRegistry.

Locks the contract that registration must be atomic enough to avoid
silent Redis/Postgres divergence: if Postgres fails, Redis is rolled
back (best-effort) and the exception propagates. See audit item #18 in
``plan/thoughts/claimed_vs_wired_audit.md``.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import redis as redis_lib
from sqlalchemy.exc import OperationalError

from distensor.cloud.registry.hybrid import HybridNodeRegistry, NodeInfo
from distensor.core.exceptions import RegistryPersistenceError


def _make_info() -> NodeInfo:
    return NodeInfo(
        node_id="test-node-1",
        endpoint="localhost:50052",
        p2p_endpoint="localhost:50053",
        status="idle",
        region="test",
        compute_backend="cpu",
        gpu_type="none",
        gpu_memory_gb=0.0,
        capabilities={},
        distensor_version="0.0.0-test",
        protocol_version=1,
    )


class TestHybridRegisterAtomicity:
    """Locks the Redis-rollback-on-Postgres-failure contract for register()."""

    def _session_factory_that_fails(self) -> MagicMock:
        """A session_factory whose commit raises OperationalError."""
        session = MagicMock()
        # Simulate "no existing worker" so we go down the insert branch.
        session.execute.return_value.scalar_one_or_none.return_value = None
        session.commit.side_effect = OperationalError("INSERT ...", {}, Exception("postgres down"))
        ctx = MagicMock()
        ctx.__enter__ = MagicMock(return_value=session)
        ctx.__exit__ = MagicMock(return_value=False)
        factory = MagicMock(return_value=ctx)
        return factory

    def test_postgres_failure_rolls_back_redis_and_raises(self) -> None:
        redis = MagicMock()
        registry = HybridNodeRegistry(
            session_factory=self._session_factory_that_fails(),
            redis=redis,
            default_provider_id="00000000-0000-0000-0000-000000000000",
        )

        with pytest.raises(RegistryPersistenceError) as excinfo:
            registry.register(node_id="test-node-1", info=_make_info())

        # Postgres failures must surface as a structured domain exception so
        # MeshService can translate to gRPC UNAVAILABLE (see GitHub #33).
        assert excinfo.value.backend == "postgres"
        assert isinstance(excinfo.value.__cause__, OperationalError)

        # Redis was written first (normal hot path).
        assert redis.set_worker.call_count == 1, (
            "register() must always attempt the Redis write before Postgres"
        )
        # Redis was rolled back after Postgres failure — no silent divergence.
        assert redis.delete_worker.called, (
            "register() must roll back the Redis write when Postgres fails"
        )
        redis.delete_worker.assert_called_with("test-node-1")

    def test_redis_failure_raises_persistence_error_without_touching_postgres(self) -> None:
        """Redis errors surface as RegistryPersistenceError(backend='redis').

        Previously the raw redis.exceptions.ConnectionError propagated out of
        register() and workers saw StatusCode.UNKNOWN instead of a structured
        UNAVAILABLE. See GitHub #33.
        """
        redis = MagicMock()
        redis.set_worker.side_effect = redis_lib.ConnectionError("redis down")

        session_factory = MagicMock()  # Postgres path must not be reached

        registry = HybridNodeRegistry(
            session_factory=session_factory,
            redis=redis,
            default_provider_id="00000000-0000-0000-0000-000000000000",
        )

        with pytest.raises(RegistryPersistenceError) as excinfo:
            registry.register(node_id="test-node-1", info=_make_info())

        assert excinfo.value.backend == "redis"
        assert isinstance(excinfo.value.__cause__, redis_lib.ConnectionError)
        # Postgres must not be touched if Redis failed — we're still at step 1.
        assert not session_factory.called, "Postgres path must not run when the Redis write raised"
        # Rollback of a never-succeeded Redis write is not attempted.
        assert not redis.delete_worker.called

    def test_successful_register_does_not_delete_redis(self) -> None:
        """The rollback path is only taken on Postgres failure."""
        redis = MagicMock()
        session = MagicMock()
        session.execute.return_value.scalar_one_or_none.return_value = None
        # commit succeeds (no side_effect)
        ctx = MagicMock()
        ctx.__enter__ = MagicMock(return_value=session)
        ctx.__exit__ = MagicMock(return_value=False)
        factory = MagicMock(return_value=ctx)

        registry = HybridNodeRegistry(
            session_factory=factory,
            redis=redis,
            default_provider_id="00000000-0000-0000-0000-000000000000",
        )
        registry.register(node_id="test-node-1", info=_make_info())

        assert redis.set_worker.call_count == 1
        assert not redis.delete_worker.called, (
            "Happy path must not touch the rollback counter-action"
        )
