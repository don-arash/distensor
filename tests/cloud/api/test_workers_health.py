"""Endpoint-level tests for ``GET /workers/{node_id}/health``.

Drives the route handler directly (same pattern as test_runs_progress.py).
Uses stub services — no real DB or Redis connection required.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import ClassVar

from absl.testing import absltest
from fastapi import HTTPException

from distensor.cloud.api.routers.workers import get_worker_health
from distensor.cloud.services.worker_registry import WorkerInfo

# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------


@dataclass
class _FakeAuth:
    """Stand-in for ``AuthResult`` — only ``.provider_id`` is read by the handler."""

    provider_id: str


def _make_worker_info(node_id: str, provider_id: str) -> WorkerInfo:
    """Construct a minimal WorkerInfo for tests."""
    return WorkerInfo(
        id="fake-id",
        node_id=node_id,
        provider_id=provider_id,
        endpoint="localhost:50060",
        p2p_endpoint="localhost:50061",
        gpu_type="unknown",
        gpu_memory_gb=0.0,
        compute_backend="cpu",
        region="unknown",
        status="idle",
        trust_score=1.0,
        distensor_version="0.0.0",
        is_alive=True,
        capabilities={},
    )


class _FakeWorkerSvc:
    """Minimal WorkerRegistryService stand-in."""

    def __init__(self, worker: WorkerInfo | None) -> None:
        self._worker = worker

    def get_worker(self, node_id: str) -> WorkerInfo | None:  # noqa: ARG002
        return self._worker


class _FakeRedis:
    """Minimal Redis stand-in that stores one health snapshot per node."""

    def __init__(self, snapshot: dict | None = None, node_id: str | None = None) -> None:
        self._snapshots: dict[str, dict] = {}
        if snapshot is not None and node_id is not None:
            self._snapshots[node_id] = snapshot

    def get_worker_health(self, node_id: str) -> dict | None:
        return self._snapshots.get(node_id)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class GetWorkerHealthTest(absltest.TestCase):
    _NODE_ID: ClassVar[str] = "node-abc"
    _PROVIDER_ID: ClassVar[str] = "provider-111"
    _OTHER_PROVIDER_ID: ClassVar[str] = "provider-999"
    _SNAPSHOT: ClassVar[dict] = {
        "checks": [{"name": "platform", "ok": True, "detail": "Darwin"}],
        "captured_at": 1700000000.0,
    }

    def test_owner_gets_health(self) -> None:
        """Provider who owns the worker GETs /workers/{id}/health → 200 with snapshot."""
        auth = _FakeAuth(provider_id=self._PROVIDER_ID)
        worker_svc = _FakeWorkerSvc(
            _make_worker_info(node_id=self._NODE_ID, provider_id=self._PROVIDER_ID)
        )
        redis = _FakeRedis(snapshot=self._SNAPSHOT, node_id=self._NODE_ID)

        result = asyncio.run(
            get_worker_health(
                node_id=self._NODE_ID,
                auth=auth,
                worker_svc=worker_svc,
                redis=redis,
            )
        )

        self.assertEqual(result.node_id, self._NODE_ID)
        self.assertAlmostEqual(result.captured_at, 1700000000.0)
        self.assertLen(result.checks, 1)
        check = result.checks[0]
        self.assertEqual(check.name, "platform")
        self.assertTrue(check.ok)
        self.assertEqual(check.detail, "Darwin")

    def test_non_owner_403(self) -> None:
        """Provider who does NOT own the worker gets 403."""
        auth = _FakeAuth(provider_id=self._OTHER_PROVIDER_ID)
        worker_svc = _FakeWorkerSvc(
            _make_worker_info(node_id=self._NODE_ID, provider_id=self._PROVIDER_ID)
        )
        redis = _FakeRedis()

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(
                get_worker_health(
                    node_id=self._NODE_ID,
                    auth=auth,
                    worker_svc=worker_svc,
                    redis=redis,
                )
            )

        self.assertEqual(ctx.exception.status_code, 403)

    def test_missing_worker_404(self) -> None:
        """Worker does not exist → 404."""
        auth = _FakeAuth(provider_id=self._PROVIDER_ID)
        worker_svc = _FakeWorkerSvc(worker=None)
        redis = _FakeRedis()

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(
                get_worker_health(
                    node_id="nonexistent-node",
                    auth=auth,
                    worker_svc=worker_svc,
                    redis=redis,
                )
            )

        self.assertEqual(ctx.exception.status_code, 404)

    def test_no_snapshot_returns_empty_checks(self) -> None:
        """Worker exists and is owned, but Redis has no snapshot → 200 with empty checks."""
        auth = _FakeAuth(provider_id=self._PROVIDER_ID)
        worker_svc = _FakeWorkerSvc(
            _make_worker_info(node_id=self._NODE_ID, provider_id=self._PROVIDER_ID)
        )
        redis = _FakeRedis()  # no snapshot seeded

        result = asyncio.run(
            get_worker_health(
                node_id=self._NODE_ID,
                auth=auth,
                worker_svc=worker_svc,
                redis=redis,
            )
        )

        self.assertEqual(result.node_id, self._NODE_ID)
        self.assertAlmostEqual(result.captured_at, 0.0)
        self.assertEmpty(result.checks)


if __name__ == "__main__":
    absltest.main()
