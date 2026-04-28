"""Endpoint-level tests for admin worker health endpoint and health_summary on list.

Drives route handlers directly (same pattern as test_workers_health.py and
test_runs_progress.py).  Uses stub Redis — no real Redis connection required.
Test 2 seeds a real in-memory SQLite DB to exercise the list path.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import uuid
from typing import TYPE_CHECKING, ClassVar

from absl.testing import absltest
from fastapi import HTTPException

from distensor.cloud.api.deps import AuthResult, require_admin
from distensor.cloud.api.routers.admin import admin_get_worker_health, list_all_workers
from distensor.cloud.api.schemas import AdminWorkerResponse
from distensor.cloud.db.models import Provider, Worker

# AdminWorkerResponse.created_at uses ``datetime`` under TYPE_CHECKING; supply
# the namespace so Pydantic can resolve the forward reference at test time.
AdminWorkerResponse.model_rebuild(_types_namespace={"datetime": _dt.datetime})

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------


class _FakeAdminAuth:
    """Stand-in for AuthResult with admin scope."""

    scopes: ClassVar[list[str]] = ["admin"]


class _FakeProviderAuth:
    """Stand-in for AuthResult with provider scope (no admin)."""

    scopes: ClassVar[list[str]] = ["workers:read"]
    provider_id: ClassVar[str] = "provider-abc"


class _FakeRedis:
    """Minimal Redis stand-in that stores one health snapshot per node."""

    def __init__(self, snapshots: dict[str, dict] | None = None) -> None:
        self._snapshots: dict[str, dict] = snapshots or {}

    def get_worker_health(self, node_id: str) -> dict | None:
        return self._snapshots.get(node_id)


# ---------------------------------------------------------------------------
# Test 1: admin GETs /admin/workers/{id}/health — absltest style
# ---------------------------------------------------------------------------


class AdminGetWorkerHealthTest(absltest.TestCase):
    _NODE_ID: ClassVar[str] = "node-xyz"
    _SNAPSHOT: ClassVar[dict] = {
        "checks": [
            {"name": "hub_reachable", "ok": True, "detail": "ok"},
            {"name": "platform", "ok": True, "detail": "Linux"},
        ],
        "captured_at": 1700000001.0,
    }

    def test_admin_gets_any_worker_health(self) -> None:
        """Admin GETs /admin/workers/{id}/health → 200 with node_id and non-empty checks."""
        auth = _FakeAdminAuth()
        redis = _FakeRedis(snapshots={self._NODE_ID: self._SNAPSHOT})

        result = asyncio.run(
            admin_get_worker_health(
                node_id=self._NODE_ID,
                auth=auth,
                redis=redis,
            )
        )

        self.assertEqual(result.node_id, self._NODE_ID)
        self.assertAlmostEqual(result.captured_at, 1700000001.0)
        self.assertLen(result.checks, 2)
        self.assertEqual(result.checks[0].name, "hub_reachable")
        self.assertTrue(result.checks[0].ok)

    def test_admin_health_no_snapshot_returns_empty_checks(self) -> None:
        """Worker exists but Redis has no snapshot → 200 with empty checks list."""
        auth = _FakeAdminAuth()
        redis = _FakeRedis()

        result = asyncio.run(
            admin_get_worker_health(
                node_id=self._NODE_ID,
                auth=auth,
                redis=redis,
            )
        )

        self.assertEqual(result.node_id, self._NODE_ID)
        self.assertAlmostEqual(result.captured_at, 0.0)
        self.assertEmpty(result.checks)

    def test_admin_health_redis_unavailable_503(self) -> None:
        """Redis is None → 503 SERVICE_UNAVAILABLE."""
        auth = _FakeAdminAuth()

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(
                admin_get_worker_health(
                    node_id=self._NODE_ID,
                    auth=auth,
                    redis=None,
                )
            )

        self.assertEqual(ctx.exception.status_code, 503)


# ---------------------------------------------------------------------------
# Test 2: list /admin/workers has health_summary — pytest style with db_session
# ---------------------------------------------------------------------------

_VALID_SUMMARIES = {"ok", "degraded", "unhealthy", "unknown"}


def test_admin_workers_list_has_health_summary(db_session: Session) -> None:
    """Admin GET /admin/workers → each item has health_summary from the valid set."""
    provider = Provider(
        email=f"p-{uuid.uuid4().hex[:8]}@example.com",
        name="Test Provider",
    )
    db_session.add(provider)
    db_session.flush()

    # Worker with a healthy snapshot
    node_id_ok = f"node-{uuid.uuid4().hex[:8]}"
    worker_ok = Worker(
        node_id=node_id_ok,
        provider_id=provider.id,
        endpoint="localhost:50060",
    )
    # Worker without a snapshot
    node_id_unknown = f"node-{uuid.uuid4().hex[:8]}"
    worker_unknown = Worker(
        node_id=node_id_unknown,
        provider_id=provider.id,
        endpoint="localhost:50061",
    )
    db_session.add(worker_ok)
    db_session.add(worker_unknown)
    db_session.flush()

    redis = _FakeRedis(
        snapshots={
            node_id_ok: {
                "checks": [{"name": "platform", "ok": True, "detail": "Linux"}],
                "captured_at": 1700000000.0,
            }
        }
    )

    auth = _FakeAdminAuth()
    result = asyncio.run(
        list_all_workers(
            _auth=auth,
            db=db_session,
            redis=redis,
            active_only=False,
            compute_backend=None,
            region=None,
            limit=100,
            offset=0,
        )
    )

    assert result.total >= 2
    summaries = {item.node_id: item.health_summary for item in result.items}
    assert summaries[node_id_ok] in _VALID_SUMMARIES
    assert summaries[node_id_unknown] in _VALID_SUMMARIES
    # Worker with a healthy snapshot should not be "unknown"
    assert summaries[node_id_ok] == "ok"
    # Worker without any snapshot should be "unknown"
    assert summaries[node_id_unknown] == "unknown"


# ---------------------------------------------------------------------------
# Test 3: non-admin cannot call admin health endpoint
# ---------------------------------------------------------------------------


class NonAdminCannotCallAdminHealthTest(absltest.TestCase):
    def test_non_admin_cannot_call_admin_health(self) -> None:
        """Provider auth (no admin scope) hitting require_admin raises 403."""
        auth = AuthResult(success=True, provider_id="provider-abc", scopes=["workers:read"])

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(require_admin(auth))

        self.assertIn(ctx.exception.status_code, (401, 403))


if __name__ == "__main__":
    absltest.main()
