# Worker Health in Web Console Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Surface per-node environment health (the same checks the TUI exposes at `/health`) in the web console for both providers and admins, so operators can diagnose unhealthy workers without SSH (resolves issue #59).

**Architecture:** The worker process (`distensor.node.server`) snapshots its own environment health on each heartbeat and ships it to the hub in a new `WorkerHealth` proto field on `HeartbeatNodeRequest`. The hub stores the latest snapshot in Redis under `worker:health:{node_id}`. The Cloud API exposes `GET /workers/{nodeId}/health` (provider, ownership-checked) and `GET /admin/workers/{nodeId}/health` (admin). The console renders a Health panel on the worker detail page and a green/yellow/red badge on the admin workers list.

**Tech Stack:** Protobuf/gRPC, Redis (existing client wrapper), FastAPI + Pydantic, React + TypeScript + TanStack Query, recharts (already vendored, not used here), absltest.

---

## File Structure

**Proto:**
- Modify `distensor/proto/worker.proto` — add `WorkerHealth` and `HealthCheck` messages.
- Modify `distensor/proto/mesh.proto` — add `WorkerHealth health = 5;` to `HeartbeatNodeRequest`.
- Regenerate via `make proto` (generated `*_pb2*.py` are gitignored).

**Worker (agent side):**
- Modify `distensor/node/server.py` — new `_collect_worker_health()` returning `WorkerHealth`; attach to `HeartbeatNodeRequest` in `_heartbeat_loop`.
- Create `distensor/node/health.py` — pure-function checks (platform, python, distensor, torch_mps, mlx, hub_reachable, keychain). Adapted from `distributions/server/distensor_server/status_server.py:238-313` but parameterized so it can be called without supervisor state.

**Hub:**
- Modify `distensor/hub/services/mesh.py` — in `HeartbeatNode`, persist `request.health` to Redis when present.
- Modify `distensor/cloud/cache/redis_client.py` — add `RedisKeyPrefix.WORKER_HEALTH = "worker:health:"`, plus `store_worker_health()` / `get_worker_health()`.

**Cloud API:**
- Modify `distensor/cloud/api/schemas.py` — add `WorkerHealthCheck`, `WorkerHealthResponse`.
- Modify `distensor/cloud/api/routers/workers.py` — add `GET /{node_id}/health`.
- Modify `distensor/cloud/api/routers/admin.py` — add `GET /workers/{node_id}/health`.
- Modify `distensor/cloud/api/routers/admin.py` — extend `AdminWorkerResponse` (or list endpoint) to include a coarse `health_summary: "ok" | "degraded" | "unhealthy" | "unknown"` field (no full check list — keeps list payload small).
- Modify `distensor/cloud/api/schemas.py` — add `health_summary` to `AdminWorkerResponse`.

**API Client (TS):**
- Modify `ui/packages/api-client/src/types.ts` — `WorkerHealthCheck`, `WorkerHealthResponse`, `WorkerHealthSummary` union.
- Modify `ui/packages/api-client/src/endpoints/workers.ts` — `health(nodeId)`.
- Modify `ui/packages/api-client/src/endpoints/admin.ts` — `workerHealth(nodeId)` if admin endpoint exists there (else add).

**Console:**
- Create `ui/apps/console/src/components/HealthPanel.tsx` — renders list of checks with pass/fail dot + last-updated timestamp.
- Modify `ui/apps/console/src/routes/workers/detail.tsx` — fetch `/workers/{id}/health`, render `<HealthPanel>`.
- Modify `ui/apps/console/src/routes/admin/workers.tsx` (if exists; else `routes/admin/index.tsx` admin worker list) — render health badge column.

**Tests:**
- `tests/node/test_health.py` — pure-function checks return expected schema.
- `tests/hub/services/test_mesh_health.py` — heartbeat with `health` field → Redis hash populated.
- `tests/cloud/cache/test_redis_health.py` — store/get round-trip.
- `tests/cloud/api/test_workers_health.py` — provider GET endpoint, ownership 403.
- `tests/cloud/api/test_admin_workers_health.py` — admin GET endpoint.

---

## Task 1: Proto schema for WorkerHealth

**Files:**
- Modify: `distensor/proto/worker.proto`
- Modify: `distensor/proto/mesh.proto`

- [ ] **Step 1: Add HealthCheck and WorkerHealth messages to worker.proto**

After the existing `WorkerMetrics` message (around `distensor/proto/worker.proto:134`), append:

```proto
// One environment health probe result reported by a worker.
message HealthCheck {
  string name = 1;     // stable id, e.g. "platform", "hub_reachable", "keychain"
  bool ok = 2;
  string detail = 3;   // human-readable, e.g. "Darwin 14.5 (arm64) — Apple Silicon"
}

// Snapshot of worker environment health, captured on each heartbeat.
message WorkerHealth {
  repeated HealthCheck checks = 1;
  // Unix seconds at which the snapshot was taken on the worker.
  double captured_at = 2;
}
```

- [ ] **Step 2: Add WorkerHealth field to HeartbeatNodeRequest in mesh.proto**

Modify `distensor/proto/mesh.proto:41-46`:

```proto
message HeartbeatNodeRequest {
  VersionHeader version = 1;
  string node_id = 2;
  string status = 3;
  WorkerMetrics metrics = 4;
  WorkerHealth health = 5;
}
```

`mesh.proto` already imports `worker.proto` (it uses `WorkerMetrics`), so no new import is needed. Verify with:

```bash
grep -n "import" distensor/proto/mesh.proto
```

If `worker.proto` is not imported, add `import "worker.proto";` at the top.

- [ ] **Step 3: Regenerate protos**

Run: `make proto`
Expected: completes without errors. New symbols `HealthCheck`, `WorkerHealth` should be importable.

Verify:
```bash
python -c "from distensor.proto import HeartbeatNodeRequest; r = HeartbeatNodeRequest(); print(r.HasField('health'))"
```
Expected: `False`

- [ ] **Step 4: Re-export new messages**

Modify `distensor/proto/__init__.py` — add `HealthCheck`, `WorkerHealth` to imports and `__all__`. Find the worker.proto exports block (search for `WorkerMetrics`) and add the two names alongside it.

- [ ] **Step 5: Commit**

```bash
git add distensor/proto/worker.proto distensor/proto/mesh.proto distensor/proto/__init__.py
git commit -m "feat(proto): add WorkerHealth field to HeartbeatNodeRequest"
```

---

## Task 2: Worker-side health check module

**Files:**
- Create: `distensor/node/health.py`
- Create: `tests/node/test_health.py`

The TUI version in `distributions/server/distensor_server/status_server.py:238-313` reads supervisor state. The worker-process version computes the same checks but takes its own `hub_endpoint` and `hub_connected` as plain args, so it can be called from `distensor.node.server` without the supervisor.

- [ ] **Step 1: Write failing tests**

Create `tests/node/test_health.py`:

```python
"""Tests for worker-side health snapshot."""

from absl.testing import absltest

from distensor.node.health import collect_health


class CollectHealthTest(absltest.TestCase):
    def test_returns_expected_check_names(self):
        snap = collect_health(hub_endpoint="localhost:50051", hub_connected=True)
        names = {c.name for c in snap.checks}
        self.assertIn("platform", names)
        self.assertIn("python", names)
        self.assertIn("distensor", names)
        self.assertIn("torch_mps", names)
        self.assertIn("mlx", names)
        self.assertIn("hub_reachable", names)
        self.assertIn("keychain", names)

    def test_hub_reachable_reflects_connected_arg(self):
        ok = collect_health(hub_endpoint="x:1", hub_connected=True)
        bad = collect_health(hub_endpoint="x:1", hub_connected=False)
        ok_check = next(c for c in ok.checks if c.name == "hub_reachable")
        bad_check = next(c for c in bad.checks if c.name == "hub_reachable")
        self.assertTrue(ok_check.ok)
        self.assertFalse(bad_check.ok)

    def test_captured_at_is_recent(self):
        import time
        snap = collect_health(hub_endpoint="x:1", hub_connected=True)
        self.assertAlmostEqual(snap.captured_at, time.time(), delta=2.0)


if __name__ == "__main__":
    absltest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python tests/node/test_health.py`
Expected: FAIL — `ModuleNotFoundError: No module named 'distensor.node.health'`

- [ ] **Step 3: Implement collect_health**

Create `distensor/node/health.py`:

```python
"""Worker-process environment health checks.

Snapshot reported to the hub on every heartbeat. Mirrors the TUI checks in
distributions/server/distensor_server/status_server.py but takes hub state
as parameters rather than reading supervisor-side state.
"""

from __future__ import annotations

import platform
import sys
import time

from distensor.proto import HealthCheck, WorkerHealth


def collect_health(*, hub_endpoint: str, hub_connected: bool) -> WorkerHealth:
    """Snapshot the local environment for the next heartbeat.

    Args:
        hub_endpoint: The hub address this worker is connected to (for detail).
        hub_connected: Whether the worker's gRPC channel to the hub is healthy.

    Returns:
        WorkerHealth proto with one HealthCheck per probe.
    """
    checks: list[HealthCheck] = []

    arch = platform.machine()
    system = platform.system()
    ver = platform.mac_ver()[0] if system == "Darwin" else platform.release()
    is_apple_silicon = system == "Darwin" and arch == "arm64"
    detail = f"{system} {ver} ({arch})"
    if is_apple_silicon:
        detail += " — Apple Silicon"
    checks.append(HealthCheck(name="platform", ok=True, detail=detail))

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    checks.append(HealthCheck(name="python", ok=True, detail=py_ver))

    try:
        import distensor

        dt_ver = getattr(distensor, "__version__", "unknown")
        checks.append(HealthCheck(name="distensor", ok=True, detail=dt_ver))
    except ImportError:
        checks.append(HealthCheck(name="distensor", ok=False, detail="not installed"))

    try:
        import torch

        mps_avail = (
            torch.backends.mps.is_available() if hasattr(torch.backends, "mps") else False
        )
        d = f"torch {torch.__version__}  mps={'available' if mps_avail else 'unavailable'}"
        checks.append(
            HealthCheck(name="torch_mps", ok=mps_avail or not is_apple_silicon, detail=d)
        )
    except ImportError:
        checks.append(HealthCheck(name="torch_mps", ok=False, detail="torch not installed"))

    try:
        import mlx.core as mx

        mlx_ver = getattr(mx, "__version__", "unknown")
        checks.append(HealthCheck(name="mlx", ok=True, detail=f"mlx.core {mlx_ver}"))
    except ImportError:
        checks.append(
            HealthCheck(name="mlx", ok=not is_apple_silicon, detail="mlx not installed")
        )

    checks.append(
        HealthCheck(
            name="hub_reachable",
            ok=hub_connected,
            detail=f"{hub_endpoint}  {'connected' if hub_connected else 'unreachable'}",
        )
    )

    keychain_ok = False
    keychain_detail = "unknown"
    try:
        import keyring

        backend = keyring.get_keyring()
        name = type(backend).__name__
        keychain_ok = "fail" not in name.lower() and "null" not in name.lower()
        rw = "rw" if keychain_ok else "ro"
        keychain_detail = f"{name} ({rw})"
    except Exception:
        keychain_detail = "not available"
    checks.append(HealthCheck(name="keychain", ok=keychain_ok, detail=keychain_detail))

    return WorkerHealth(checks=checks, captured_at=time.time())
```

- [ ] **Step 4: Run tests**

Run: `python tests/node/test_health.py`
Expected: PASS — 3 tests.

- [ ] **Step 5: Commit**

```bash
git add distensor/node/health.py tests/node/test_health.py
git commit -m "feat(node): add worker-side health snapshot module"
```

---

## Task 3: Wire health into worker heartbeat

**Files:**
- Modify: `distensor/node/server.py:663-685`

The heartbeat loop currently sends only `metrics`. Add `health` parallel to it.

- [ ] **Step 1: Locate the heartbeat loop**

Read `distensor/node/server.py:663-685`. The `_heartbeat_loop` builds a `HeartbeatNodeRequest` with `metrics`. Confirm `self._hub_endpoint` (or equivalent) is available — search the class for how `endpoint` is stored:

```bash
grep -n "hub_endpoint\|self._hub" distensor/node/server.py | head -20
```

If `hub_endpoint` is not stored on `self`, fall back to `self._config.hub_endpoint` or whatever stores the address. Use the existing field — do not introduce a new one.

- [ ] **Step 2: Add health collection to the heartbeat loop**

Modify `_heartbeat_loop` so the `HeartbeatNodeRequest` carries `health=` alongside `metrics=`:

```python
def _heartbeat_loop(self) -> None:
    """Send periodic heartbeats to hub.

    Each heartbeat carries a WorkerMetrics snapshot (memory utilization,
    bytes allocated by the compute backend) and a WorkerHealth snapshot
    (environment probes) so the cloud console and provider dashboards can
    render live device telemetry and diagnose unhealthy nodes.
    """
    from distensor.node.health import collect_health

    while not self._stop_event.is_set():
        if self._hub_client is not None:
            try:
                metrics = self._collect_worker_metrics()
                health = collect_health(
                    hub_endpoint=self._hub_endpoint,
                    hub_connected=True,  # we got here, so the channel is up
                )
                self._hub_client.mesh.heartbeat_node(
                    HeartbeatNodeRequest(
                        version=make_version_header(),
                        node_id=self._node_id,
                        status="idle",
                        metrics=metrics,
                        health=health,
                    )
                )
            except Exception as e:
                logger.warning(f"Heartbeat failed: {e}")

        self._stop_event.wait(self._config.heartbeat_interval_seconds)
```

If the actual attribute name on `self` differs (e.g. `self._endpoint` for hub addr), adjust accordingly — confirmed in Step 1.

- [ ] **Step 3: Smoke test the worker still starts**

Run: `make lint`
Expected: clean.

Run: `uv run python -m unittest discover -t . -s tests/node -p 'test_*.py' -v 2>&1 | tail -20`
Expected: existing node tests still pass; new `test_health` still passes.

- [ ] **Step 4: Commit**

```bash
git add distensor/node/server.py
git commit -m "feat(node): include WorkerHealth in heartbeats"
```

---

## Task 4: Redis storage for health snapshots

**Files:**
- Modify: `distensor/cloud/cache/redis_client.py`
- Create: `tests/cloud/cache/test_redis_health.py`

- [ ] **Step 1: Write failing test**

First, find the existing redis test pattern:

```bash
ls tests/cloud/cache/
```

Mirror the style of an existing test (likely uses fakeredis or a real test redis fixture). Create `tests/cloud/cache/test_redis_health.py`:

```python
"""Tests for worker health storage in Redis."""

import time
from absl.testing import absltest
import fakeredis

from distensor.cloud.cache.redis_client import RedisClient


class WorkerHealthStorageTest(absltest.TestCase):
    def setUp(self):
        self.client = RedisClient.__new__(RedisClient)
        self.client._client = fakeredis.FakeRedis(decode_responses=True)

    def test_store_and_get_health(self):
        checks = [
            {"name": "platform", "ok": True, "detail": "Darwin (arm64)"},
            {"name": "hub_reachable", "ok": False, "detail": "x:1 unreachable"},
        ]
        captured_at = time.time()
        self.client.store_worker_health("node-1", checks=checks, captured_at=captured_at)

        snap = self.client.get_worker_health("node-1")
        self.assertIsNotNone(snap)
        self.assertEqual(len(snap["checks"]), 2)
        self.assertAlmostEqual(snap["captured_at"], captured_at, places=3)
        self.assertEqual(snap["checks"][1]["name"], "hub_reachable")
        self.assertFalse(snap["checks"][1]["ok"])

    def test_get_health_missing_returns_none(self):
        self.assertIsNone(self.client.get_worker_health("nonexistent"))


if __name__ == "__main__":
    absltest.main()
```

If `fakeredis` is not already a dev dep, check first:

```bash
grep -n "fakeredis" pyproject.toml
```

If absent, look at how existing redis tests instantiate; copy that pattern. If they use a real redis fixture, mirror it instead of fakeredis.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python tests/cloud/cache/test_redis_health.py`
Expected: FAIL — `AttributeError: 'RedisClient' object has no attribute 'store_worker_health'`

- [ ] **Step 3: Add prefix and methods**

In `distensor/cloud/cache/redis_client.py`:

a) Find `RedisKeyPrefix` (search for `WORKER_METRICS = "worker:metrics:"`). Add next to it:

```python
WORKER_HEALTH = "worker:health:"
```

b) Add methods alongside the existing metrics methods (after `get_worker_metrics` at ~line 902):

```python
def store_worker_health(
    self,
    node_id: str,
    *,
    checks: list[dict[str, Any]],
    captured_at: float,
    ttl: int = 3600,
) -> None:
    """Persist the latest health snapshot for a worker.

    Stored as a single JSON blob keyed by node_id (last-writer-wins).
    TTL refreshed on every write so a node that stops heartbeating
    drops out automatically.

    Args:
        node_id: Worker node ID.
        checks: List of {"name", "ok", "detail"} dicts.
        captured_at: Unix seconds at which the worker captured the snapshot.
        ttl: Key expiry in seconds (refreshed on every write).
    """
    key = f"{RedisKeyPrefix.WORKER_HEALTH}{node_id}"
    payload = {"checks": checks, "captured_at": captured_at}
    self._client.set(key, json.dumps(payload), ex=ttl)

def get_worker_health(self, node_id: str) -> dict[str, Any] | None:
    """Return the most recent health snapshot for a worker, or None."""
    key = f"{RedisKeyPrefix.WORKER_HEALTH}{node_id}"
    raw = self._client.get(key)
    if raw is None:
        return None
    return json.loads(raw)
```

- [ ] **Step 4: Run tests**

Run: `uv run python tests/cloud/cache/test_redis_health.py`
Expected: PASS — 2 tests.

- [ ] **Step 5: Commit**

```bash
git add distensor/cloud/cache/redis_client.py tests/cloud/cache/test_redis_health.py
git commit -m "feat(cloud): store worker health snapshots in Redis"
```

---

## Task 5: Hub persists health on heartbeat

**Files:**
- Modify: `distensor/hub/services/mesh.py:386-410`
- Create: `tests/hub/services/test_mesh_health.py`

- [ ] **Step 1: Write failing test**

Create `tests/hub/services/test_mesh_health.py`. Pattern after the existing mesh service tests — find the heartbeat metrics test first:

```bash
grep -rn "store_worker_metrics\|HeartbeatNode" tests/hub/ | head
```

Mirror that structure with a unittest.mock for redis. Skeleton:

```python
"""Tests for WorkerHealth handling in MeshService.HeartbeatNode."""

from unittest.mock import MagicMock
from absl.testing import absltest

from distensor.hub.services.mesh import MeshServiceImpl
from distensor.hub.registry.nodes import NodeRegistry
from distensor.proto import (
    HealthCheck,
    HeartbeatNodeRequest,
    WorkerHealth,
    make_version_header,
)


class MeshHealthHeartbeatTest(absltest.TestCase):
    def setUp(self):
        self.registry = NodeRegistry()
        # Pre-register so heartbeat returns ok
        self.registry._nodes["node-1"] = MagicMock(last_heartbeat=0.0, status="idle")
        self.redis = MagicMock()
        self.svc = MeshServiceImpl(registry=self.registry, redis=self.redis)

    def test_heartbeat_persists_health(self):
        req = HeartbeatNodeRequest(
            version=make_version_header(),
            node_id="node-1",
            status="idle",
            health=WorkerHealth(
                captured_at=123.0,
                checks=[
                    HealthCheck(name="platform", ok=True, detail="Darwin"),
                    HealthCheck(name="hub_reachable", ok=False, detail="x"),
                ],
            ),
        )
        self.svc.HeartbeatNode(req, MagicMock())

        self.redis.store_worker_health.assert_called_once()
        kwargs = self.redis.store_worker_health.call_args.kwargs
        self.assertEqual(kwargs["node_id"], "node-1")
        self.assertEqual(kwargs["captured_at"], 123.0)
        self.assertEqual(len(kwargs["checks"]), 2)
        self.assertEqual(kwargs["checks"][1]["name"], "hub_reachable")

    def test_heartbeat_without_health_does_not_call_store(self):
        req = HeartbeatNodeRequest(
            version=make_version_header(), node_id="node-1", status="idle"
        )
        self.svc.HeartbeatNode(req, MagicMock())
        self.redis.store_worker_health.assert_not_called()


if __name__ == "__main__":
    absltest.main()
```

If the test setup (registry construction, MeshServiceImpl init) doesn't match your codebase, adapt by reading `distensor/hub/services/mesh.py` around `class MeshServiceImpl` to find the real constructor signature.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python tests/hub/services/test_mesh_health.py`
Expected: FAIL — `store_worker_health` not called (no implementation yet).

- [ ] **Step 3: Persist health in HeartbeatNode**

In `distensor/hub/services/mesh.py`, immediately after the existing metrics block (`distensor/hub/services/mesh.py:386-410`, before the `return HeartbeatNodeResponse(...)`), add:

```python
if self._redis is not None and request.HasField("health"):
    import redis as _redis_lib

    h = request.health
    checks_payload = [
        {"name": c.name, "ok": c.ok, "detail": c.detail} for c in h.checks
    ]
    try:
        self._redis.store_worker_health(
            node_id=request.node_id,
            checks=checks_payload,
            captured_at=h.captured_at,
        )
    except _redis_lib.RedisError as e:
        logger.warning(f"store_worker_health failed for {request.node_id}: {e}")
```

- [ ] **Step 4: Run tests**

Run: `uv run python tests/hub/services/test_mesh_health.py`
Expected: PASS — 2 tests.

Run the full mesh test module to ensure no regression:
```bash
uv run python -m unittest discover -t . -s tests/hub -p 'test_*.py' -v 2>&1 | tail -20
```

- [ ] **Step 5: Commit**

```bash
git add distensor/hub/services/mesh.py tests/hub/services/test_mesh_health.py
git commit -m "feat(hub): persist worker health snapshots on heartbeat"
```

---

## Task 6: Pydantic schemas

**Files:**
- Modify: `distensor/cloud/api/schemas.py:415-435`

- [ ] **Step 1: Add health schemas**

After the `WorkerMetricsResponse` block (`distensor/cloud/api/schemas.py:431-435`), append:

```python
class WorkerHealthCheck(BaseModel):
    """One environment health probe result."""

    name: str
    ok: bool
    detail: str


class WorkerHealthResponse(BaseModel):
    """Latest health snapshot for a worker."""

    node_id: str
    captured_at: float
    checks: list[WorkerHealthCheck]
```

- [ ] **Step 2: Add health_summary to AdminWorkerResponse**

Find `AdminWorkerResponse` at `distensor/cloud/api/schemas.py:281`. Add:

```python
health_summary: str = "unknown"  # "ok" | "degraded" | "unhealthy" | "unknown"
```

with a brief docstring. Default `"unknown"` keeps it backward-compatible if Redis has no entry.

- [ ] **Step 3: Lint**

Run: `make lint`
Expected: clean.

- [ ] **Step 4: Commit**

```bash
git add distensor/cloud/api/schemas.py
git commit -m "feat(cloud): add WorkerHealth schemas"
```

---

## Task 7: Provider GET /workers/{nodeId}/health

**Files:**
- Modify: `distensor/cloud/api/routers/workers.py`
- Create: `tests/cloud/api/test_workers_health.py`

- [ ] **Step 1: Write failing test**

First, find the existing pattern for provider endpoint tests:

```bash
ls tests/cloud/api/ && grep -ln "workers" tests/cloud/api/test_*.py | head -3
```

Mirror an existing `test_workers_*.py` test. The TestClient and auth fixture should be exactly the same — copy from a metrics test.

Skeleton (adapt fixtures to whatever the existing tests use):

```python
"""Tests for GET /workers/{node_id}/health."""

from absl.testing import absltest
from fastapi.testclient import TestClient

# Import whatever app + override fixtures the existing workers tests use.
# from tests.cloud.api.conftest_helpers import build_app, fake_provider_auth, fake_redis_with_health
# (replace with your project's actual helpers)


class WorkerHealthEndpointTest(absltest.TestCase):
    def test_owner_gets_health(self):
        # Seed redis fake with a snapshot for node "n1" owned by provider "p1"
        # ... (use the same seeding pattern as the metrics tests)
        client = TestClient(app)  # configured with provider p1 auth
        r = client.get("/workers/n1/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["node_id"], "n1")
        self.assertIn("checks", body)
        self.assertGreater(len(body["checks"]), 0)

    def test_non_owner_403(self):
        # auth as p2, worker owned by p1
        ...

    def test_missing_worker_404(self):
        ...

    def test_no_snapshot_returns_empty_checks(self):
        # Worker exists, no Redis entry
        ...
```

**Important:** If you don't already know the test harness shape, read one full existing test file end-to-end before writing this one. Don't guess fixtures.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python tests/cloud/api/test_workers_health.py`
Expected: FAIL — 404 on the route (not yet implemented).

- [ ] **Step 3: Add the route**

Append to `distensor/cloud/api/routers/workers.py`:

```python
@router.get("/{node_id}/health", response_model=WorkerHealthResponse)
async def get_worker_health(
    node_id: str,
    auth: RequireProvider,
    worker_svc: WorkerRegistrySvc,
    redis: Redis,
) -> WorkerHealthResponse:
    """Latest environment health snapshot for a worker.

    Backed by Redis ``worker:health:{node_id}`` (TTL 1h, refreshed on every
    heartbeat). Provider must own the worker. Returns empty checks if no
    snapshot is currently stored (e.g., the worker has not yet heartbeat
    or has been silent past the TTL).
    """
    worker = worker_svc.get_worker(node_id)
    if not worker:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Worker not found"
        )
    if worker.provider_id != auth.provider_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Access denied"
        )
    if redis is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Health backend unavailable",
        )

    snap = redis.get_worker_health(node_id)
    if snap is None:
        return WorkerHealthResponse(node_id=node_id, captured_at=0.0, checks=[])
    return WorkerHealthResponse(
        node_id=node_id,
        captured_at=float(snap.get("captured_at", 0.0)),
        checks=[WorkerHealthCheck(**c) for c in snap.get("checks", [])],
    )
```

Update the imports at the top of the file:

```python
from distensor.cloud.api.schemas import (
    WorkerHealthCheck,
    WorkerHealthResponse,
    WorkerListResponse,
    WorkerMetricsPoint,
    WorkerMetricsResponse,
    WorkerResponse,
)
```

- [ ] **Step 4: Run tests**

Run: `uv run python tests/cloud/api/test_workers_health.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add distensor/cloud/api/routers/workers.py tests/cloud/api/test_workers_health.py
git commit -m "feat(cloud): expose GET /workers/{id}/health for providers"
```

---

## Task 8: Admin GET /admin/workers/{nodeId}/health + summary in list

**Files:**
- Modify: `distensor/cloud/api/routers/admin.py`
- Create: `tests/cloud/api/test_admin_workers_health.py`

- [ ] **Step 1: Write failing test**

Mirror Task 7's test, but for the admin route at `/admin/workers/{id}/health` and using the admin auth fixture:

```python
def test_admin_can_read_any_worker_health(self):
    # auth as admin; worker owned by some provider
    client = TestClient(app)  # admin auth
    r = client.get("/admin/workers/n1/health")
    self.assertEqual(r.status_code, 200)
    body = r.json()
    self.assertEqual(body["node_id"], "n1")

def test_non_admin_403(self):
    # auth as provider, hitting admin route
    ...

def test_admin_workers_list_includes_health_summary(self):
    client = TestClient(app)  # admin auth
    r = client.get("/admin/workers")
    self.assertEqual(r.status_code, 200)
    body = r.json()
    self.assertGreaterEqual(len(body["items"]), 1)
    self.assertIn(body["items"][0]["health_summary"], ["ok", "degraded", "unhealthy", "unknown"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python tests/cloud/api/test_admin_workers_health.py`
Expected: FAIL.

- [ ] **Step 3: Add admin endpoint and summary helper**

In `distensor/cloud/api/routers/admin.py`, add a helper at module scope:

```python
def _summarize_health(snap: dict | None) -> str:
    """Reduce a stored snapshot to one of: ok | degraded | unhealthy | unknown."""
    if snap is None:
        return "unknown"
    checks = snap.get("checks") or []
    if not checks:
        return "unknown"
    failing = [c for c in checks if not c.get("ok", False)]
    if not failing:
        return "ok"
    # hub_reachable failure is the most severe (cannot do work).
    if any(c.get("name") == "hub_reachable" for c in failing):
        return "unhealthy"
    return "degraded"
```

Add the per-worker route (place near other `/admin/workers/{node_id}/...` endpoints):

```python
@router.get("/workers/{node_id}/health", response_model=WorkerHealthResponse)
async def admin_get_worker_health(
    node_id: str,
    auth: RequireAdmin,
    redis: Redis,
) -> WorkerHealthResponse:
    """Admin: latest health snapshot for any worker (no ownership check)."""
    del auth
    if redis is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Health backend unavailable",
        )
    snap = redis.get_worker_health(node_id)
    if snap is None:
        return WorkerHealthResponse(node_id=node_id, captured_at=0.0, checks=[])
    return WorkerHealthResponse(
        node_id=node_id,
        captured_at=float(snap.get("captured_at", 0.0)),
        checks=[WorkerHealthCheck(**c) for c in snap.get("checks", [])],
    )
```

Adjust imports at the top of `admin.py`:

```python
from distensor.cloud.api.deps import Redis, RequireAdmin  # add Redis if not already
from distensor.cloud.api.schemas import (
    AdminWorkerListResponse,
    AdminWorkerResponse,
    WorkerHealthCheck,
    WorkerHealthResponse,
)
```

In `list_all_workers` (`distensor/cloud/api/routers/admin.py:63-109`), populate `health_summary` for each worker. Inject `redis: Redis` into the signature, then in the loop where each `AdminWorkerResponse` is built, call `_summarize_health(redis.get_worker_health(w.node_id) if redis else None)` and pass the result. If the loop fetches dozens of workers, batch-fetching is unnecessary at this scale (admin list is small) — one Redis GET per worker is fine.

- [ ] **Step 4: Run tests**

Run: `uv run python tests/cloud/api/test_admin_workers_health.py`
Expected: PASS — 3 tests.

Re-run admin router tests:
```bash
uv run python -m unittest discover -t . -s tests/cloud/api -p 'test_admin*.py' -v 2>&1 | tail -20
```

- [ ] **Step 5: Commit**

```bash
git add distensor/cloud/api/routers/admin.py tests/cloud/api/test_admin_workers_health.py
git commit -m "feat(cloud): admin worker health endpoint + health_summary on list"
```

---

## Task 9: TS API client types and methods

**Files:**
- Modify: `ui/packages/api-client/src/types.ts:67-77`
- Modify: `ui/packages/api-client/src/endpoints/workers.ts`
- Modify: `ui/packages/api-client/src/endpoints/admin.ts`

- [ ] **Step 1: Add types**

In `ui/packages/api-client/src/types.ts`, after the existing `WorkerMetricsResponse` interface (~line 77), add:

```typescript
export type WorkerHealthSummary = "ok" | "degraded" | "unhealthy" | "unknown";

export interface WorkerHealthCheck {
  name: string;
  ok: boolean;
  detail: string;
}

export interface WorkerHealthResponse {
  node_id: string;
  captured_at: number;
  checks: WorkerHealthCheck[];
}
```

Find the `AdminWorkerResponse` interface (or whatever the admin worker shape is — search for `AdminWorker`) and add:

```typescript
health_summary: WorkerHealthSummary;
```

- [ ] **Step 2: Add provider endpoint**

In `ui/packages/api-client/src/endpoints/workers.ts`, add:

```typescript
import type {
  WorkerHealthResponse,
  WorkerListResponse,
  WorkerMetricsResponse,
  WorkerResponse,
} from "../types";

export function health(nodeId: string): Promise<WorkerHealthResponse> {
  return request(`/workers/${nodeId}/health`);
}
```

- [ ] **Step 3: Add admin endpoint**

In `ui/packages/api-client/src/endpoints/admin.ts`, add:

```typescript
export function workerHealth(nodeId: string): Promise<WorkerHealthResponse> {
  return request(`/admin/workers/${nodeId}/health`);
}
```

(Also add the `WorkerHealthResponse` type import at the top.)

- [ ] **Step 4: Build the client package**

Run: `pnpm --filter @distensor/api-client build` (or whatever the build cmd is — check `ui/packages/api-client/package.json`).
Expected: clean.

- [ ] **Step 5: Commit**

```bash
git add ui/packages/api-client
git commit -m "feat(api-client): add worker health endpoints + types"
```

---

## Task 10: HealthPanel component

**Files:**
- Create: `ui/apps/console/src/components/HealthPanel.tsx`

- [ ] **Step 1: Implement HealthPanel**

```tsx
import type { WorkerHealthCheck } from "@distensor/api-client";

export interface HealthPanelProps {
  capturedAt: number;
  checks: WorkerHealthCheck[];
  loading?: boolean;
  error?: unknown;
}

function ageSeconds(capturedAt: number): number {
  if (!capturedAt) return Infinity;
  return Math.max(0, Date.now() / 1000 - capturedAt);
}

function formatAge(seconds: number): string {
  if (!isFinite(seconds)) return "never";
  if (seconds < 60) return `${Math.round(seconds)}s ago`;
  if (seconds < 3600) return `${Math.round(seconds / 60)}m ago`;
  return `${Math.round(seconds / 3600)}h ago`;
}

export function HealthPanel({ capturedAt, checks, loading, error }: HealthPanelProps) {
  if (loading) return <div className="rounded border p-4 text-sm">Loading health…</div>;
  if (error) {
    return (
      <div className="rounded border border-red-300 bg-red-50 p-4 text-sm">
        Failed to load health.
      </div>
    );
  }
  if (!checks.length) {
    return (
      <div className="rounded border p-4 text-sm text-slate-500">
        No health snapshot yet — worker has not heartbeat with health since the
        feature became available.
      </div>
    );
  }

  return (
    <div className="rounded border">
      <div className="flex items-center justify-between border-b px-4 py-2 text-sm">
        <span className="font-medium">Health</span>
        <span className="text-slate-500">Updated {formatAge(ageSeconds(capturedAt))}</span>
      </div>
      <ul className="divide-y">
        {checks.map((c) => (
          <li key={c.name} className="flex items-center gap-3 px-4 py-2 text-sm">
            <span
              aria-label={c.ok ? "ok" : "fail"}
              className={`inline-block h-2.5 w-2.5 rounded-full ${
                c.ok ? "bg-green-500" : "bg-red-500"
              }`}
            />
            <span className="w-32 font-mono text-xs uppercase tracking-wide text-slate-600">
              {c.name}
            </span>
            <span className="flex-1 text-slate-700">{c.detail}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
```

If the project uses different styling primitives (CSS modules, styled-components), adapt to match — but **do not** introduce a new styling system. Read one nearby component first to check.

- [ ] **Step 2: Build console**

Run: `make console-build` (or `pnpm --filter @distensor/console build`).
Expected: TypeScript clean.

- [ ] **Step 3: Commit**

```bash
git add ui/apps/console/src/components/HealthPanel.tsx
git commit -m "feat(console): HealthPanel component"
```

---

## Task 11: Wire HealthPanel into worker detail page

**Files:**
- Modify: `ui/apps/console/src/routes/workers/detail.tsx`

- [ ] **Step 1: Add health query and panel**

Near the existing `metricsQ` in `WorkerDetailRoute`, add:

```tsx
const healthQ = useQuery({
  queryKey: ["workers", nodeId, "health"],
  queryFn: () => workersApi.health(nodeId),
  refetchInterval: 15_000,  // align with hub heartbeat cadence (~10s) plus a buffer
});
```

Then render `<HealthPanel>` in the existing layout — pick a sensible spot (e.g., above the metrics charts, since health is the diagnostic-first view):

```tsx
<HealthPanel
  capturedAt={healthQ.data?.captured_at ?? 0}
  checks={healthQ.data?.checks ?? []}
  loading={healthQ.isLoading}
  error={healthQ.error}
/>
```

Imports:
```tsx
import { HealthPanel } from "../../components/HealthPanel";
```

- [ ] **Step 2: Manual verification**

Run: `make console-dev` (or `pnpm --filter @distensor/console dev`).
With sandbox cloud running (`make sandbox-cloud-up`), navigate to a worker detail page in the browser. Confirm:
- Health panel renders.
- All checks green when the worker is healthy.
- Stop the hub (`docker compose stop hub` or equivalent), wait ~15s, refresh: `hub_reachable` flips to red within one heartbeat interval.

If you cannot run the sandbox, state so explicitly in the commit body — do not silently skip.

- [ ] **Step 3: Commit**

```bash
git add ui/apps/console/src/routes/workers/detail.tsx
git commit -m "feat(console): show HealthPanel on worker detail"
```

---

## Task 12: Health badge in admin worker list

**Files:**
- Modify: `ui/apps/console/src/routes/admin/workers.tsx` (or whichever file renders the admin worker table — verify with `grep -rn "AdminWorker\|/admin/workers" ui/apps/console/src/routes/admin`)

- [ ] **Step 1: Locate the admin workers list component**

```bash
grep -rn "admin.*workers\|AdminWorker" ui/apps/console/src/routes/ | head -10
```

Open the file that renders the admin worker table. Find the column definitions or row rendering.

- [ ] **Step 2: Add health badge column**

Add a small inline badge based on `health_summary`:

```tsx
function HealthBadge({ summary }: { summary: WorkerHealthSummary }) {
  const cls = {
    ok: "bg-green-100 text-green-800",
    degraded: "bg-amber-100 text-amber-800",
    unhealthy: "bg-red-100 text-red-800",
    unknown: "bg-slate-100 text-slate-600",
  }[summary];
  return (
    <span className={`rounded px-2 py-0.5 text-xs font-medium ${cls}`}>
      {summary}
    </span>
  );
}
```

Render `<HealthBadge summary={worker.health_summary} />` in the row. Match existing column placement conventions.

Import:
```tsx
import type { WorkerHealthSummary } from "@distensor/api-client";
```

- [ ] **Step 3: Build**

Run: `make console-build`.
Expected: clean.

- [ ] **Step 4: Manual verification**

With sandbox cloud + admin token in the console:
- Visit `/admin/workers`. Each row shows a health badge.
- Stop the hub, wait, refresh: at least one row turns "unhealthy".

- [ ] **Step 5: Commit**

```bash
git add ui/apps/console/src/routes/admin
git commit -m "feat(console): admin worker list shows health badge"
```

---

## Task 13: End-to-end verification + docs touch-up

**Files:**
- Modify: `docs/architecture/system-design/control-plane.rst` (or the page that lists Cloud API surface — verify with `grep -rn "/workers/.*metrics" docs/`)

- [ ] **Step 1: Run the full test suite**

Run: `make test`
Expected: all green.

- [ ] **Step 2: Lint**

Run: `make lint`
Expected: clean.

- [ ] **Step 3: Update API surface docs**

Find where `/workers/{id}/metrics` is documented (it must be — it's the closest sibling). Add `/workers/{id}/health` and `/admin/workers/{id}/health` alongside it. Keep it terse — one line per endpoint, matching whatever existing line format reads.

If no doc currently lists the metrics endpoint, skip this step. Do not invent a new doc page.

- [ ] **Step 4: Acceptance test (manual, end-to-end)**

With `make sandbox-cloud-up`:
1. Open console, log in as a provider that owns at least one worker.
2. Worker detail → Health panel shows all green.
3. `docker compose stop hub`. Wait 30s. Refresh worker detail.
4. `hub_reachable` shows red, panel timestamp shows recent. ✓ (issue acceptance criterion)
5. Switch to admin token. `/admin/workers` shows that worker as `unhealthy`. ✓
6. As a different provider (not the owner), `GET /workers/{that-node-id}/health` returns 403. ✓

Document any acceptance check you couldn't execute in the PR description.

- [ ] **Step 5: Commit + PR**

```bash
git add docs/
git commit -m "docs: list /workers/{id}/health endpoints" || true  # may be no-op
```

Push the branch and open a PR per the project's PR-only workflow (feature → develop). Include in the PR body:
- Link to issue #59
- Acceptance steps with results
- Note that this is an additive proto change (backward compatible: old workers send no `health` field; old hubs ignore unknown fields).

Then run `make bump-patch` per the per-PR versioning preference and push the version bump commit. Tag is pushed only after main merge.

---

## Self-Review

- **Spec coverage:** Issue #59 lists 6 numbered scope items. Task 3 covers (1) agent-side heartbeat health. Tasks 4–5 cover (2) hub→Redis. Task 7 covers (3) `/workers/{nodeId}/health` with ownership. Task 8 covers (4) admin mirror. Task 11 covers (5) Health panel on Worker Detail. Task 12 covers (6) admin list health badge. Acceptance criterion (red within one heartbeat) is verified in Task 13 step 4. ✓
- **Placeholder scan:** Task 7 and Task 8 test skeletons say "adapt fixtures to whatever the existing tests use" — this is a hand-off, not a placeholder, because the engineer cannot guess fixtures without reading the codebase. Same for Task 12 step 1 (locate the file). All code-producing steps include actual code. ✓
- **Type consistency:** `WorkerHealth` (proto) → `{checks, captured_at}`. `WorkerHealthResponse` (Pydantic + TS) → `{node_id, captured_at, checks}`. `WorkerHealthCheck` → `{name, ok, detail}` everywhere. `health_summary` strings match exactly: `"ok" | "degraded" | "unhealthy" | "unknown"` in admin.py helper, schema default, TS union, and badge map. ✓

---

## Notes for the executor

- **Do not** merge this with the supervisor TUI's `/health` server. They serve different audiences (LAN-local TUI vs hub-pushed cloud snapshot). The TUI keeps its independent endpoint as the issue requested.
- Proto change is additive — old workers continue to work (the field is just absent), and old hubs ignore unknown fields. No migration needed.
- The `keychain` check requires `keyring` to be importable in the worker process. It already is for the supervisor. If the worker's pyproject extra does not include `keyring`, the check returns `ok=False` with detail `"not available"` — that is correct behavior, not a bug.
