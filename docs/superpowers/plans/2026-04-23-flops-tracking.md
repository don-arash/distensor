# FLOPs Tracking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Surface FLOPs consumed/delivered in the UI for trainers and providers. Closes GitHub issue #57.

**Architecture:** The ledger already has a `flops` column (landed in #56 / PR #62) and `CloudProgressCallback` already accepts a `flops_per_step` parameter. Remaining work is backend aggregation (SUM over `ledger_events.flops`), expose it on the existing `/usage/run/{id}` and `/usage/provider` responses, a small `distensor.training.flops_per_step` helper so trainers don't hand-roll the formula, and UI rendering on the run detail page + earnings page.

**Tech Stack:** SQLAlchemy `func.sum`, FastAPI/Pydantic, React + TanStack Query, TypeScript.

---

## File Structure

**Created:**
- `distensor/training/flops.py` — one function: `flops_per_step(model, batch_size, include_backward=True)` wrapping `mesh.profile_model`.
- `tests/cloud/services/test_accounting_service.py` — covers new `total_flops` in `UsageSummary` / `ProviderUsage`.
- `tests/training/test_flops.py` — covers the helper.

**Modified:**
- `distensor/cloud/services/accounting.py` — add `total_flops` field to `UsageSummary` and `ProviderUsage` dataclasses; extend two SQL aggregations.
- `distensor/cloud/api/schemas.py` — add `total_flops` to `UsageSummaryResponse` and `ProviderUsageResponse`.
- `distensor/cloud/api/routers/usage.py` — forward the new field in both handlers.
- `distensor/training/__init__.py` — export `flops_per_step`.
- `ui/packages/api-client/src/types.ts` (or wherever usage types live) — add `total_flops: number`.
- `ui/apps/console/src/routes/earnings.tsx` — replace "not yet enabled" Payouts card with a "Compute delivered (FLOPs)" card.
- `ui/apps/console/src/routes/runs/detail.tsx` — add a Compute Consumed metric card.
- `ui/apps/console/src/lib/format.ts` — add `formatFlops(n)` (scaled P/T/G).

**Out of scope (separate issues):**
- Run-level `flops_per_step` storage on `Run` model (unnecessary — trainer computes and passes through callback).
- Historical per-step FLOPs chart (issue #58).
- Daily rollups (issue #60).

---

### Task 1: Service-layer aggregation

**Files:**
- Modify: `distensor/cloud/services/accounting.py`
- Create: `tests/cloud/services/test_accounting_service.py`

- [ ] **Step 1: Write the failing test**

Create `tests/cloud/services/test_accounting_service.py`:

```python
"""Tests for AccountingService aggregations — focus on FLOPs totals (issue #57)."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from distensor.cloud.db.models import (
    LedgerEvent,
    LedgerEventType,
    Provider,
    Run,
    RunStatus,
    User,
    Worker,
)
from distensor.cloud.services.accounting import AccountingService, DateRange

if TYPE_CHECKING:
    from sqlalchemy.orm import Session


def _seed(session: Session) -> tuple[User, Provider, Worker, Run]:
    user = User(email=f"t-{uuid.uuid4().hex[:8]}@example.com", name="T")
    provider = Provider(email=f"p-{uuid.uuid4().hex[:8]}@example.com", name="P")
    session.add_all([user, provider])
    session.flush()
    worker = Worker(provider_id=provider.id, node_id=f"n-{uuid.uuid4().hex[:8]}")
    session.add(worker)
    session.flush()
    run = Run(user_id=user.id, status=RunStatus.RUNNING, total_steps=100)
    session.add(run)
    session.flush()
    return user, provider, worker, run


def test_run_usage_summary_sums_flops(db_session):
    _, _, worker, run = _seed(db_session)
    for flops in (1_000_000, 2_000_000, 3_000_000):
        db_session.add(
            LedgerEvent(
                run_id=run.id,
                worker_id=worker.id,
                event_type=LedgerEventType.STEP_COMPLETED,
                steps_completed=1,
                flops=flops,
            )
        )
    db_session.flush()

    summary = AccountingService(db_session).get_usage_summary(str(run.id))
    assert summary is not None
    assert summary.total_flops == 6_000_000


def test_run_usage_summary_missing_flops_treated_as_zero(db_session):
    _, _, worker, run = _seed(db_session)
    # One STEP_COMPLETED with flops, one USAGE_HEARTBEAT without.
    db_session.add_all(
        [
            LedgerEvent(
                run_id=run.id,
                worker_id=worker.id,
                event_type=LedgerEventType.STEP_COMPLETED,
                steps_completed=1,
                flops=5_000_000,
            ),
            LedgerEvent(
                run_id=run.id,
                worker_id=worker.id,
                event_type=LedgerEventType.USAGE_HEARTBEAT,
                duration_seconds=10.0,
            ),
        ]
    )
    db_session.flush()

    summary = AccountingService(db_session).get_usage_summary(str(run.id))
    assert summary is not None
    assert summary.total_flops == 5_000_000


def test_provider_usage_sums_flops(db_session):
    _, provider, worker, run = _seed(db_session)
    now = datetime.now(timezone.utc)
    db_session.add_all(
        [
            LedgerEvent(
                run_id=run.id,
                worker_id=worker.id,
                event_type=LedgerEventType.STEP_COMPLETED,
                steps_completed=1,
                flops=10_000_000,
                timestamp=now,
            ),
            LedgerEvent(
                run_id=run.id,
                worker_id=worker.id,
                event_type=LedgerEventType.STEP_COMPLETED,
                steps_completed=1,
                flops=20_000_000,
                timestamp=now,
            ),
        ]
    )
    db_session.flush()

    usage = AccountingService(db_session).get_provider_usage(
        str(provider.id),
        DateRange(start=now - timedelta(days=1), end=now + timedelta(days=1)),
    )
    assert usage is not None
    assert usage.total_flops == 30_000_000
```

- [ ] **Step 2: Run tests red**

```
uv run pytest tests/cloud/services/test_accounting_service.py -v
```

Expected: 3 failures (`total_flops` attribute does not exist).

- [ ] **Step 3: Extend dataclasses**

In `distensor/cloud/services/accounting.py`, add `total_flops: int = 0` at the end of both `UsageSummary` (line 52–74 area) and `ProviderUsage` (line 78–100 area) dataclass definitions. Keep field order: existing fields, then `total_flops`.

- [ ] **Step 4: Extend `get_usage_summary` query**

Locate `get_usage_summary` (around line 235). Its current `select(...)` gathers `func.sum(LedgerEvent.duration_seconds)`, `func.sum(LedgerEvent.steps_completed)`, `func.sum(LedgerEvent.bytes_transferred)`, `func.count(func.distinct(LedgerEvent.worker_id))`, `func.count()`. Add a sixth column: `func.coalesce(func.sum(LedgerEvent.flops), 0)`. Unpack into a new `total_flops` local and pass to the returned `UsageSummary(...)`.

**Note:** `COALESCE` is important because `flops` is nullable and `SUM` over all-NULLs returns NULL.

- [ ] **Step 5: Extend `get_provider_usage` query**

Locate `get_provider_usage` (around line 320). Same pattern — add `func.coalesce(func.sum(LedgerEvent.flops), 0)` and return it.

- [ ] **Step 6: Tests pass**

```
uv run pytest tests/cloud/services/ -v
```

Expected: all green.

- [ ] **Step 7: Commit**

```bash
git add tests/cloud/services/test_accounting_service.py distensor/cloud/services/accounting.py
git commit -m "feat(cloud): aggregate total_flops in UsageSummary and ProviderUsage"
```

---

### Task 2: API schemas + router forwarding

**Files:**
- Modify: `distensor/cloud/api/schemas.py`
- Modify: `distensor/cloud/api/routers/usage.py`

- [ ] **Step 1: Extend Pydantic responses**

In `distensor/cloud/api/schemas.py`, locate `UsageSummaryResponse` and `ProviderUsageResponse` classes. Add:

```python
total_flops: int = 0
```

to each. Keep default-0 so existing clients aren't broken if a deployment momentarily returns the old shape (Pydantic will default on missing).

- [ ] **Step 2: Forward in router**

In `distensor/cloud/api/routers/usage.py`:

- `get_run_usage` (line 38+): the "no summary" fallback (line 55-62) needs `total_flops=0`; the happy path (line 65-72) needs `total_flops=summary.total_flops`.
- `get_provider_usage` (line 75+): both branches the same way.

- [ ] **Step 3: Run cloud API tests**

```
uv run pytest tests/cloud/ -v
```

Expected: all green.

- [ ] **Step 4: Commit**

```bash
git add distensor/cloud/api/schemas.py distensor/cloud/api/routers/usage.py
git commit -m "feat(cloud): expose total_flops on /usage/run and /usage/provider"
```

---

### Task 3: Trainer helper `flops_per_step`

**Files:**
- Create: `distensor/training/flops.py`
- Create: `tests/training/test_flops.py`
- Modify: `distensor/training/__init__.py`

- [ ] **Step 1: Write the failing test**

First confirm the ModelProfile shape: `grep -n "class ModelProfile\|estimated_flops_per_sample" distensor/mesh/types.py`.

Create `tests/training/test_flops.py`:

```python
"""Tests for distensor.training.flops_per_step."""

from __future__ import annotations

from unittest.mock import patch

import torch
from torch import nn

from distensor.mesh.types import ModelProfile
from distensor.training.flops import flops_per_step


def test_flops_per_step_matches_formula():
    model = nn.Linear(4, 4)
    profile = ModelProfile(
        total_params=20,
        trainable_params=20,
        param_memory_bytes=80,
        estimated_activation_memory_bytes=0,
        estimated_flops_per_sample=100,
        layer_breakdown={},
        recommendations=[],
    )
    with patch("distensor.training.flops.profile_model", return_value=profile):
        result = flops_per_step(model, batch_size=8)

    # forward + backward ≈ 3x
    assert result == 100 * 8 * 3


def test_flops_per_step_forward_only():
    model = nn.Linear(4, 4)
    profile = ModelProfile(
        total_params=20,
        trainable_params=20,
        param_memory_bytes=80,
        estimated_activation_memory_bytes=0,
        estimated_flops_per_sample=50,
        layer_breakdown={},
        recommendations=[],
    )
    with patch("distensor.training.flops.profile_model", return_value=profile):
        result = flops_per_step(model, batch_size=4, include_backward=False)
    assert result == 50 * 4
```

Run red: `uv run pytest tests/training/test_flops.py -v` → ModuleNotFoundError.

- [ ] **Step 2: Implement the helper**

Create `distensor/training/flops.py`:

```python
"""Estimate FLOPs consumed per training step.

Thin wrapper around :func:`distensor.mesh.profiling.profile_model` that
applies the conventional forward+backward multiplier to the per-sample
FLOPs estimate and scales by batch size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from distensor.mesh.profiling import profile_model

if TYPE_CHECKING:
    from torch import nn

# Backward pass is ~2x a forward pass on standard autograd; include the
# forward itself and you land at 3x. Good enough for a "work done" number.
_BACKWARD_MULTIPLIER = 3


def flops_per_step(
    model: nn.Module,
    batch_size: int,
    *,
    include_backward: bool = True,
) -> int:
    """Return estimated FLOPs for one training step at the given batch size.

    Args:
        model: The model being trained (any ``torch.nn.Module``).
        batch_size: Global batch size per step (not micro-batch).
        include_backward: If True, multiplies by 3x to cover fwd + bwd.
            Set False if you only forward (e.g. inference-style eval).

    Returns:
        Estimated FLOPs as an integer, suitable for the ``flops_per_step``
        kwarg of :class:`distensor.training.CloudProgressCallback`.
    """
    profile = profile_model(model)
    per_sample = profile.estimated_flops_per_sample
    multiplier = _BACKWARD_MULTIPLIER if include_backward else 1
    return int(per_sample * batch_size * multiplier)
```

Export in `distensor/training/__init__.py` alphabetically with other training exports.

- [ ] **Step 3: Tests pass**

```
uv run pytest tests/training/ -v
```

Expected: all green.

- [ ] **Step 4: Commit**

```bash
git add distensor/training/flops.py distensor/training/__init__.py tests/training/test_flops.py
git commit -m "feat(training): flops_per_step helper for CloudProgressCallback"
```

---

### Task 4: Frontend types + format helper

**Files:**
- Modify: `ui/packages/api-client/src/endpoints/usage.ts` (or wherever the usage type lives)
- Modify: `ui/apps/console/src/lib/format.ts`

- [ ] **Step 1: Add `total_flops` to TS types**

First locate the usage response type: `grep -rn "total_duration_seconds" ui/`. It's probably in `ui/packages/api-client/src/endpoints/usage.ts` or a sibling types file.

Add `total_flops: number;` to both the run-usage and provider-usage response types.

- [ ] **Step 2: Add formatFlops to format.ts**

In `ui/apps/console/src/lib/format.ts`, add:

```ts
export function formatFlops(flops: number | null | undefined): string {
  if (!flops || flops <= 0) return "0 FLOPs";
  const units = ["FLOPs", "kFLOPs", "MFLOPs", "GFLOPs", "TFLOPs", "PFLOPs", "EFLOPs"];
  let idx = 0;
  let val = flops;
  while (val >= 1000 && idx < units.length - 1) {
    val /= 1000;
    idx += 1;
  }
  const decimals = val >= 100 ? 0 : val >= 10 ? 1 : 2;
  return `${val.toFixed(decimals)} ${units[idx]}`;
}
```

- [ ] **Step 3: Commit**

```bash
git add ui/packages/api-client/src/endpoints/usage.ts ui/apps/console/src/lib/format.ts
git commit -m "feat(ui): total_flops type + formatFlops helper"
```

---

### Task 5: Earnings page — replace placeholder with FLOPs

**Files:**
- Modify: `ui/apps/console/src/routes/earnings.tsx`

- [ ] **Step 1: Replace the Payouts card**

Replace the entire `earnings.tsx` body so the grid gets a new "Compute delivered (FLOPs)" card and the bottom Payouts card is **removed** (not just hidden). The audit flagged the "not yet enabled" message as misleading; #57's whole purpose is to replace it.

```tsx
import { useQuery } from "@tanstack/react-query";
import { usage as usageApi } from "@distensor/api-client";

import { formatBytes, formatDuration, formatFlops } from "../lib/format";

export default function EarningsRoute() {
  const q = useQuery({
    queryKey: ["usage", "provider"],
    queryFn: () => usageApi.forProvider(),
  });

  return (
    <>
      <h1>Compute Contribution</h1>

      <div className="cards">
        <div className="card metric">
          <div className="label">Compute delivered</div>
          <div className="value">{q.data ? formatFlops(q.data.total_flops) : "—"}</div>
        </div>
        <div className="card metric">
          <div className="label">Time online</div>
          <div className="value">
            {q.data ? formatDuration(q.data.total_duration_seconds) : "—"}
          </div>
        </div>
        <div className="card metric">
          <div className="label">Steps completed</div>
          <div className="value">
            {q.data?.total_steps.toLocaleString() ?? "—"}
          </div>
        </div>
        <div className="card metric">
          <div className="label">Data transferred</div>
          <div className="value">
            {q.data ? formatBytes(q.data.total_bytes_transferred) : "—"}
          </div>
        </div>
        <div className="card metric">
          <div className="label">Runs supported</div>
          <div className="value">{q.data?.run_count ?? "—"}</div>
        </div>
      </div>
    </>
  );
}
```

If the route name "Earnings" appears in the router config or nav labels, rename it to "Contribution" or keep the filename but change the display label. Search: `grep -rn "Earnings" ui/apps/console/src/` — update nav entries to match the new `<h1>`.

- [ ] **Step 2: Commit**

```bash
git add ui/apps/console/src/routes/earnings.tsx
# plus any nav label update files from the grep above
git commit -m "feat(ui): replace provider earnings placeholder with compute contribution panel"
```

---

### Task 6: Run detail — Compute Consumed card

**Files:**
- Modify: `ui/apps/console/src/routes/runs/detail.tsx`
- Possibly modify: `ui/packages/api-client/src/endpoints/usage.ts` (ensure `usageApi.forRun(id)` exists)

- [ ] **Step 1: Confirm a run-usage endpoint exists in the api client**

`grep -n "forRun\|/usage/run" ui/packages/api-client/src/endpoints/usage.ts`. If absent, add one:

```ts
forRun: (runId: string) => request<UsageSummaryResponse>(`/usage/run/${runId}`),
```

matching the same style as `forProvider`.

- [ ] **Step 2: Add the card to run detail**

In `runs/detail.tsx`, find where the other run-detail metric cards render. Add a `useQuery` for `usage` and a card:

```tsx
const usageQ = useQuery({
  queryKey: ["usage", "run", runId],
  queryFn: () => usageApi.forRun(runId),
  refetchInterval: 5000,  // live update during training
});

// ...in the cards grid:
<div className="card metric">
  <div className="label">Compute consumed</div>
  <div className="value">{usageQ.data ? formatFlops(usageQ.data.total_flops) : "—"}</div>
</div>
```

Import `formatFlops` and `usage as usageApi`. Keep the card near the step progress card for context.

- [ ] **Step 3: Manual smoke**

```
cd ui && pnpm install && pnpm --filter console dev
```

Open `http://localhost:5173`, log in with a seeded trainer key, open a run that has STEP_COMPLETED ledger rows with `flops`, verify the Compute Consumed card shows a non-zero number. If no such run exists in your dev DB, follow Plan #56 Task 8 Steps 2-3 to create one.

Note in the commit message if manual smoke was skipped because dev data isn't available.

- [ ] **Step 4: Commit**

```bash
git add ui/apps/console/src/routes/runs/detail.tsx ui/packages/api-client/src/endpoints/usage.ts
git commit -m "feat(ui): compute consumed card on run detail page"
```

---

### Task 7: Wire-up doc snippet

**Files:**
- Modify: `docs/architecture/control-plane/cloud.rst` (the "Training progress reporting" section added in #56)

- [ ] **Step 1: Update the example**

The example in cloud.rst currently mentions `flops_per_step=...` as a placeholder. Replace with the real helper:

```rst
.. code-block:: python

   import os, distensor as ds
   from distensor.training import (
       CloudProgressCallback,
       Trainer,
       flops_per_step,
   )

   ds.init(mode="cloud", api_key=os.environ["DISTENSOR_API_KEY"])
   trainer = Trainer(model=model, ...)
   trainer.register_callback(
       CloudProgressCallback(
           run_id=run.id,
           flops_per_step=flops_per_step(model, batch_size=BATCH),
       )
   )
```

- [ ] **Step 2: Rebuild docs**

```
make docs-build
```

Expected: no Sphinx warnings.

- [ ] **Step 3: Commit**

```bash
git add docs/architecture/control-plane/cloud.rst
git commit -m "docs(arch): use flops_per_step helper in cloud example"
```

---

### Task 8: Final lint + tests + PR

- [ ] **Step 1: Lint**

```
make lint && make format
```

Commit any formatter changes.

- [ ] **Step 2: Full cloud + training tests**

```
uv run pytest tests/cloud/ tests/training/ -v
```

Expected: all green.

- [ ] **Step 3: Frontend typecheck / build (if configured)**

```
cd ui && pnpm --filter console build
```

Expected: no TS errors. If the build fails because `@distensor/api-client` needs rebuilding, add a `pnpm --filter @distensor/api-client build` step first.

- [ ] **Step 4: Push & open PR**

```bash
git push -u origin feat/flops-tracking
gh pr create --base feat/step-completed-ledger --head feat/flops-tracking \
  --title "feat: FLOPs tracking for trainers and providers (closes #57)" \
  --body "Stacked on #62. Rebase onto develop once that merges."
```

Stacked base is `feat/step-completed-ledger` because the ledger column this PR aggregates is on that branch. When #62 merges to develop, rebase this branch onto develop and retarget the PR.

---

## Self-Review

- ✅ All four #57 deliverables covered: FLOPs column wiring (done in #56), aggregation in both /usage endpoints, trainer helper, UI (earnings + run detail).
- ✅ No placeholder "TODO" strings in the plan.
- ✅ Signature consistency: `flops_per_step(model, batch_size, *, include_backward=True)` used in both the test and the implementation.
- ⚠️ Run-level storage on `Run.metadata_` intentionally skipped — trainer passes `flops_per_step` directly to the callback. If a future task needs it queryable server-side, that's a new issue.
- ⚠️ Docs/help text on the ADR does not change; ADR 0009 scope is unaffected.
