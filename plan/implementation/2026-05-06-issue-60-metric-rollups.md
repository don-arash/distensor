# Plan — Issue #60: Daily metric rollups + longer retention windows

## Goal

Persist daily aggregates for worker metrics and run-level training stats so:
- `/workers/{id}/metrics?window=7d|30d` serves from a small rollup table instead of an empty Redis list.
- `/usage/provider` over 30 days reads pre-aggregated rows + short-TTL cache instead of scanning raw `ledger_events`.

## Schema

Two new tables, both with composite primary key `(entity_id, date)` so daily UPSERT is a single row per entity per day.

### `metric_rollups_daily`
```
worker_id     UUID  FK workers.id   PK
date          DATE                  PK
avg_gpu_util  FLOAT       (0..1)
avg_cpu_util  FLOAT       (0..1)
avg_mem_util  FLOAT       (0..1)
uptime_seconds        INT  (sum of heartbeat-interval × point_count)
steps_completed       INT  (sum from ledger_events STEP_COMPLETED for this worker on this day)
flops                 BIGINT
bytes_transferred     BIGINT
sample_count          INT  (number of metric points folded in; used for sanity)
updated_at            TIMESTAMPTZ
```

### `run_rollups_daily`
```
run_id          UUID  FK runs.id   PK
date            DATE                PK
steps           INT      (count of STEP_COMPLETED events on this day)
flops           BIGINT   (sum of flops field across day's events)
avg_loss        FLOAT    (mean of metadata.loss across day's STEP_COMPLETED events)
active_workers  INT      (distinct worker_id count across day)
updated_at      TIMESTAMPTZ
```

Indexes on `(date)` for both, plus per-entity is implicit in PK.

## Service: `RollupService` (`distensor/cloud/services/rollup.py`)

Three methods, all idempotent (UPSERT-replace):

1. `rollup_runs(date: date) -> int` — for every run with ledger_events on `date`, compute steps/flops/avg_loss/active_workers and UPSERT.
2. `rollup_workers(date: date, redis: RedisClient) -> int` — for every active worker, read its Redis metric list, filter points to `date`, compute averages + sample_count + uptime estimate (sample_count × heartbeat_interval). Also pull steps/flops/bytes from ledger_events scoped to that worker on that day. UPSERT.
3. `run_periodic(redis)` — one tick: run both for today and (in the first hour after midnight UTC) yesterday.

Both UPSERTs use `INSERT ... ON CONFLICT (run_id|worker_id, date) DO UPDATE SET ...` (Postgres) or `INSERT OR REPLACE` (SQLite tests).

## Background loop

Wired into `distensor/cloud/api/main.py::lifespan`:
- Spawn `asyncio.create_task(_rollup_loop())`.
- Every hour: call `RollupService.run_periodic`.
- Cancel on shutdown.

No new dependency (no APScheduler) — the loop is ~30 lines of asyncio.

## Endpoint changes

### `GET /workers/{node_id}/metrics?window=1h|24h|7d|30d`
- `window=1h` (default): existing Redis path, unchanged.
- `window=24h|7d|30d`: query `metric_rollups_daily` for the worker over the last N days, return `WorkerMetricsPoint`-shaped rows (one per day). Schema gains a `granularity: "live"|"daily"` discriminator.

### `GET /usage/provider`
- Re-implement on top of `run_rollups_daily` joined with `allocations` (to scope a run to a provider's workers) — or summed across `metric_rollups_daily.{steps_completed,flops,bytes_transferred}` for that provider's workers, which is simpler and equivalent for provider-side accounting.
- Wrap in a 60s Redis cache keyed by `(provider_id, start, end)`.

## Migration

`distensor/cloud/db/migrations/versions/20260506_000001_add_daily_rollups.py`:
- Create both tables, indexes.
- `down_revision = "20260421_000001"`.
- Down: drop both.

## Tests

- `tests/cloud/services/test_rollup_service.py`
  - Seeds users/runs/workers/ledger events for two days.
  - Asserts `rollup_runs` produces correct steps/flops/avg_loss/active_workers.
  - Re-runs and asserts row-equal idempotency.
- `tests/cloud/api/test_workers_metrics_window.py`
  - With seeded daily rollups, `?window=7d` returns ≤7 daily points; `granularity=="daily"`.
- `tests/cloud/api/test_provider_usage_rollup.py`
  - Seeds rollups; asserts /usage/provider returns rollup-derived totals.
  - Second call hits cache (verify by mutating DB after first call and checking second call still returns first value).

## Out of scope

- Hourly rollups (issue says either 168 hourly OR 7 daily; we ship daily).
- UI changes to consume `window` param.
- Backfill of rollups from historical Redis (we have no history; rollups start populating from PR-merge time onward).
