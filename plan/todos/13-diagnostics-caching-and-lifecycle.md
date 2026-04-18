# Diagnostics: hub-side TTL cache + ClientManager lifecycle

**Priority:** Medium
**Component:** `distensor/hub/services/training.py`, `distensor/comm/grpc_client.py`
**Labels:** `performance`, `observability`, `resource-leak`

## Problem

Todo #12 (`12-real-get-diagnostics.md`) wired real worker fan-out for
`TrainingService.GetDiagnostics`. Two known gaps remained out of scope
for that ticket and must ship together, because fixing either one in
isolation is unsafe:

1. **Channel leak on every call.** The default factory
   (`TrainingServiceImpl._default_worker_client_factory`,
   `distensor/hub/services/training.py`) builds a fresh `ClientManager`
   (and hence a fresh gRPC channel) per worker per call, and never
   closes it. A dashboard polling `GetDiagnostics` every second against
   an 8-worker job opens ~8 channels/s that only clean up when Python
   garbage-collects them. Left long enough this exhausts file
   descriptors on the hub process.

2. **No caching.** Every call fans out to every worker, even if the
   previous call was 200 ms ago. A 5-second poll on a 32-worker job
   produces 32 gRPC round-trips per second, each hitting worker-side
   `backend.memory_stats()` (itself a `torch.cuda.*` call that
   synchronizes the stream on CUDA). Under load this contends with
   real training.

The #12 ticket's "Follow-ups" section calls out the TTL cache idea; in
practice the cache is what makes the lifecycle problem go away (a
cache hit short-circuits channel creation entirely), so they should
land in the same change.

## Context

Current state after todo #12:

- `TrainingServiceImpl.__init__` accepts a
  `worker_client_factory: Callable[[str], WorkerClient] | None = None`
  that defaults to `_default_worker_client_factory`.
  (`distensor/hub/services/training.py`).
- `_default_worker_client_factory` calls
  `ClientManager(ClientConfig(endpoint=node.endpoint, …))` per
  invocation. The returned `.worker` property does not own the
  channel lifetime — closing must go through the `ClientManager`.
- The aggregator `_aggregate_diagnostics` returns a `Diagnostics` proto
  with only `memory` populated. Any cached value can be returned
  verbatim.

## Requirements

### Phase 1 — channel reuse per worker

Replace the per-call `ClientManager` with a hub-owned pool keyed on
`node_id`:

- Add a `_WorkerChannelPool` (or reuse an existing comm utility) inside
  `distensor/hub/services/training.py` or, preferably, in
  `distensor/comm/grpc_client.py` so other hub services can reuse it.
- Pool semantics:
  - Lazy `ClientManager` creation on first lookup for a `node_id`.
  - Invalidate + close the cached manager when the worker's endpoint
    changes (re-registration → new host:port) or when the worker is
    pruned from `NodeRegistry`. Hook into the existing prune path.
  - Idle-close: drop entries that haven't been used in N minutes
    (default 5) to avoid pinning dead worker entries.
  - Explicit `close_all()` called from hub shutdown.
- `_default_worker_client_factory` becomes a thin wrapper around
  `pool.get(node_id).worker`.

### Phase 2 — hub-side TTL cache

Add a short-lived cache for aggregated `Diagnostics`:

- Key: `(job_id, include_gradients, include_activations, include_weights,
  include_optimizer_state, tuple(sorted(layer_patterns)))`. The
  include-flags and patterns change the payload, so the cache must key
  on them.
- Value: the aggregated `Diagnostics` proto (or the raw per-worker
  responses if a dashboard later wants per-worker breakdowns).
- TTL: configurable, default 2 s (short enough that a 1 Hz poll still
  sees fresh data every other tick; long enough to kill thundering
  herds from multiple console tabs).
- On cache hit: return the cached `Diagnostics` unchanged — do not
  round-trip to workers.
- On cache miss: run the existing fan-out, populate the cache under
  a lock.
- Invalidate the entire cache on job state transition (RUNNING →
  anything else). A finished or cancelled job should not serve stale
  memory numbers.

### Phase 3 — observability

- Emit a counter `distensor_diagnostics_cache_hits_total` and
  `distensor_diagnostics_cache_misses_total` via the existing
  `distensor.cloud.observability` metrics surface. A dashboard running
  at 99 %+ hit rate proves the cache is working; a hit rate near 0 %
  means TTL is mis-tuned.
- Log (INFO) channel pool high-water mark on shutdown so ops can tell
  whether the pool is sized correctly.

## Acceptance criteria

- [ ] Repeated `GetDiagnostics` calls for the same `job_id` within TTL
      produce exactly **one** fan-out (verified by asserting
      `worker_client_factory` call count).
- [ ] After TTL expires, the next call re-fans out.
- [ ] Different `include_*` flag sets produce separate cache entries.
- [ ] Channel pool returns the **same** `WorkerClient` instance for
      successive calls to the same `node_id` (object identity check).
- [ ] When a node's endpoint changes (re-registration), the pool
      returns a client on the new endpoint, and the old
      `ClientManager` has `close()` called.
- [ ] `hub.shutdown()` (or equivalent) calls `close_all()` so no
      channels outlive the hub process.
- [ ] `lsof` on a live hub shows channel count bounded by
      `len(active_workers)`, not `N_calls × N_workers`.
- [ ] Cache metrics increment correctly under unit test.

## Files to touch

- `distensor/comm/grpc_client.py` — add channel pool (or companion
  helper) that multiple hub services can share.
- `distensor/hub/services/training.py` — replace
  `_default_worker_client_factory` + wrap fan-out in the TTL cache.
- `distensor/hub/server.py` — call `close_all()` on shutdown.
- `distensor/cloud/observability/metrics.py` (or equivalent) — add
  hit/miss counters.
- `tests/hub/services/test_training_service_diagnostics.py` — add
  cache-hit / cache-miss / flag-keying / invalidation tests (the
  existing fan-out tests must continue to pass unchanged because they
  use the injected factory which bypasses the pool).
- `tests/comm/test_channel_pool.py` — new, exercises the pool on its
  own.

## Out of scope

- Pushing memory numbers over the hub's `StreamMetrics` RPC — that's a
  different workstream (streaming telemetry, not polled diagnostics).
- Per-worker diagnostics caching on the worker side. Memory stats are
  cheap on CPU/MPS; the expensive op is the gRPC round-trip, which
  only the hub-side cache short-circuits.

## References

- Origin: follow-up surfaced during code review of todo #12
  (see `plan/todos/12-real-get-diagnostics.md` "Follow-ups" section,
  items 2 and 3).
- Current leaky factory:
  `distensor/hub/services/training.py:_default_worker_client_factory`.
- ClientManager lifecycle contract:
  `distensor/comm/grpc_client.py` (`ClientManager.close`).
