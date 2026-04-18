# Implement real GetDiagnostics via worker fan-out

**Priority:** Medium
**Component:** `distensor/hub/services/training.py`, `distensor/node/services/compute.py`, `distensor/proto/`
**Labels:** `feature`, `observability`, `proto`

## Problem

`TrainingService.GetDiagnostics` (`distensor/hub/services/training.py`)
previously returned hardcoded 1 GB allocated / 2 GB reserved / 1.5 GB
peak with a fixed `by_category` dict on every call, regardless of the
real worker state. Track C flipped it to `raise NotImplementedError`
(audit item #12 in `plan/thoughts/claimed_vs_wired_audit.md`) so callers
can no longer read fake numbers, but the real capability — aggregated
per-worker memory / compute stats — is still missing.

## Context

The pieces already exist in the codebase but aren't connected:

- **Backends have real memory probes.** `ComputeBackend.memory_stats()`
  (`distensor/node/compute/base.py:64`) returns
  `{"allocated": int, "available": int, "reserved": int}` per backend.
  CUDA, MPS, and CPU backends implement it; MLX may need a capability
  probe.
- **Proto types already exist.** `distensor/proto/training.proto:100-171`
  defines `DiagnosticsRequest`, `Diagnostics`, `MemoryInfo`,
  `GradientInfo`, `ActivationInfo`, `WeightInfo`, `OptimizerStateInfo`.
  The hub-side `DiagnosticsRequest` carries `job_id` and include flags.
- **What's missing:** a worker-side RPC that returns a
  `WorkerDiagnostics`, a hub-side fan-out that collects per-worker
  snapshots, and aggregation logic that composes them into the
  hub-level `Diagnostics` response.

`TrainingJobState` (`distensor/hub/services/training.py:52-106`) does
not track memory/compute — it only keeps loss/grad_norm history. Memory
and compute must come from the workers at query time.

## Requirements

### Phase 1 — proto schema additions

Add to `distensor/proto/services.proto` `WorkerService`:

```proto
rpc GetDiagnostics(WorkerDiagnosticsRequest) returns (WorkerDiagnosticsResponse);
```

Add to `distensor/proto/training.proto` (or a new `worker.proto`
section):

```proto
message WorkerDiagnosticsRequest {
  VersionHeader version = 1;
  string job_id = 2;            // empty = worker-wide, no per-job slice
  bool include_gradients = 3;
  bool include_activations = 4;
  bool include_weights = 5;
  bool include_optimizer_state = 6;
  repeated string layer_patterns = 7;
}

message WorkerDiagnosticsResponse {
  VersionHeader version = 1;
  string worker_id = 2;
  string backend_type = 3;      // "cuda" | "mps" | "cpu" | "mlx"
  MemoryInfo memory = 4;
  repeated GradientInfo gradients = 5;
  repeated ActivationInfo activations = 6;
  repeated WeightInfo weights = 7;
  OptimizerStateInfo optimizer_state = 8;
  int64 timestamp_ms = 9;
}
```

Regenerate via `make proto`.

### Phase 2 — worker-side handler

In `distensor/node/services/compute.py` (`ComputeServiceImpl`), add
`GetDiagnostics`:

- Build `MemoryInfo` from `self._backend.memory_stats()` — map
  `"allocated" → allocated_bytes`, `"reserved" → reserved_bytes`.
  `peak_allocated_bytes` requires per-backend extension (CUDA has it
  natively via `torch.cuda.max_memory_allocated`; MPS approximates; CPU
  can use `resource.getrusage(...).ru_maxrss`).
- `by_category` should break out `weights`, `activations`, `gradients`
  by introspecting the loaded `ModelShard` when present, otherwise
  return the single-bucket totals.
- Populate `worker_id` + `backend_type` from the worker's own config.
- If `request.include_gradients` / `include_weights` etc. are set,
  attach the corresponding layer-level info (this is lower-priority;
  ship memory-only first and flag the rest as follow-ups).

### Phase 3 — hub-side fan-out

Rewrite `TrainingServiceImpl.GetDiagnostics` in
`distensor/hub/services/training.py`:

- Resolve `job_id` → participating worker set via `JobRegistry`
  (`job.assigned_nodes` already exists).
- Raise `JobNotFoundError` (new in `distensor/core/exceptions.py`, or
  reuse an existing one) if the job is absent — do not return zeroed
  memory as the previous stub did.
- Fan-out in parallel (thread pool or async) to each worker's
  `WorkerService.GetDiagnostics` RPC with a sensible per-worker timeout
  (e.g. 5 s).
- Aggregate strategy: sum `allocated_bytes` / `reserved_bytes` across
  workers; report `peak_allocated_bytes` as the max (largest single
  worker's peak). Return the first-worker or merged `by_category` dict.
- Fail fast on any worker RPC failure — raise with the worker id in the
  message. Do **not** silently skip slow/dead workers; partial
  diagnostics are worse than no diagnostics.

### Phase 4 — wiring and tests

- Replace the `NotImplementedError` contract test in
  `tests/hub/services/test_training_service.py::test_get_diagnostics_raises`
  with a real behavior test once the fan-out is wired. The raise
  contract lock is removed only when real behavior replaces it.
- Add `tests/node/test_compute_diagnostics.py` — construct a
  `ComputeServiceImpl` with a fake backend, call `GetDiagnostics`,
  assert the `MemoryInfo` matches the backend's `memory_stats()`
  output.
- Add `tests/hub/services/test_training_service_diagnostics.py`
  integration test — fan-out hub handler with stubbed
  `WorkerClient.get_diagnostics` returning distinct per-worker data;
  assert the hub aggregates `allocated_bytes` as sum and
  `peak_allocated_bytes` as max.

## Acceptance criteria

- [ ] `WorkerService.GetDiagnostics` RPC defined in proto, regenerated,
      round-trips through `distensor.comm.converters`.
- [ ] `ComputeServiceImpl.GetDiagnostics` returns real backend memory
      for CUDA and CPU; MPS returns best-effort with a capability flag
      on the response.
- [ ] Hub `TrainingServiceImpl.GetDiagnostics` fan-outs to participating
      workers, aggregates, returns real numbers.
- [ ] Raises `JobNotFoundError` if `job_id` has no registered workers.
- [ ] Raises on any per-worker RPC failure (no silent partials).
- [ ] Two workers on the sandbox-cloud `dp_only` scenario return
      different memory values (not the constants).
- [ ] Contract test replaced with behavior test (memory values assert
      on the real fan-out path).

## Files to touch

- `distensor/proto/services.proto` — add `WorkerService.GetDiagnostics`
- `distensor/proto/training.proto` — add `WorkerDiagnosticsRequest/Response`
- `distensor/comm/converters.py` — if domain-type converters are needed
- `distensor/node/services/compute.py` — `GetDiagnostics` handler
- `distensor/node/compute/cuda.py` / `mps.py` / `cpu.py` — `peak_allocated` probe
- `distensor/hub/services/training.py` — real `GetDiagnostics` with fan-out
- `distensor/core/exceptions.py` — `JobNotFoundError` (new)
- `tests/hub/services/test_training_service.py` — replace raise contract with behavior test
- `tests/hub/services/test_training_service_diagnostics.py` — new
- `tests/node/test_compute_diagnostics.py` — new

## Follow-ups (out of scope for this ticket)

- Gradient / activation / weight info in `DiagnosticsRequest.include_*`
  — requires hooks into the optimizer and scheduler; ship memory-only
  first.
- Caching: hub-side TTL cache (10–30 s) on aggregated diagnostics so a
  dashboard polling every second doesn't fan out every poll.
- MLX backend `peak_allocated_bytes` — may require MLX SDK extension;
  fall back to `memory_allocated()` with a capability flag and
  document the gap.

## References

- Audit item: `plan/thoughts/claimed_vs_wired_audit.md` §19 ~~(wait, §12)~~ item #12.
- Current raise: `distensor/hub/services/training.py:213-228`.
- Backend capability probe: `distensor/node/compute/base.py:64-74`.
- Proto surface: `distensor/proto/training.proto:100-171`.
- Worker RPC registry: `distensor/proto/services.proto:210-236`.
