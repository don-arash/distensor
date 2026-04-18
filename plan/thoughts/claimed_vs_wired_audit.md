# Claimed vs wired — full audit (2026-04-09, follow-up 2026-04-17)

Systematic check of features CLAUDE.md or docs claim as existing, compared to
what the code actually implements. Checkpoint streaming is covered separately in
`checkpoint_streaming_gap.md`.

The original 2026-04-09 audit looked for **declared features that aren't
wired**. The 2026-04-17 follow-up below looks for the inverse problem — **code
that appears wired but silently no-ops or returns fake values**. The two
classes of stub require different remediations.

---

## 2026-04-17 follow-up — silent stub audit

Driven by an end-to-end stub triage of the training critical path
(`training/`, `sync/`, `primitives/`, `optim/`, `nn/`, `node/`, `checkpoint/`)
plus the cloud/hub touchpoints that sit on that path. Eight parallel
investigations verified findings against source. Methodology: hunt for
`pass`-only bodies, `NotImplementedError`, `TODO/FIXME/HACK`, `mock|fake|stub|
placeholder|simulat|noop` in non-test code, empty `except: pass`, and handlers
that accept work but no-op.

### Corrections to the 2026-04-09 "VERIFIED WIRED" list

The following entries were **wrong** as of 2026-04-09 and remain wrong today
unless fixed:

- ~~**Cloud API services (Auth, Run, Allocation, Accounting, Telemetry) — no
  stubs found**~~ — `cloud/services/allocation.py:196-198` hardcodes
  `tp_rank=0, pp_rank=0` for every worker; only `dp_rank` varies. Multi-D
  parallelism is unallocatable through the cloud path. See item 14 below.
- ~~**MeteringInterceptor — real implementation tied to AccountingService**~~ —
  `cloud/grpc/interceptor.py:424-434` debug-logs intent to record usage but
  never persists; `AccountingService.record_usage()` is not called from the
  interceptor's per-RPC hook. See item 19.

### CRITICAL silent stubs (confirmed against source)

#### 11. Hub `CheckpointService.SaveCheckpoint` returns fake response ✅ LANDED

`distensor/hub/services/checkpoint.py:146-159` hardcoded
`checksum="sha256:mock"`, `save_duration=Duration(seconds=1)`, and
`size_bytes=0`. Handler was **dead code in the real training flow** —
`DistributedCheckpointer.save_distributed()` calls worker-side
`ComputeService.SaveCheckpointShard` which already computes real
SHA-256. **Resolution (Track A, commit `65cb94e`):** all four hub
CheckpointService RPCs (`SaveCheckpoint`, `LoadCheckpoint`,
`ListCheckpoints`, `DeleteCheckpoint`) now raise `NotImplementedError`
pointing at `DistributedCheckpointer`. Unused `CheckpointRegistry` /
`CheckpointRecord` classes deleted. Contract tests in
`tests/hub/services/test_checkpoint_service.py` lock the raise.

#### 12. Hub `TrainingService.GetDiagnostics` returns hardcoded memory ✅ LANDED

`distensor/hub/services/training.py:289-299` previously returned constant 1
GB / 2 GB / 1.5 GB. **Track C stubbed it loud** (raise
`NotImplementedError`), then **commit `4d2f179`** landed the real fan-out:
new `ComputeService.GetDiagnostics` proto RPC, worker-side handler wiring
`ComputeBackend.memory_stats()`, hub-side parallel fan-out with aggregation
(sum allocated/reserved, max peak), `JobNotFoundError` when no job state,
fail-fast on any worker RPC failure. Contract test replaced with a
behavior test in `tests/hub/services/test_training_service_diagnostics.py`.
Follow-up tracked in `plan/todos/13-diagnostics-caching-and-lifecycle.md`
(channel pool + TTL cache for 1 Hz dashboard polling).

#### 13. Hub `TrainingService.ForwardBackward` and `OptimizerStep` are stub rendezvous ✅ LANDED

`distensor/hub/services/training.py:207-270`. The `_pending_results`
rendezvous pattern was **dead code**: `set_pending_result()` had zero
callers in the repo. Real training flows through `PipelineScheduler` +
worker-direct execution; the hub's `ForwardBackward` returned
`LossResult(success=False)` with no `error` field; sibling
`OptimizerStep` silently produced a zero grad-norm when
`state.grad_norms` was empty. **Resolution (Track A, commit `65cb94e`):**
deleted `_pending_results`, the unused `set_pending_result()` setter,
and the threading lock. Both RPC bodies replaced with
`NotImplementedError` pointing at `PipelineScheduler`. Contract tests
in `tests/hub/services/test_training_service.py`.

#### 14. Three disagreeing rank-assignment formulas across cloud/hub/worker ✅ LANDED

Original claim: three divergent formulas. On verification the hub formula
(`hub/registry/topology.py:244-257`, DP outer / PP / TP / SP inner) and the
worker formula (`sync/groups.py:259-261`, row-major TP fastest) produce
**mathematically identical mappings** — they were two implementations of
the same function. Only `cloud/services/allocation.py:196-198` actually
diverged (hardcoded `tp_rank=0, pp_rank=0`).

**Resolution (ADR-0007):** Single source of truth in
`distensor/core/topology.py` (`decompose_rank` / `compose_rank`). All three
callers delegate to it. Added `InvalidTopologyError` +
`AllocationConstraints` / `AllocationRequest` dp/tp/pp fields +
deterministic worker sort by `(region, gpu_type, node_id)` +
`dp*tp*pp == worker_count` validation. Cross-caller equivalence test in
`tests/core/test_topology.py::CrossCallerEquivalenceTest` locks the
contract so a future re-open-coding of the formula fails loudly.
Follow-up: end-to-end `sp_rank` support on the worker side (`WorkerTopology`
still drops SP), tracked separately.

#### 15. `DistributedModel.forward_backward` returns `loss=0.0` on meta device ✅ LANDED

`distensor/nn/distributed_model.py:284-290`. Track B.2: fail-fast raise
`InvalidStateError` on meta `forward_backward`; narrowed the bare except
around `analyze_model` to specific exception classes. Follow-up also
landed: `trace_model` is now executed on meta (FX symbolic trace is a
shape/dtype pass, works fine on meta; was previously skipped so
structurally-broken meta models passed validation silently). Regression
test `test_meta_model_untraceable_raises` locks the contract.

### HIGH silent stubs

#### 16. `DistributedOptimizer` silently disables DP gradient sync ✅ LANDED

`distensor/optim/distributed.py:285-298`. DP>1 without a `dp_context`
used to log a single `info` line and skip AllReduce forever — every
rank stepped on its own gradients. **Resolution (Track B.1, commit
`0056161`):** `DistributedOptimizer.__init__` raises
`ConfigurationError` when `data_parallel > 1` and `dp_context is None`.
`_get_dp_context` simplified to a precondition-asserted invariant;
dead `_warned_dp_no_context` flag removed. ~9 existing tests updated
(6 switched to `dp=1` where DP was incidental; 2 kept their DP
assertions with a single-participant fake `CollectiveContext`; 1 new
RED test locks the raise).

#### 17. `CommBackend.dp_allgather` / `dp_reducescatter` are unimplemented public API ✅ LANDED

`distensor/sync/comm_backend.py:546-549, 584-587` raised
`NotImplementedError` with a redirect to `ring_allgather` /
`ring_reducescatter`. Both methods had **zero callers** — ZeRO-3 calls
the ring functions directly with P2P callbacks, which doesn't fit
`CommBackend`'s internal-connection model. **Resolution (Track A,
commit `65cb94e`):** both stub methods deleted; class docstring
unchanged (already correctly scoped to TP/DP AllReduce).
`SyncEventType.DP_ALLGATHER` telemetry enum preserved (unrelated to
the deleted methods).

### MEDIUM silent stubs (confirmed)

#### 18. `HybridNodeRegistry` Postgres-write fallback is silent ✅ LANDED

`distensor/cloud/registry/hybrid.py:174-176`. Worker registration wrote to
Redis first, attempted Postgres, and on `SQLAlchemyError` logged a
`warning` and returned — leaving Redis with the record and Postgres
without. `AllocationService` queries Postgres and therefore saw no
workers. **Resolution:** on any `SQLAlchemyError` from the Postgres
write, the Redis entry is now best-effort deleted (rolling back the hot
path) and the exception propagates. Registration now either succeeds on
both stores or raises; callers can retry or alert. Contract tests in
`tests/cloud/registry/test_hybrid.py` lock both the rollback path and
the happy path (no spurious rollback on success). Related best-effort
paths (`unregister`, `update_status`) left as-is — `update_status` has
an explicit "do not fail heartbeat path" operational trade-off that is
a separate decision.

#### 19. `MeteringInterceptor` records nothing ✅ STUBBED LOUD

`distensor/cloud/grpc/interceptor.py:424-434` debug-logged intent to record
usage but never invoked `AccountingService.record_usage()`. Caught generic
`Exception`. Also: the interceptor is defined and exported but **never
installed on any gRPC server** in the codebase. **Resolution:**
`_record_usage` now raises `NotImplementedError` pointing at the working
HTTP path (`/api/v1/usage/event`) for explicit training-progress metering.
The interceptor stays as a placeholder for a future product decision —
per-RPC metering needs a `run_id` attribution contract (most
interceptor-visible RPCs like heartbeat/register have no run in scope),
and designing that is out of scope here. Contract test in
`tests/cloud/grpc/test_metering.py` locks the raise so silent
re-enablement is impossible.

#### 20. `MeshService.RequestAllocation` marks workers busy with no durable lease ✅ LANDED (in-memory)

`distensor/hub/services/mesh.py:675`. Worker status set to `"busy"` in
the registry; no allocation lease record was created. If the hub
crashed between marking-busy and the next checkpoint, workers were
orphaned `"busy"` forever. `ReleaseAllocation` without explicit
`allocation_ids` was a no-op warning.

**Rank-decomposition half ✅ LANDED** (commit `0b96aa7`) — fourth
open-coded copy of the rank formula migrated to `decompose_rank`.

**Lease-durability half ✅ LANDED (in-memory).** Introduced
`distensor/hub/registry/mesh_leases.py::MeshLeaseStore` — a
thread-safe in-memory store that tracks `(run_id, allocation_id,
node_id, lease_expires_at)` per active allocation. `MeshServiceImpl`
now:
- acquires a lease atomically with the `status="busy"` flip in
  `RequestAllocation`,
- uses the store for both explicit and run-level `ReleaseAllocation`
  (the run-level path used to warn and drop),
- exposes `expire_stale_leases(now=None) -> int` that flips past-due
  workers back to `"idle"` and drops their leases.
Tests in `tests/hub/test_mesh_leases.py` (store unit tests) and
`tests/hub/test_mesh_lease_expiry.py` (integration: real NodeRegistry
+ MeshServiceImpl, deterministic `now` override).

**Follow-up — cross-restart durability ✅ LANDED.** Added
`MeshLeaseStoreProtocol` (structural type) plus
`RedisMeshLeaseStore` (`distensor/hub/registry/mesh_leases_redis.py`)
with `mesh-lease:` / `mesh-lease-run:` schema, pipelined MULTI/EXEC
writes, SCAN-based reads, and deliberate avoidance of Redis TTL (so
the reaper retains the run/node mapping needed to flip worker status).
Contract tests in `tests/hub/test_mesh_leases_redis.py` mirror the
in-memory tests using a hand-rolled `FakeRedisClient` — no external
`fakeredis` dependency.

**Follow-up — background reaper ✅ LANDED.**
`MeshServiceImpl.start_lease_reaper(interval_seconds)` /
`stop_lease_reaper(join_timeout)` — daemon thread with
cancellable `Event.wait` sleep, catches any sweep exception so a
transient Redis/registry blip doesn't kill the thread. Tests cover
idempotent start/stop, real periodic sweep (bounded busy-wait), and
survival across transient failures.

**Hub server wiring ✅ LANDED.** (a) resolved in commit `97ed043` —
`MeshServiceImpl.__init__` now auto-selects `RedisMeshLeaseStore` when
a `redis` client is present; the hub already passes `redis=...`. (b)
`distensor/hub/server.py` captures the `MeshServiceImpl` instance,
calls `start_lease_reaper` after `server.start()` at a cadence tied
to `node_timeout_seconds / 2` (same rhythm as the node-pruning loop),
and calls `stop_lease_reaper` in the `stop()` teardown before
`server.stop()`. Wrapped in `contextlib.suppress(AttributeError)` to
tolerate partial-construction shutdown paths in tests.

#### 21. ZeRO-3 optimizer step silently skips when uninitialized ✅ LANDED

`distensor/optim/zero3.py:312-338`. `optimizer_step()` returned `0.0`
if `self.optimizer is None or self.local_flat_params is None` — a
user forgetting `create_optimizer()` got a quiet no-op param update,
step_count incrementing with no actual step. **Resolution (Track B.3,
commit `aeadfb9`):** raises `InvalidStateError` with a message naming
`create_optimizer` as the missing call. Production flow in
`node/shard.py` always calls `create_optimizer` immediately after
handle construction, so zero regression risk. Regression test
`test_optimizer_step_without_create_optimizer_raises`.

#### 22. `QuantizationCompressor.reset_state()` is `pass` ✅ LANDED

`distensor/primitives/compression.py:263-264`. On inspection the quantizer
is genuinely stateless — each `compress()` derives scale and zero-point
from the current input alone, no error-feedback buffer. The empty override
was therefore accurate but visually indistinguishable from a silent stub.
**Resolution:** removed the redundant override (inherits the base class
no-op), documented statelessness in the class docstring with a forward
pointer to re-override if state is ever added, and added two regression
tests: `test_stateless_across_calls` asserts byte-identical output across
interleaved compressions, `test_reset_state_is_a_safe_noop` locks the
callable-without-raise contract. If someone adds a running quantization
error buffer without overriding `reset_state`, the first test fails.

### LOW (cleanup, not correctness)

- ✅ LANDED (Track A, `65cb94e`): `distensor/sync/pp_transfer.py:486-487`
  — `_get_or_create_connection` (always returned `None`) and the
  `_connections` dict it used deleted. Legacy `p2p_manager` field
  retained because `SyncCoordinator` still passes it.
- ✅ LANDED (Track A, `65cb94e`): `distensor/node/services/p2p.py:277`
  — misleading comment rewritten; transport is transport-only and ring
  reduction happens in `sync/ring_allreduce.py`.
- ✅ LANDED: `distensor/checkpoint/distributed.py:179, 201` —
  `save_local()` no longer writes a `PPxTP` grid of empty-dict shards
  for non-`(0,0)` cells. Collapsed to exactly one model shard + one
  optimizer shard at the canonical `(0, 0)` coordinates (local mode
  is by definition single-process single-shard). Load-side
  `_load_shards` uses `dict.update` so it works with any shard count;
  the new regression test
  `CheckpointFileStructureTest::test_save_local_produces_single_shard_not_a_grid`
  pins the contract.

### Cross-cutting: why tests didn't catch any of this

The gRPC service layer **has zero unit tests**. `tests/hub/` contains 2 files
(`test_planner.py`, `test_topology.py`) — no `test_checkpoint_service.py`,
no `test_training_service.py`, no `test_mesh_service.py`. `tests/cloud/`
**does not exist**. Sandbox scenarios assert *shape* (manifest parses, files
exist, training runs) not *values* (checksum matches `sha256sum` of bytes,
loss decreases, ranks are distinct). All scenarios that exercise allocation
use DP-only, hiding the hardcoded `tp_rank=0, pp_rank=0`. Proto schema
allows `success=False` with empty `error` — no invariant check.

Guardrails to add alongside the fixes (partial Track C landed):

- **Landed:** `scripts/check_no_stubs.sh` runs in `make -f Makefile.ci
  ci-lint`. Rules: fake-word checksum literals (rule 1), hardcoded
  GB-scale byte constants in service handlers (rule 2). Add a rule when
  a new stub shape is worth permanently banning.
- **Landed:** `tests/hub/services/` scaffolded with contract tests
  (`test_checkpoint_service.py`, `test_training_service.py`) that lock
  every Track A / Track C `NotImplementedError` contract. When a hub
  handler is reimplemented for real, the contract test must be
  superseded with a real behavior test in the same file.
- ✅ LANDED: `tests/cloud/services/` scaffolded with a SQLite-backed
  AllocationService test slice (commit `07c5ff1`). `conftest.py`
  registers SQLAlchemy `@compiles` hooks rendering Postgres `UUID` as
  `CHAR(36)` and `JSONB` as `JSON` for the `sqlite` dialect only —
  production DDL unaffected, no testcontainers dep. 10 behavior tests
  cover happy paths (DP=1, DP=2 TP=2 PP=2 rank triples match
  `decompose_rank`, deterministic sort gives stable assignment),
  validation (topology-product mismatch, insufficient workers,
  unknown run, busy-worker skipping), and claim→activate→release
  lifecycle. Surfaced + fixed a real production bug:
  `AllocationService._to_allocation_info` called `.status.name` on a
  plain `int` returned by SQLAlchemy (the column is `Integer` backing
  an `IntEnum`) — now coerces to `AllocationStatus(int(...))` before
  `.name`. Every HTTP-API path that re-queries would have hit this.
- ✅ LANDED (mostly): Sandbox scenario hardening. `SandboxOrchestrator.verify_checkpoint`
  now also (a) recomputes SHA-256 on each shard's bytes and fails on
  manifest-vs-disk mismatch, (b) asserts every `(dp_rank, tp_rank,
  stage_id)` triple in the manifest is unique. `dp_tp_pp` scenario
  additionally asserts loss varies across steps (catches a stubbed
  forward/backward that reports the same loss every step). Regression
  tests in `tests/sandbox/test_orchestrator_verify.py` exercise each
  invariant on hand-crafted manifests — no docker required.
  **Remaining:** "`GetDiagnostics` differs across two workers" is
  blocked on item #12 landing the real fan-out; will drop into the
  scenario at that point.
- ✅ LANDED: Proto invariant — AST-based static check in
  `tests/proto/test_response_invariant.py` rejects any
  `return X(success=False)` that lacks an explanatory kwarg
  (`error`/`error_code`/`error_message`/`code`/`message`). Caught two
  latent violations on first run: `P2PAck` fallback branch in
  `node/services/p2p.py` (fixed to populate `error=Error(code=...,
  message=...)`), and the `RevocationResult` accepts `message=` as its
  explanatory field (now allow-listed). A parallel shell-based regex
  rule lives in `scripts/check_no_stubs.sh` for fast grep-time
  feedback; the pytest version gives the structural rigor.

### Recommended order to tackle

1. **Track A — delete the dead stubs** (one PR, lowest risk, clears the
   attack surface): items 11, 13, 17 plus the LOW deletions above. Pure
   subtractive change; no behavior shifts in real code paths.
2. **Track B — fail-fast guards on real code paths**: items 15, 16, 21 —
   each is a single `raise` swap with a small test update.
3. **ADR + item 14** — write
   `docs/architecture/decisions/0007-unified-rank-assignment.md` (next
   number) before changing code. Then unify cloud, hub, and worker on the
   row-major formula. This is the load-bearing fix.
4. **Item 12** — proto change + worker `GetDiagnostics` RPC + hub fan-out.
   Proto change is non-trivial; sequence carefully.
5. **Items 18, 19, 20, 22** — registry consistency, real metering, durable
   lease, quantizer reset. Each is independent.
6. **Track C guardrails** in parallel from day one. Lint rules and the new
   test trees should land **before** any item is declared fixed, so the
   regression net catches any backslide.

Per-item actionable docs should be created under `plan/todos/11-*.md`
through `plan/todos/22-*.md` following the existing
`plan/todos/01-interleaved-1f1b.md` template (Problem / Context /
Requirements / Acceptance criteria / Files to touch / References).

---

## CRITICAL GAPS (claimed core features, not wired)

### 1. Interleaved 1F1B pipeline schedule — NOT WIRED 🔴 STILL OPEN (2026-04-17)

**Claim:** CLAUDE.md lists "Interleaved" as a pipeline schedule. Algorithm
registry in `training/algorithms/pipeline.py:300` registers `"interleaved"`.

**Reality:** `InterleavedCompiler.compile()` (pipeline.py:284-292) raises
`NotImplementedError`:
```
"Interleaved pipeline schedule is not yet implemented; use 'gpipe' or '1f1b'"
```

You can select it in config, but it will blow up at compile time.

### 2. ZeRO-1 and ZeRO-2 — PLANNING ONLY, NO EXECUTION 🟡 PARTIAL (2026-04-17: planning layer still only; no `optim/zero1.py` or `zero2.py`)

**Claim:** CLAUDE.md lists "ZeRO 1/2/3" in `optim`. Algorithm registry
registers `"zero1"` and `"zero2"` in `training/algorithms/optimizer.py:187-188`.

**Reality:** `ZeRO1Strategy` and `ZeRO2Strategy` classes exist and produce
`OptimizerPlan` dataclasses (lines 115-157), but there is **no execution code**.
`distensor/optim/` has `zero3.py` only — no `zero1.py` or `zero2.py`. The
`plan()` method returns metadata (e.g. `state_sharded=True`, `grad_sharded=True`)
but nothing in the worker or trainer consumes ZeRO-1/2 plans. Only ZeRO-3 has an
end-to-end implementation (`optim/zero3.py`, worker integration in
`node/shard.py`).

### 3. Tree AllReduce (and other non-ring collectives) — SIMULATION ONLY 🔴 STILL OPEN (2026-04-17)

**Claim:** CLAUDE.md mentions "Ring, Tree" comm algorithms.
`primitives/allreduce.py:102` defines `TreeAllReduce`, and
`training/algorithms/comm.py:98` defines `TreeAlgorithm`.

**Reality:** `TreeAllReduce.execute()` (allreduce.py:123-147) works only when
`all_tensors` is passed (in-process simulation). Without it, it calls
`_require_simulation()` which raises `NotImplementedError`:
```
"The primitives package supports single-process simulation via all_tensors.
 Real distributed collectives are implemented in distensor.sync using P2P."
```

But `distensor/sync/` only implements **ring** variants (`ring_allreduce.py`,
`ring_allgather.py`, `ring_reducescatter.py`). There is no tree-based P2P
implementation. Tree works for cost estimation and in-process tests only.

### 4. OpenTelemetry tracing ✅ LANDED (2026-04-17)

`distensor/cloud/observability/tracing.py` now implements `init_telemetry()`
with an OTLP exporter, `shutdown_telemetry()`, and auto-instrumentation
hooks for FastAPI (`instrument_fastapi(app)`) and gRPC
(`instrument_grpc_server(server)`). CLAUDE.md's tech-stack claim is now
accurate. Todo file removed.

### 5. Gradient compression — NOT IMPLEMENTED 🔴 STILL OPEN (2026-04-17)

**Claim:** CLAUDE.md says `GradientSynchronizer` supports "bucketing and
compression".

**Reality:** `optim/grad_sync.py` implements bucketing (flat parameter concat for
efficient AllReduce). The word "compression" appears only in `optim/README.md`
(line 393) as a docstring for a hypothetical `SparsificationFilter` class that
does not exist. No quantization, sparsification, or compression code anywhere in
`distensor/optim/`.

---

## PARTIAL (works for toy cases, incomplete for production)

### 6. P2P NAT traversal (STUN/TURN) — IMPLEMENTED BUT NOT INTEGRATED 🟡 PARTIAL (2026-04-17: public-endpoint plumbing landed; sync data plane still uses direct topology endpoints)

**Status:** `comm/p2p.py` has real STUN client code (`query_stun()`,
`_parse_stun_response()`, `STUNResponse`, `connect_with_nat_traversal()`,
`connect_through_relay()`). TURN relay connection is plumbed.

**Gap:** The actual training data plane (`sync/ring_allreduce.py` etc.) uses
direct gRPC P2P endpoints from topology assignment, not the `P2PConnectionManager`
NAT traversal path. NAT traversal exists as standalone plumbing but is not wired
into the training-time P2P flows that would need it on real heterogeneous networks.

### 7. 1F1B pipeline schedule — SIMPLIFIED 🔴 STILL OPEN (2026-04-17: still forward-all-then-backward-all, not interleaved steady-state)

**Status:** `OneFOneBCompiler` in `training/algorithms/pipeline.py` emits a
schedule, and it runs in the sandbox.

**Gap:** As noted in `plan/rework/thought-checkpoints.md:196`, the current 1F1B
is "simplified" — it's a forward-all-then-backward-all loop, not a true
interleaved steady-state with per-stage concurrency and dependency tracking.
Works, but does not achieve the pipeline bubble reduction that 1F1B is supposed
to provide.

### 8. MLX backend — FORWARD ONLY 🔴 STILL OPEN (2026-04-17)

**Status:** `node/compute/mlx_backend.py` exists and is real code. It does
capability advertising (BF16 support, memory tracking), and has a forward
execution path that bridges PyTorch tensors to MLX arrays.

**Gap:** Per the module docstring (lines 25-28): "Forward only. Backward passes
need `mlx.core.grad` (a different API from PyTorch autograd) and are not
implemented." So MLX workers cannot participate in training — only inference.

### 9. Checkpoint resume / fault recovery — LOCAL ONLY 🟡 PARTIAL (2026-04-17: hub stubs raise loud, trainer-side DistributedCheckpointer saves distributed; fault detection + auto-recovery still open)

**Status:** `checkpoint/manager.py` has real `save_checkpoint()` and
`load_checkpoint()` functions. `checkpoint/manifest.py` has a `TrainingState`
dataclass for resume state (step, epoch, LR, data loader state).

**Gap:** This is local single-process checkpointing only. The distributed path
(hub-coordinated multi-worker checkpoint) has stub prepare/finalize (see
`checkpoint_streaming_gap.md`). There is no automatic fault detection, no worker
replacement, no "resume from last good checkpoint after a worker dies" logic.

### 10. Weights module — REAL BUT LOCAL ✅ LANDED (2026-04-17)

`distensor/weights/sources.py` now has `S3Source` (line 223, boto3 client —
MinIO-compatible) and `GCSSource` (line 321) fully implemented alongside
the existing `HuggingFaceSource` and `DisTensorSource`. Parallel
multi-source download is still out of scope; single-source object storage
works. Todo file removed.

---

## VERIFIED WIRED (claimed and working)

- **STUN parsing / TURN plumbing** — code is real, just not integrated into training
- **Ring AllReduce / AllGather / ReduceScatter** — fully wired E2E over P2P
- **ZeRO-3** — full implementation (optim/zero3.py + worker integration)
- **GPipe pipeline schedule** — real and tested in sandbox
- **CUDA / MPS / CPU compute backends** — real with auto-detection
- **Mesh discovery (query_mesh, profile_model, etc.)** — implemented
- **Cloud API services (Auth, Run, Allocation, Accounting, Telemetry)** — no stubs found
- **MeteringInterceptor** — real implementation tied to AccountingService
- **Prometheus metrics** — real MetricsMiddleware in cloud.observability
- **LR schedulers** — all listed schedulers exist in optim/schedulers
- **GradientSynchronizer bucketing** — real bucketed AllReduce
