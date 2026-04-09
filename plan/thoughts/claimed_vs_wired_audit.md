# Claimed vs wired — full audit (2026-04-09)

Systematic check of features CLAUDE.md or docs claim as existing, compared to
what the code actually implements. Checkpoint streaming is covered separately in
`checkpoint_streaming_gap.md`.

---

## CRITICAL GAPS (claimed core features, not wired)

### 1. Interleaved 1F1B pipeline schedule — NOT WIRED

**Claim:** CLAUDE.md lists "Interleaved" as a pipeline schedule. Algorithm
registry in `training/algorithms/pipeline.py:300` registers `"interleaved"`.

**Reality:** `InterleavedCompiler.compile()` (pipeline.py:284-292) raises
`NotImplementedError`:
```
"Interleaved pipeline schedule is not yet implemented; use 'gpipe' or '1f1b'"
```

You can select it in config, but it will blow up at compile time.

### 2. ZeRO-1 and ZeRO-2 — PLANNING ONLY, NO EXECUTION

**Claim:** CLAUDE.md lists "ZeRO 1/2/3" in `optim`. Algorithm registry
registers `"zero1"` and `"zero2"` in `training/algorithms/optimizer.py:187-188`.

**Reality:** `ZeRO1Strategy` and `ZeRO2Strategy` classes exist and produce
`OptimizerPlan` dataclasses (lines 115-157), but there is **no execution code**.
`distensor/optim/` has `zero3.py` only — no `zero1.py` or `zero2.py`. The
`plan()` method returns metadata (e.g. `state_sharded=True`, `grad_sharded=True`)
but nothing in the worker or trainer consumes ZeRO-1/2 plans. Only ZeRO-3 has an
end-to-end implementation (`optim/zero3.py`, worker integration in
`node/shard.py`).

### 3. Tree AllReduce (and other non-ring collectives) — SIMULATION ONLY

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

### 4. OpenTelemetry tracing — NOT IMPLEMENTED

**Claim:** CLAUDE.md lists "OpenTelemetry" in the observability stack.

**Reality:** `distensor/cloud/observability/` contains `logging.py`, `metrics.py`
(Prometheus), and `operations.py`. There is **no tracing module**. Zero imports of
`opentelemetry` anywhere in the observability package. OTel is listed as a
dependency in CLAUDE.md's tech stack but has no code.

### 5. Gradient compression — NOT IMPLEMENTED

**Claim:** CLAUDE.md says `GradientSynchronizer` supports "bucketing and
compression".

**Reality:** `optim/grad_sync.py` implements bucketing (flat parameter concat for
efficient AllReduce). The word "compression" appears only in `optim/README.md`
(line 393) as a docstring for a hypothetical `SparsificationFilter` class that
does not exist. No quantization, sparsification, or compression code anywhere in
`distensor/optim/`.

---

## PARTIAL (works for toy cases, incomplete for production)

### 6. P2P NAT traversal (STUN/TURN) — IMPLEMENTED BUT NOT INTEGRATED

**Status:** `comm/p2p.py` has real STUN client code (`query_stun()`,
`_parse_stun_response()`, `STUNResponse`, `connect_with_nat_traversal()`,
`connect_through_relay()`). TURN relay connection is plumbed.

**Gap:** The actual training data plane (`sync/ring_allreduce.py` etc.) uses
direct gRPC P2P endpoints from topology assignment, not the `P2PConnectionManager`
NAT traversal path. NAT traversal exists as standalone plumbing but is not wired
into the training-time P2P flows that would need it on real heterogeneous networks.

### 7. 1F1B pipeline schedule — SIMPLIFIED

**Status:** `OneFOneBCompiler` in `training/algorithms/pipeline.py` emits a
schedule, and it runs in the sandbox.

**Gap:** As noted in `plan/rework/thought-checkpoints.md:196`, the current 1F1B
is "simplified" — it's a forward-all-then-backward-all loop, not a true
interleaved steady-state with per-stage concurrency and dependency tracking.
Works, but does not achieve the pipeline bubble reduction that 1F1B is supposed
to provide.

### 8. MLX backend — FORWARD ONLY

**Status:** `node/compute/mlx_backend.py` exists and is real code. It does
capability advertising (BF16 support, memory tracking), and has a forward
execution path that bridges PyTorch tensors to MLX arrays.

**Gap:** Per the module docstring (lines 25-28): "Forward only. Backward passes
need `mlx.core.grad` (a different API from PyTorch autograd) and are not
implemented." So MLX workers cannot participate in training — only inference.

### 9. Checkpoint resume / fault recovery — LOCAL ONLY

**Status:** `checkpoint/manager.py` has real `save_checkpoint()` and
`load_checkpoint()` functions. `checkpoint/manifest.py` has a `TrainingState`
dataclass for resume state (step, epoch, LR, data loader state).

**Gap:** This is local single-process checkpointing only. The distributed path
(hub-coordinated multi-worker checkpoint) has stub prepare/finalize (see
`checkpoint_streaming_gap.md`). There is no automatic fault detection, no worker
replacement, no "resume from last good checkpoint after a worker dies" logic.

### 10. Weights module — REAL BUT LOCAL

**Status:** `distensor/weights/` has `loader.py`, `manifest.py`, `sources.py`,
`cache.py`, `credentials.py` — real code for loading weight shards from various
sources with TP partitioning.

**Gap:** Sources appear to be local/file-based. No object storage (S3/GCS/MinIO)
integration despite the cloud stack including MinIO. Loading is synchronous and
single-source; no parallel download from multiple sources.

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
