# ADR 0008: MPS is the Apple Silicon training backend; MLX deferred

- **Status:** Accepted
- **Date:** 2026-04-17
- **Deciders:** don-arash

## Context

`distensor.node.compute` exposes four backends: `CUDABackend`, `MPSBackend`,
`MLXBackend`, `CPUBackend`. Three of the four are straightforward mappings onto
existing PyTorch dispatchers. `MLXBackend` is the odd one out: MLX is Apple's
array framework with its own autograd and tensor types, not a PyTorch backend.
Running a PyTorch module through MLX requires either (a) rewriting the module
in `mlx.nn`, or (b) crossing a `torch ↔ numpy ↔ mlx` bridge at execution
boundaries. Neither is free.

The appeal of MLX on Apple Silicon is real:

- **BF16.** PyTorch's MPS backend does not implement BF16 and shows no
  roadmap for it. MLX supports BF16 natively at fp16 speed. For models
  large enough to overflow FP16's dynamic range (roughly ≥3B params),
  BF16 is the difference between stable training and diverging loss.
- **Unified memory.** Zero-copy between compute and orchestration on
  M-series, at least in theory.

But distensor is a *training* platform, and MLX's autograd is a different API
from PyTorch's — using MLX for training requires either implementing a
torch.autograd.Function wrapper around `mlx.core.grad`, or abandoning
PyTorch's autograd on the worker entirely. Both are multi-week efforts.

Before committing, we ran `scripts/bench_mlx_vs_mps.py` on an M4 Pro against a
Llama-7B-shape transformer block (hidden=4096, heads=32, head_dim=128,
mlp=11008, seq=512). Forward-only, since MLX backward is not wired.

| config | batch=1 (ms) | batch=8 (ms) | vs MPS fp16 |
|---|---:|---:|---:|
| torch MPS fp16 | 32.58 | 261.03 | 1.00x |
| torch MPS fp32 | 35.66 | 292.25 | 0.89x |
| pure MLX fp16 | 29.71 | 233.61 | **1.12x** |
| pure MLX bf16 | 29.68 | 233.92 | **1.12x** (MPS can't) |
| pure MLX fp32 | 34.03 | 273.96 | 0.95x |
| MLX bf16 + torch bridge | 40.18 | 294.89 | **0.81x** |

Two things jump out. Pure MLX is only ~12% faster than MPS — below the
threshold that would justify maintaining a parallel `mlx.nn`-based nn kit
next to the PyTorch one. And the bridge path is *slower* than plain MPS
by a wide margin — MLX as a hot-op dispatcher inside stock PyTorch
modules is a non-starter.

## Decision

1. **MPS is the active Apple Silicon backend.** `detect_backend()` picks it
   automatically; `MPSBackend` executes stock PyTorch modules unmodified.
2. **MLX stays dormant but wired.** `MLXBackend` exists, `mlx_available()`
   returns True, capabilities advertise `mlx_available=true` and `bf16=true`
   so future schedulers can target MLX-aware workloads. `MLXBackend.execute()`
   refuses to run modules without `__mlx_aware__ = True` — there is no
   silent fallback, because advertising MLX + BF16 while secretly running
   on CPU would be a correctness/perf trap.
3. **No MLX nn kit, no bridge path, no MLX backward.** The bench numbers
   don't clear the bar. Revisit if and when a target customer workload
   needs BF16 training on M-series, and nowhere else is viable.

## Consequences

### Positive

- One backend per platform. Apple Silicon providers run MPS, period.
  No capability-flag dance in the scheduler, no "is this worker MLX-aware?"
  check in shard loading, no second autograd system to reason about.
- The existing distensor training stack (optimizer, ZeRO, gradient sync,
  checkpoint) runs unmodified on Apple Silicon via MPS.
- The MLX wiring stays in place as an option for future use. The cost of
  keeping it dormant is small: a lazy import, a 30-line `MLXBackend` class,
  and the `__mlx_aware__` gate that blocks accidental silent-fallback.

### Negative

- **No BF16 on Apple Silicon.** Providers training models >3B params on
  M-series get FP16, which has 24× less dynamic range than BF16 and is
  known to cause loss-spike pathologies on large-model pre-training.
  For these workloads, Apple Silicon isn't a viable target — providers
  must use NVIDIA. We accept this.
- **~12% forward latency is left on the table** on Apple Silicon vs. what
  pure MLX would deliver. For inference-heavy workloads on M-series,
  this is a real gap.
- **Reversing the decision costs weeks**, not days — picking MLX up later
  means building an MLX nn kit (Path A), an `mlx.core.grad` ↔
  `torch.autograd.Function` bridge (Path C), or both. We are trading
  future optionality for current simplicity; this is the right trade
  *today* but won't be forever.

### Neutral

- `MLXBackend` capability advertising remains in place so a future
  scheduler can route MLX-aware jobs to Apple Silicon without a new
  protocol bump.
- Apple Silicon providers show `backend=mps, gpu_type="Apple M4 Pro"`
  (or similar) in the TUI. "MLX" never appears as the active backend.

## Alternatives considered

- **Path A — Pure MLX nn kit.** Build `MLXLinear`, `MLXLayerNorm`,
  `MLXAttention` declaring `__mlx_aware__ = True`. Users wire a model out
  of these and pass `device="mlx"`. Rejected: ~12% forward win doesn't
  justify a parallel nn library, and MLX autograd is incompatible with
  PyTorch autograd so training still needs a bridge or a full rewrite of
  distensor's optimizer / ZeRO / grad-sync paths.
- **Path B — Hybrid torch-with-MLX-hot-ops.** Keep `nn.Module` + torch
  autograd. Inside `nn.Linear.forward`, route the matmul to MLX when the
  backend is MLX. Rejected by the bench: bridge cost is 19% slower than
  plain MPS. Bridge-per-op is strictly worse than staying in MPS.
- **Path C — MLX training with autograd bridge.** Wrap `mlx.core.grad`
  in a `torch.autograd.Function` so a single MLX-aware module can
  participate in a standard torch backward. Rejected as the first step:
  Path A's pure-inference result doesn't clear the bar, so Path C's
  multi-week lift is premature. Reconsider if (a) a customer workload
  needs BF16 training on Apple Silicon *and* (b) a Path-A prototype shows
  material perf wins on that specific workload.
- **Drop MLX entirely.** Remove `MLXBackend` and the `worker-mlx` extra.
  Rejected: the capability advertising is useful for a future scheduler,
  and keeping `MLXBackend` in place costs almost nothing while preserving
  the option value of revisiting cleanly.

## References

- Code: `distensor/node/compute/__init__.py` (auto-detect intentionally
  skips MLX), `distensor/node/compute/mlx_backend.py` (the `__mlx_aware__`
  gate and bridge helpers).
- Bench: `scripts/bench_mlx_vs_mps.py` — reproducible, rerun with
  `BENCH_BATCH=8 uv run python scripts/bench_mlx_vs_mps.py`.
- Runbook: `docs/runbooks/providers/install-macos.rst`.
- Architecture: `docs/architecture/worker-nodes/node-architecture.rst`
  (Compute Backend section).
