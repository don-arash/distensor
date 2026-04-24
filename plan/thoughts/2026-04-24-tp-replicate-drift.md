---
name: TP replicate drift on full 3D
description: Bug surfaced by new integration test — replicated params diverge across TP ranks under DP=2 TP=2 PP=2
type: project
---

# TP Replicate Drift — Discovered 2026-04-24

## Summary

Running the gradient-correctness scenario at full 3D (DP=2 × TP=2 × PP=2, SGD fp32, 1 step) fails reconstruction with:

```
reconstruct_state_dict: replicated param 'embed.weight' differs between
tp_rank=0 and tp_rank=1 at dp_rank=0 (max|Δ|=9.894e-06).
TP replicate broadcast is not producing identical copies.
```

**Why:** A param marked `Replicate()` in the `ShardingSpec` must hold bit-identical values on every TP rank after every optimizer step. Drift of ~1e-5 after a single SGD step implies either:

1. Replicated params are not being kept in sync — each TP rank is updating its local copy from grads that also drifted, producing divergent weights.
2. `Replicate()` grads are not being AllReduce'd across the TP group, so each rank sees slightly different gradients (from numerical reordering elsewhere) and steps to different points.

## How this was found

First run of `make sandbox-scenario SCENARIO=grad_correctness_3d` after adding 3D coverage to the grad-correctness scenario (PR feat/sandbox-integration-gate). 1D, multi-step, and grad-accum variants all pass cleanly; the 3D variant surfaces this on first execution.

## Status

The integration test `tests/integration/test_sandbox_grad_correctness.py::test_grad_correctness_3d` is marked `pytest.mark.xfail(strict=True)` with a reference to this note, so CI stays green while the bug is tracked. When the underlying fix lands, the xpass will alert maintainers to remove the marker.

## Candidate investigation paths

- `distensor/training/shard_loader.py` — how are Replicate params distributed to TP ranks at startup?
- `distensor/sync/tp_sync.py` — is there a Replicate-params AllReduce after optimizer step? Should there be?
- `distensor/optim/distributed.py` — does the per-worker optimizer step mutate replicated params consistently?
- In-process numerical harness (`tests/numerical/test_combined_parity.py::FullThreeDParityTest`) passes at the math level — so the bug is in the live runtime's wire path, not the sharding math.
