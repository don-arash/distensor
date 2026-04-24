# ADR 0010: Megatron-style `g` Operator at Column-Parallel Inputs

- **Status:** Accepted
- **Date:** 2026-04-24
- **Deciders:** core / training-stack

## Context

In our tensor-parallel (TP) graph transform
([`distensor.graph.tp_transform`](../../../distensor/graph/tp_transform.py)),
column-parallel layers (`Shard(dim=0)` on the weight) are followed by a
`tp_allgather` marker so the next op sees the full-feature tensor. On the
worker side, `tp_allgather` is bound to a real P2P concat via
`TPSyncExecutor.allgather`.

A subtle correctness bug surfaced when col-parallel layers are **chained**
(col → allgather → col → ...), or when a `Replicate()` upstream parameter
(token embedding, LayerNorm affine, VQ-VAE codebook) feeds into a
col-parallel layer:

- Each TP rank's backward through the col-parallel layer produces a
  *partial* gradient w.r.t. its input: `dx_r = dy_sharded_r @ W_local_r`.
  Partials across ranks sum to the reference gradient but none of them
  individually equals it.
- The upstream AllGather's natural backward is a split (adjoint of cat).
  In separate worker processes there is no cross-rank tensor sharing,
  so each rank's split sees only its own `dx_r` — the cross-rank
  partials never meet.
- Result: ~10-20 % element-wise drift on any weight upstream of a
  col-parallel layer after one SGD step.

The sandbox `grad_correctness_tp` scenario reproduces this bit-for-bit
(`layers.0.weight: max|Δ|=1.701e-04` after 1 step at lr=1e-2).

## Decision

We adopt the Megatron-LM `f / g` identity-operator pattern, specifically
the **`g` operator**, implemented as an `autograd.Function` with:

- **Forward:** identity (`x → x`).
- **Backward:** AllReduce-SUM `grad_output` across the TP group.

The graph transform inserts a `tp_grad_allreduce` marker *immediately
before* every column-parallel layer's `call_module` node (for every
rank's copy of the stage). On the worker, `wire_tp_executor` replaces
the marker with a closure that invokes the autograd Function bound to
the live `TPSyncExecutor`.

Row-parallel layers do not need this operator: their input is already
sharded, so each rank's backward through them is rank-local and
already correct.

## Consequences

### Positive

- Chained col-parallel layers are numerically exact against the
  single-device reference (verified at `max|Δ| = 1.5e-08` in the
  `grad_correctness_tp` and `grad_correctness_3d` sandbox scenarios).
- `Replicate()` parameters upstream of TP-sharded computation
  (embeddings, LayerNorm/RMSNorm affines, VQ-VAE codebooks) receive
  bit-identical gradients on every TP rank at the autograd-graph
  level — no post-backward "replicate-grad sync" step is needed.
- Keeps the distributed behavior aligned with Megatron-LM, the
  reference implementation everyone in the ecosystem is familiar with.

### Negative

- Adds one extra P2P round per col-parallel layer per micro-batch on
  the backward path (an AllReduce on the layer's input gradient).
  For col-parallel-heavy models this is measurable but necessary for
  correctness.
- The in-process lockstep simulator
  (`distensor.training.tp_lockstep.LockstepTPSimulator`) cannot
  support real cross-rank AllReduce during a single-threaded backward.
  The operator detects a non-`TPSyncExecutor` backend and falls back
  to an identity backward. This is sound for lockstep tests because
  their cross-thread shared-cat autograd graph already accumulates
  per-rank partials via the shared input tensors, but it does tie
  the operator to the backend type — a cross-module coupling we
  otherwise avoid.

### Neutral

- The forward pass is unchanged; only the backward graph grows by one
  node per col-parallel layer.
- The operator is a **graph-transform** concern, not a wire-protocol
  one. No protobuf change was needed.

## Alternatives considered

- **Custom AllGather backward (reduce-scatter in the AllGather op
  itself).** Rejected: the final AllGather before the loss receives a
  `grad_output` that is already identical across ranks. A blanket
  AllReduce-in-AllGather-backward would double-count it. Placing the
  reduction at the col-parallel *input* localizes it to the exact
  site where partials originate.
- **Post-backward "replicate-grad AllReduce."** Rejected: it only
  repairs the gradient for `Replicate()` parameters, missing the
  chained col-parallel case (the sharded weights' inputs still carry
  partial grads that propagate upstream and corrupt other weights).
  The `g` operator fixes both classes at one site.

## References

- Code: `distensor/sync/tp_sync.py` (`_TPGradAllReduceFn`)
- Code: `distensor/graph/tp_ops.py` (`tp_grad_allreduce`,
  `_make_grad_allreduce_handler`)
- Code: `distensor/graph/tp_transform.py` (insertion at col-parallel
  inputs)
- Tests: `tests/numerical/test_tp_replicate_grad.py`, sandbox
  scenario `grad_correctness_tp`
- Reference: Shoeybi et al., "Megatron-LM: Training Multi-Billion
  Parameter Language Models Using Model Parallelism" (2019), §3.
- Related ADRs: `0002-explicit-sharding`
