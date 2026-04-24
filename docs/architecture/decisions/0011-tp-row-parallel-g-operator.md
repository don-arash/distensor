# ADR 0011: Megatron-style `g` Operator at Row-Parallel Outputs

- **Status:** Accepted
- **Date:** 2026-04-24
- **Deciders:** core / training-stack

## Context

[ADR-0010](0010-tp-grad-allreduce-operator.md) introduced an
`autograd.Function` at the **input** of every column-parallel layer
(identity forward, AllReduce-SUM backward) to repair chained-col and
`Replicate()`-upstream gradients. That ADR labels the operator ``g``.
In standard Megatron-LM nomenclature that operator is actually ``f`` and
the symmetric operator at row-parallel **outputs** (AllReduce forward,
identity backward) is ``g``. This ADR fixes the naming alignment and
introduces the missing row-parallel operator.

The missing operator is not cosmetic. The existing `tp_allreduce` marker
inserted after row-parallel `call_module` nodes
([`distensor.graph.tp_transform`](../../../distensor/graph/tp_transform.py))
is wired at runtime to a bare closure that calls
`TPSyncExecutor.allreduce`. In distributed mode that path builds its
output in `TPSyncExecutor._distributed_allreduce` by concatenating
tensors reconstructed from P2P bytes (`torch.cat` of `torch.load`
results) — the resulting tensor has no `grad_fn`, so the autograd engine
cannot propagate through it. Every parameter upstream of the
row-parallel layer receives zero gradient in distributed execution.

The bug was masked in testing because the in-process lockstep simulator
(`distensor.training.tp_lockstep.LockstepTPSimulator`) builds its
AllReduce from plain torch ops on shared rank tensors, which carry tape
naturally. `tests/numerical/*` and `tests/training/test_dissected_vs_full.py`
all exercise the lockstep backend. The sandbox escaped the bug only
because `sandbox/models.py::build_tp_spec` keeps `ToyTransformer`
column-parallel-only — the inline comment there documented the
workaround but not the root cause.

## Decision

1. Add `_TPAllReduceFn(torch.autograd.Function)` in
   `distensor/sync/tp_sync.py`. Forward: call
   `executor.allreduce(x.contiguous(), sync_id=sync_id)`. Backward:
   return `grad_output` unchanged.
2. `distensor/graph/tp_ops.py::_make_allreduce_handler` applies the
   Function unconditionally. The lockstep path's forward still delegates
   to `executor.allreduce` (unchanged behavior); backward's identity
   passthrough is sound there because lockstep's shared-cat autograd
   graph accumulates the upstream grads via the shared tensors
   regardless. The only observable change on that path is one extra
   identity node.
3. Adopt Megatron-LM's naming in this ADR and in docstrings going
   forward: ``f`` at col-parallel inputs (identity forward, AllReduce
   backward — `_TPGradAllReduceFn`), ``g`` at row-parallel outputs
   (AllReduce forward, identity backward — `_TPAllReduceFn`). The
   Python class name `_TPGradAllReduceFn` is kept as-is to avoid
   gratuitous rename churn; callers reference it only through the
   `tp_grad_allreduce` marker in `tp_ops.py`.
4. Flipping `sandbox/models.py::build_tp_spec` back to alternating
   col/row is deferred to the col→row fusion work (issue #69).
   `apply_tp_sharding` unconditionally inserts `tp_allgather` after
   every col-parallel layer; with `ToyTransformer`'s `col → relu → row`
   forward this produces a full-size activation feeding a row-parallel
   layer sliced for a sharded input. Fusion is what eliminates the
   intermediate gather and makes the alternating spec compile.

## Consequences

### Positive

- Distributed row-parallel backward is bit-exact against the
  single-device reference at `atol=1e-4` fp32. `grad_correctness_tp`
  exercises alternating col/row end-to-end without workaround.
- Row-parallel layers usable in real transformer blocks (MLP
  down-projection, attention output projection) — unblocks the col→row
  fusion optimization in issue #69.
- Zero additional collective cost on backward (the `g` operator's
  backward is identity).
- Naming alignment with Megatron-LM makes the codebase legible to
  anyone familiar with the reference.

### Negative

- Two operators to reason about (`f` and `g`). The class name
  `_TPGradAllReduceFn` is a historical artifact of ADR-0010 and doesn't
  say "f" — readers must follow the docstring or this ADR for the
  Megatron label. Accepted as the lesser evil vs. a cross-module
  rename.
- One extra autograd node on the lockstep path. Harmless but
  measurable if someone profiles the simulator.

### Neutral

- Forward semantics unchanged. No wire-format change, no proto change,
  no schema change.
- The bias convention for row-parallel `nn.Linear` (weight sharded on
  dim=1, bias divided by `tp_degree`) is unchanged. Models whose
  row-parallel layers carry a trainable bias will observe a
  `tp_degree` scaling mismatch in the optimizer step (each rank's
  `db_r` equals `db_ref`, so the post-step AllReduce sums to
  `b - lr·tp_degree·db_ref`). `ToyTransformer` avoids this by setting
  `bias=False` on row-parallel layers. Models that need a trainable
  row-parallel bias should scale its grad by `1/tp_degree` via a hook
  or use the Megatron convention of replicated bias applied
  post-AllReduce — out of scope for this ADR.

## Alternatives considered

- **Rebuild `_distributed_allreduce` to be differentiable end-to-end**
  (swap `torch.load` for a tensor-sharing primitive that preserves the
  autograd graph across ranks). Rejected: tape cannot meaningfully
  cross a process boundary; an autograd Function wrapper is the
  idiomatic seam and matches how the `f` operator is layered.
- **Apply `_TPAllReduceFn` only when `executor.p2p_managers is not
  None`.** Rejected in favor of unconditional application: the
  backend-type check duplicates logic across `_make_allreduce_handler`
  and the Function, and unconditional application is mathematically
  correct for every backend. Keeps all backend-aware behavior inside
  the Function itself (mirroring the `f` operator's layering).
- **Rename `_TPGradAllReduceFn` to `_TPFFn` to match the Megatron
  labels.** Rejected: churn with no behavioral gain; the docstring and
  this ADR establish the label mapping.

## References

- Code: `distensor/sync/tp_sync.py` (`_TPAllReduceFn`,
  `_TPGradAllReduceFn`)
- Code: `distensor/graph/tp_ops.py` (`_make_allreduce_handler`,
  `_make_grad_allreduce_handler`, `tp_allreduce`, `tp_grad_allreduce`)
- Code: `distensor/graph/tp_transform.py::apply_tp_sharding`
- Code: `sandbox/models.py::build_tp_spec`
- Tests: `tests/numerical/test_tp_row_parallel_grad.py`, sandbox
  scenario `grad_correctness_tp`
- Issue: [#68](https://github.com/don-arash/distensor/issues/68)
- Reference: Shoeybi et al., "Megatron-LM: Training Multi-Billion
  Parameter Language Models Using Model Parallelism" (2019), §3.
- Related ADRs: [0002](0002-explicit-sharding.md),
  [0010](0010-tp-grad-allreduce-operator.md)
