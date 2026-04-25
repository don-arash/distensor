# ADR 0012: Megatron-style col→row Fusion (MLP pattern)

- **Status:** Accepted
- **Date:** 2026-04-25
- **Deciders:** core / training-stack

## Context

`distensor.graph.tp_transform::apply_tp_sharding` previously inserted
`tp_allgather` after every column-parallel `call_module` unconditionally.
For Megatron's standard MLP pattern (`col_linear → activation →
row_linear`) the gather is wasted work — the row-parallel layer's
weight is already cut along the input dim and consumes the col-parallel
output's feature shard directly. The unconditional gather also created
a *correctness* problem: for an alternating col/row sharding spec, the
gather produced a full-feature tensor and the row-parallel layer's
local `nn.Linear` was sliced for a sharded input, so any model with
this topology (ToyTransformer in the sandbox, real transformer MLPs)
failed at trace time with a shape mismatch.

ADR-0011 introduced `_TPAllReduceFn` so the row-parallel post-op
AllReduce delivers a tape-bearing tensor in distributed mode. With that
in place, the remaining blocker for using row-parallel layers
end-to-end is the col→row gather that doesn't belong.

## Decision

Add a fusion pass to `apply_tp_sharding` that, before inserting any
markers, walks forward from each column-parallel `call_module` through a
closed whitelist of feature-dim-preserving ops; if the walk terminates at
a row-parallel `call_module`, the col-parallel layer's `tp_allgather`
marker is **not** inserted. The col-parallel layer's `f` operator at
input is unchanged and the row-parallel layer's `tp_allreduce` at output
is unchanged.

**Whitelist (single-tensor pointwise ops only):**

- `call_function`: `F.relu`, `F.gelu`, `F.silu`, `F.tanh`, `torch.relu`,
  `torch.tanh`.
- `call_method`: `contiguous`, `to`.
- `call_module` instances of `nn.ReLU`, `nn.GELU`, `nn.SiLU`, `nn.Tanh`.

**Single-user only.** If the walk hits a node with `len(node.users) != 1`
the chain branches — at least one branch may legitimately need the
gather, so fusion is skipped conservatively.

**Explicitly excluded** (Phase 2 or never):

- Residual `add`/`mul` with full-tensor second operands — broadcast
  semantics differ between sharded and full tensors; fusing these
  requires partition propagation.
- `nn.Dropout` — per-rank RNG would mask different elements, breaking
  the "feature-dim-preserved" invariant unless RNG is synchronized
  across the TP group.
- `nn.LayerNorm`, `nn.RMSNorm`, any reduction across the feature dim —
  computing statistics requires cross-rank communication that we'd be
  trying to avoid.
- `reshape` / `transpose` / `matmul` / `softmax` — attention-shaped
  graphs, where partition tracking through tensor reshape is the open
  problem (issue #69 Phase 2).

## Consequences

### Positive

- One fewer `tp_allgather` per fusable col→row pair per micro-batch,
  matching Megatron-LM's MLP fusion.
- Row-parallel layers usable in real transformer blocks. Sandbox
  `ToyTransformer` switches back to alternating col/row, exercising
  both AllGather (around the head) and AllReduce (after every row
  layer) in `grad_correctness_tp`.
- The fusion is opt-out by construction: any unrecognized intermediate
  op falls back to the non-fused path (gather is inserted), so
  unknown models retain the previous behavior.

### Negative

- Whitelist-driven. Adding new pointwise activations or layout-only
  ops requires editing `_FUSION_WHITELIST_*` in `tp_transform.py`.
  Acceptable trade-off — false negatives produce one extra collective,
  not incorrect math, so the conservative fallback is safe.
- `_collect_stage_grads` in `tests/training/test_dissected_vs_full.py`
  previously assumed every sharded weight was sliced along dim 0; it
  now infers the shard dim by comparing per-rank shape to the full
  shape. Future tests that introduce arbitrary shard layouts must
  pass per-rank shapes that differ in exactly one dim.

### Neutral

- The `f` operator at col-parallel inputs and the `tp_allreduce` at
  row-parallel outputs are untouched. Backward correctness is the
  same as the non-fused path because the row-parallel `Linear`'s
  rank-local backward consumes the same per-rank `grad_output` it
  would have received from the gather's split-adjoint.
- No wire-format change, no ADR-0010 / ADR-0011 supersession.

## Alternatives considered

- **Erase the gather node post-hoc instead of skipping insertion.**
  Rejected: more error-prone (need to rewire users + erase), no
  observable benefit. Skipping insertion is one branch in the existing
  loop.
- **Sharding-type partition propagation as in PyTorch DTensor.**
  Tracked in issue #69 Phase 2 with its own ADR. Required for
  attention-shaped graphs but overkill for the MLP pattern where the
  invariant is trivially "single-tensor pointwise ops preserve
  whatever sharding their input had."
- **User-facing `@fuse_col_row` annotations on the model class.**
  Rejected: leaks a TP implementation detail into model code, and the
  whitelist already captures the safe set automatically.

## References

- Code: `distensor/graph/tp_transform.py::_walk_to_fusable_row`,
  `_FUSION_WHITELIST_FN`, fusion branch in `apply_tp_sharding`.
- Code: `sandbox/models.py::build_tp_spec` (alternating col/row).
- Tests: `tests/graph/test_tp_col_row_fusion.py`,
  `tests/training/test_dissected_vs_full.py` (now exercises the
  fused path).
- Issue: [#69](https://github.com/don-arash/distensor/issues/69)
  (Phase 1).
- Reference: Shoeybi et al., "Megatron-LM: Training Multi-Billion
  Parameter Language Models Using Model Parallelism" (2019), §3.
- Related ADRs: [0010](0010-tp-grad-allreduce-operator.md),
  [0011](0011-tp-row-parallel-g-operator.md).
