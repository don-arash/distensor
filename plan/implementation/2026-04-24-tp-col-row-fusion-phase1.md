# TP col→row fusion — Phase 1 (MLP pattern)

**Issue:** [#69](https://github.com/don-arash/issues/69) (Phase 1 only; attention-shaped partition propagation is Phase 2 and gets its own ADR / plan.)
**Depends on:** [#68](https://github.com/don-arash/issues/68) landing.
**Branch base:** the branch produced by #68.

## Goal

Eliminate the intermediate `tp_allgather` (and the corresponding `f` operator at the next col-parallel layer's input, when applicable) along `col → (pointwise)* → row` chains. Produces a directly-sharded activation from the col-parallel layer into the row-parallel layer, matching Megatron's MLP fusion.

End state after this PR:

- `ToyTransformer`'s alternating col/row `build_tp_spec` compiles and runs.
- `sandbox/grad_correctness_tp` exercises row-parallel end-to-end at `max|Δ| < 1e-4`.
- Exactly one fewer `tp_allgather` per col→row pair per micro-batch — measured by counting markers in the transformed graph.
- Attention-shaped `col → reshape/matmul/softmax → row` chains are **not** covered. Out of scope.

## Scope — the pattern

```
[x] → col_linear → (pointwise)* → row_linear → tp_allreduce → ...
```

Before fusion the transform emits:

```
[x] → f → col_linear → tp_allgather → (pointwise)* → row_linear → tp_allreduce → ...
```

After fusion:

```
[x] → f → col_linear → (pointwise)* → row_linear → tp_allreduce → ...
```

The `f` at the col-parallel input stays. `tp_allreduce` at the row-parallel output stays. Only the gather between them is removed. The pointwise ops in between preserve feature-dim sharding by construction (elementwise functions of a single tensor), so their forward is unchanged.

## Whitelist of intermediate ops

Minimal set that covers `ToyTransformer` today and the typical MLP:

| Op kind | FX node shape | Rationale |
|---|---|---|
| `torch.nn.functional.relu`, `gelu`, `silu`, `tanh` | `call_function` with target in `{F.relu, F.gelu, F.silu, F.tanh}` | elementwise, preserves sharding |
| `nn.ReLU`, `nn.GELU`, `nn.SiLU`, `nn.Tanh` instances | `call_module` whose submodule is one of these | same as above |
| `torch.add`, `torch.mul` with a scalar second arg | `call_function` | pure broadcast; sharded dim unaffected |
| `.contiguous()`, `.to()` no-arg | `call_method` | layout-only |

**Explicitly excluded** from Phase 1 (requires Phase 2):

- `torch.add` with a full-feature second operand (residuals) — adding a full tensor to a sharded one is not meaningful unless one of them is sharded the same way. Residuals in transformer blocks wrap the whole col→act→row block, not the interior; the interior is pure pointwise. If a model needs an interior residual, it can't use fusion.
- `nn.Dropout` — per-rank RNG causes each rank to mask differently. Correctness requires either a synchronized RNG or moving dropout outside the fusion window. Skip for now; document.
- `torch.cat`, `torch.stack`, `reshape`, `transpose`, `matmul`, `softmax` — attention territory, Phase 2.
- `nn.LayerNorm`, `nn.RMSNorm`, arithmetic involving `mean`/`var` across the feature dim — would need cross-rank communication to compute statistics. Phase 2 or never-fuse.

## Design

### 1. Detection pass — walk from each col-parallel `call_module`

Runs after the existing marker-insertion loop in `apply_tp_sharding`, before `gm.graph.lint()`. For every node we just marked as col-parallel (`shard.dim == 0`):

1. Follow the single forward user chain through the whitelist.
2. If the walk terminates at a `call_module` that matches the row-parallel spec (via the same `target_to_param_name` + `spec.get_spec_for_param` lookup used in the existing loop), we have a fusable pair.
3. For each fusable pair: remove the intermediate `tp_allgather` node we just inserted.

Pseudocode:

```python
from distensor.graph.tp_ops import tp_allgather as _allgather_marker

FUSION_PASS_WHITELIST_FN = {F.relu, F.gelu, F.silu, F.tanh, torch.mul, torch.add}
FUSION_PASS_WHITELIST_METHOD = {"contiguous", "to"}
FUSION_PASS_WHITELIST_MOD = (nn.ReLU, nn.GELU, nn.SiLU, nn.Tanh)

def _walk_to_fusable_row(start: fx.Node, gm, spec, target_to_param_name) -> fx.Node | None:
    node = start
    while True:
        users = [u for u in node.users if u.op != "output"]
        # Single-user chains only — if a col-parallel activation is consumed
        # by more than one downstream, one branch may want the gather.
        if len(users) != 1:
            return None
        nxt = users[0]
        if nxt.op == "call_function":
            if nxt.target in FUSION_PASS_WHITELIST_FN:
                # For add/mul, require all args except one to be scalars or
                # shape-broadcastable along non-feature dims. Conservative:
                # only fuse if every other arg is a python scalar or 0-d tensor.
                if nxt.target in {torch.add, torch.mul} and not _other_args_scalar(nxt):
                    return None
                node = nxt
                continue
            return None
        if nxt.op == "call_method" and nxt.target in FUSION_PASS_WHITELIST_METHOD:
            node = nxt
            continue
        if nxt.op == "call_module":
            submod = gm.get_submodule(str(nxt.target))
            if isinstance(submod, FUSION_PASS_WHITELIST_MOD):
                node = nxt
                continue
            # Terminal: check if this is a row-parallel target in the spec.
            param_name = target_to_param_name(str(nxt.target)) + ".weight"
            shard_spec = spec.get_spec_for_param(param_name)
            if isinstance(shard_spec, Shard) and shard_spec.dim == 1:
                return nxt
            return None
        return None
```

### 2. Removal

For each fusable pair identified, the `tp_allgather` node sits immediately after the col-parallel `call_module` (we just inserted it). Remove by:

```python
allgather_node = <inserted post-col-marker>
# Re-wire: everyone reading allgather_node reads the col node's output instead.
allgather_node.replace_all_uses_with(allgather_node.args[0])
gm.graph.erase_node(allgather_node)
```

The `f` operator at the *next* col-parallel layer's input — does it also need to go? Not in the MLP flavor. Looking at the existing transform (tp_transform.py:120-125), `f` is inserted at col-parallel inputs, not row-parallel inputs. The fused chain is `col → row`: the `f` sits before the col and the row has no `f`. Nothing to remove.

If a later transform ever chains `col → act → row → act → col`, the second col's `f` should still run (its input comes out of the row-parallel AllReduce, which has identical-across-ranks output — backward grad is also identical, `f`'s backward-AllReduce over identical tensors is a no-op but costs a round trip; accept the cost). **We do not touch that case in Phase 1.**

### 3. Edge cases

- **Multiple col-parallel users of the same activation.** The `len(users) != 1` guard skips fusion entirely. Leaves the gather in. Acceptable; common only when an activation is reused (residuals).
- **Col-parallel feeds into multiple row-parallel layers via pointwise fanout.** Same guard skips. Could be handled later; not a pattern in `ToyTransformer` or MLPs.
- **Bias handling unchanged.** Col-parallel bias stays sharded along dim=0; row-parallel bias still divided by `tp_degree`. Forward/backward math is the same because the intermediate activation is just never gathered — each rank feeds its own slice into its own row-parallel weight slice.
- **Backward correctness.** The removed `tp_allgather`'s backward was a split-along-dim=-1, producing each rank's `dL/dy_col_sharded`. Without the gather, each rank receives `dL/dy_col_sharded` directly from its row-parallel's `Linear.backward` (because row-parallel's `dL/dx_sharded = dL/dy.T @ W_sharded` on each rank, and with `W_r` cut along dim=1 this naturally produces the correct sharded input grad). Math matches what the split-adjoint produced.

### 4. Sharded input to row-parallel

The row-parallel `Linear` after sharding has `in_features = in_features / tp_degree`. With fusion the col-parallel output is already `out_features / tp_degree` wide, pointwise ops preserve that, and the row-parallel layer sees exactly what it expects. Verify by tracing a fused ToyTransformer block at `tp_degree=2` and asserting shapes.

## Files touched

```
distensor/graph/tp_transform.py                              # fusion pass after marker insertion
distensor/graph/README.md                                    # short section on fusion rule
sandbox/models.py                                            # flip build_tp_spec for ToyTransformer
tests/graph/test_tp_col_row_fusion.py                        # new — graph-level fusion detection tests
tests/numerical/test_tp_col_row_fusion_grad.py               # new — bit-identical grads fused vs. non-fused
tests/integration/test_sandbox_grad_correctness.py           # (if needed) extend to row-parallel coverage
docs/architecture/decisions/0010-tp-grad-allreduce-operator.md  # IMMUTABLE, do not edit
docs/architecture/decisions/0012-tp-col-row-fusion.md        # new ADR
docs/architecture/decisions/index.rst                        # register 0012
```

## Tests

### `tests/graph/test_tp_col_row_fusion.py`

- Build a tiny `nn.Module` with `col_linear → F.relu → row_linear`, trace, run `apply_tp_sharding` with `tp_degree=2`.
- Assert: exactly one `tp_allgather` call in the graph if col→row fusion is *disabled*; **zero** if enabled.
- Same assertion for chains with every whitelist op.
- Negative cases: `col → F.relu → col`, `col → F.relu → relpicated_linear`, `col → nn.Dropout → row` — assert the `tp_allgather` is **not** removed.
- Negative: branching — `col → F.relu` consumed by two modules (one row, one col) — assert not fused.

### `tests/numerical/test_tp_col_row_fusion_grad.py`

- Same MLP block, execute end-to-end twice: once via the fused transform, once via a transform that forces fusion off (introduce a `enable_col_row_fusion=True` kwarg to `apply_tp_sharding` whose default is True; tests can pass False).
- Assert bit-identical grads on every parameter via `assert_parity` at `atol=1e-6`.

### Sandbox `grad_correctness_tp`

- Now covers row-parallel because `build_tp_spec` is flipped. Re-run at `max|Δ| < 1e-4`; acceptance criterion 2 of issue #68 lands here.

### Marker-count sanity

- Extend the numerical test to assert `sum(1 for n in gm.graph.nodes if node_is_allgather_marker(n))` equals `num_col_parallel_without_row_downstream` exactly. Pins the "one fewer AllGather per col→row pair" criterion.

## ADR-0012 (sketch)

**Title:** TP col→row fusion (MLP pattern)
**Status:** Accepted
**Context:** `apply_tp_sharding` emits `tp_allgather` after every col-parallel layer. For the common MLP pattern `col → activation → row` this gather is wasted work — the next layer immediately re-slices the feature dim. Without removal, alternating col/row specs produce shape mismatches because the transform's gather produces a full tensor and the sharded row-parallel layer expects a sharded input.
**Decision:** Add a fusion pass to `apply_tp_sharding` that walks col-parallel outputs through a whitelist of feature-preserving ops (pointwise activations, scalar math, layout methods) and, when the walk terminates at a row-parallel `call_module`, removes the intermediate `tp_allgather`. Whitelist is closed; residuals, dropout, normalization, and attention-shaped graphs are out of scope.
**Consequences:**
- (+) ~33% fewer inter-rank bytes for MLP blocks. Enables row-parallel in real models.
- (+) Megatron-LM parity for the MLP fusion.
- (−) Whitelist-driven: new intermediate op types require adding to the whitelist. Conservative fallback (leave gather in) is safe.
**Alternatives rejected:** Partition propagation via sharding types (Phase 2 / separate ADR); user-facing "fuse" annotations (leaks implementation detail).

## Acceptance-criteria checklist (from issue #69)

- [ ] Fusion pass detects col → (pointwise-whitelist)* → row and removes intermediate `tp_allgather` (+ no spurious `f` removals).
- [ ] Numerical parity test fused vs. non-fused — bit-identical grads at `atol=1e-6`.
- [ ] `sandbox/models.py::ToyTransformer` uses alternating col/row; `grad_correctness_col_row` (or the existing `grad_correctness_tp`) runs fused end-to-end.
- [ ] Sync-event logger / node count confirms exactly one fewer AllGather per col→row pair per micro-batch.

## Risks

1. **Whitelist coverage.** ToyTransformer uses `F.relu` and a post-transpose `.view`/`.contiguous`. Verify the traced graph shape before committing to the whitelist. If tracing emits a `call_method("relu", ...)` instead of `call_function(F.relu, ...)`, handle both.
2. **Residual connections around the fused block.** `out = col(x) → act → row(x)` with a residual `out + x` is *outside* the fused interior, so fusion is safe. Add a test case that proves this.
3. **Interaction with PP stage boundaries.** If the fusion walk crosses a stage boundary (col in stage 0, row in stage 1), it must not fuse. FX graphs passed to `apply_tp_sharding` are per-stage already (per `distensor.graph` README), so this shouldn't happen — confirm by tracing and asserting.
4. **`node.users` order is not guaranteed.** Use set-based checks where order matters. Already handled by `len(users) != 1` guard.

## Not in scope

- Phase 2: attention-shaped graphs (reshape / transpose / matmul / softmax preserving the heads-dim partition). New ADR.
- Fusing residual add inside the col→row block — requires tracking a shared full-tensor and an added sharded tensor, which changes broadcast semantics.
- Fusing dropout — requires TP-wide RNG synchronization.
- User-facing annotations or manual fusion hints.
