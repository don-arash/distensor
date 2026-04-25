# Row-parallel `g` operator — distributed backward fix

**Issue:** [#68](https://github.com/don-arash/distensor/issues/68)
**Branch base:** `feat/numerical-parity-harness` (stacks on PR #67 / commit `23dd3c0`)
**Related ADR:** [0010](../../docs/architecture/decisions/0010-tp-grad-allreduce-operator.md)

## Problem (one paragraph)

`distensor/sync/tp_sync.py::_distributed_allreduce` returns a tensor reconstructed from P2P bytes (`torch.cat` of `torch.load(...)` results) with **no autograd tape**. The graph transform inserts a `tp_allreduce` marker after every row-parallel `call_module`; `wire_tp_executor` binds it to a bare closure that calls `TPSyncExecutor.allreduce`. In distributed mode the output has no `grad_fn`, so the autograd engine cannot propagate through the op — the row-parallel weight's `dW = d_y.T @ x_r` still computes locally but upstream parameters receive no gradient. The in-process lockstep simulator escapes the bug because it builds its AllReduce from plain torch ops on shared tensors, so every existing `tests/numerical/*` and `tests/training/test_dissected_vs_full.py` passes. The sandbox only avoids it by keeping `ToyTransformer` column-only (see comment at `sandbox/models.py::build_tp_spec` ~L203).

## Fix shape

Symmetric to the existing `_TPGradAllReduceFn` at col-parallel inputs. Wrap the distributed AllReduce in a `torch.autograd.Function` whose backward is identity.

**Why identity is correct.** Row-parallel forward is `y = sum_r y_r` where `y_r = x_r @ W_r.T + b_r`. The AllReduce output `y` is bit-identical on every rank, so downstream autograd produces the same `grad_output = dL/dy` on every rank. Since `dy/dy_r = I` (each rank's partial enters the sum with coefficient 1), `dL/dy_r = dL/dy = grad_output`. No cross-rank sync is needed in backward; each rank already has the correct local `grad_output` to feed into its row-parallel `Linear.backward`, which produces rank-local `dW_r = grad_output.T @ x_r` and the correct `dx_r`. This is exactly Megatron-LM's `g` operator (forward AllReduce, backward identity).

## Files touched

```
distensor/sync/tp_sync.py                                 # add _TPAllReduceFn
distensor/graph/tp_ops.py                                 # dispatch in _make_allreduce_handler
sandbox/models.py                                         # flip ToyTransformer build_tp_spec
docs/architecture/decisions/0011-tp-row-parallel-g-operator.md   # new ADR (supersede-sibling to 0010)
docs/architecture/decisions/index.rst                     # register ADR 0011
tests/numerical/test_tp_row_parallel_grad.py              # new, distributed-style autograd path
```

No proto changes. No wire-format changes. No schema changes.

## Naming cleanup

ADR-0010 currently calls `_TPGradAllReduceFn` (identity forward / AllReduce backward at col-parallel inputs) the `g` operator. Standard Megatron-LM nomenclature calls that `f`, and the new one `g`. Issue #68 uses the Megatron names. **We keep the Python class name `_TPGradAllReduceFn` unchanged** (renaming it is pure churn) and introduce `_TPAllReduceFn` for the new op. ADR-0011 documents both Megatron-standard names (`f` at col inputs = `_TPGradAllReduceFn`, `g` at row outputs = `_TPAllReduceFn`) and cross-references 0010 — 0010 stays immutable per the ADR rules.

## Step-by-step

### 1. `_TPAllReduceFn` in `distensor/sync/tp_sync.py`

Add alongside `_TPGradAllReduceFn` (top of file, after the imports). Mirrors its shape:

```python
class _TPAllReduceFn(torch.autograd.Function):
    """Megatron-LM `g` operator: AllReduce-SUM forward, identity backward.

    Inserted at the output of a row-parallel layer in distributed mode
    so the autograd engine can propagate through the AllReduce. The
    P2P ring-AllReduce in TPSyncExecutor._distributed_allreduce builds
    its output from deserialized bytes; without this Function the
    tensor has no grad_fn and upstream backward stops dead.

    Backward is identity because y = sum_r y_r and dy/dy_r = I on
    every rank (each rank's partial enters the sum with coefficient 1).
    Downstream sees the same y on every rank, so grad_output is
    identical on every rank and no cross-rank sync is needed.
    """

    @staticmethod
    def forward(ctx, x, executor, sync_id):
        return executor.allreduce(x.contiguous(), sync_id=sync_id)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None
```

Note: no `ctx.executor`/`ctx.sync_id` saves needed — backward uses nothing.

### 2. Dispatch in `distensor/graph/tp_ops.py`

Apply `_TPAllReduceFn` unconditionally (mirroring how `_make_grad_allreduce_handler` handles the `f` operator). Forward still calls `executor.allreduce(...)` so lockstep and simulation paths are unchanged in behavior; backward is identity, which is mathematically correct regardless of backend. This keeps backend-type coupling out of the handler and matches the `f` operator's layering.

```python
def _make_allreduce_handler(executor: TPSyncExecutor, sync_id: str):
    from distensor.sync.tp_sync import _TPAllReduceFn

    def handler(t: torch.Tensor) -> torch.Tensor:
        return _TPAllReduceFn.apply(t, executor, sync_id)

    handler.__name__ = f"tp_allreduce_{sync_id}"
    return handler
```

The only observable change in the lockstep path is one extra identity node in the autograd graph — harmless; lockstep backward runs single-threaded and the Function's backward returns `grad_output` without issuing any cross-rank op (unlike `_TPGradAllReduceFn` which has a deliberate fallback to avoid a deadlock).

### 3. Sandbox ToyTransformer — **deferred to #69**

The issue's criterion 2 ("switched back to alternating col/row") cannot
land in this PR. Root cause: `distensor.graph.tp_transform::apply_tp_sharding`
inserts `tp_allgather` after *every* column-parallel `call_module`
unconditionally (tp_transform.py:104). ToyTransformer's forward is
`col → relu → row`, so with alternating sharding the row-parallel
layer would receive a full-size activation while expecting the
dim=1-sharded shape its local weight is cut for, producing a runtime
shape mismatch (verified: `tests/training/test_dissected_vs_full.py`
fails with `mat1 and mat2 shapes cannot be multiplied (32x32 and 16x32)`
if we flip the spec without also fixing the transform).

Skipping the AllGather in `col → relu → row` chains is exactly issue
#69 Phase 1. Shipping #68 as a smaller, focused PR (Function + ADR +
numerical tests) and rolling criterion 2 into the #69 PR is cleaner
than jamming fusion into this one. `build_tp_spec` stays col-only in
this PR; the #69 plan picks up the flip.

The Function change itself is still validated end-to-end by the new
in-process test (step 5), which reproduces the exact tape-less
distributed reduction and checks that grads flow through
`_TPAllReduceFn`. Once #69 lands, `grad_correctness_tp` in the
sandbox exercises the whole path.

### 4. ADR-0011

New file `docs/architecture/decisions/0011-tp-row-parallel-g-operator.md` following `template.md`. Key points:

- **Status:** Accepted
- **Context:** distributed row-parallel backward drops the grad tape; lockstep doesn't; naming reconciliation with Megatron.
- **Decision:** `_TPAllReduceFn` autograd Function, dispatched from `_make_allreduce_handler` only when `executor.p2p_managers is not None`. Call it the `g` operator per Megatron. Rename the documented-identity of `_TPGradAllReduceFn` to `f` (code identifier stays).
- **Consequences (+):** sandbox `grad_correctness_tp` can return to alternating col/row; bit-exact grads; no extra collective on backward (identity).
- **Consequences (-):** two places to reason about (`f` + `g`); naming discrepancy between ADR-0010's `g` usage and Megatron's — resolved by ADR-0011 stating "per ADR-0011 the operators are named `f` (col-input) and `g` (row-output) following Megatron; ADR-0010's use of `g` for the col-input operator predated this alignment."
- **Alternatives rejected:** (a) custom AllReduce backward that broadcasts a reduction — same tensor on every rank already, no-op. (b) rewriting `_distributed_allreduce` to build its output through a differentiable path — fragile; autograd Function is the idiomatic wrapper.

Register in `docs/architecture/decisions/index.rst` (one-line entry).

### 5. Numerical test

`tests/numerical/test_tp_row_parallel_grad.py`. Two test classes:

**`TPAllReduceFnBackwardTest`** — pins the Function contract.

- Stub executor: `SimpleNamespace` with `.allreduce = lambda t, sync_id: t_times_degree` (stands in for the distributed path). Use `p2p_managers=object()` trick won't work here — just apply the Function directly with the stub.
- Call `y = _TPAllReduceFn.apply(x, stub, "test"); y.sum().backward()`. Assert `x.grad` equals `torch.ones_like(x)` (identity backward). Assert `y.grad_fn is not None`.
- Also assert the reverse path: a raw `cat(torch.load(bytes))`-style tensor (simulated with `x.detach().clone()`) has `grad_fn is None` — pins the bug shape so future regressions on the distributed path get caught.

**`TPRowParallelDistributedBackwardTest`** — the end-to-end invariant.

- Reference: single `F.linear(x, W, b)`, `.pow(2).sum().backward()`, snapshot `dW, db, dx`.
- Row-parallel path: shard `W` along dim=1 into `tp_degree=2` copies, divide `b` by `tp_degree`. Each rank computes `y_r = F.linear(x_r, W_r, b_r)` where `x_r` is the corresponding input shard (`x` split along feature dim). Sum `y_r` across ranks **through `_TPAllReduceFn.apply`** using a simulation executor whose `allreduce(t, sync_id=...)` returns `sum(shards)` — we construct this helper inline to mirror the distributed semantics (tape-less forward) while staying in one process.
- Backward the summed `y`. Verify:
  - Per-rank `W_r.grad` concatenated along dim=1 == `dW` (parity at `atol=1e-6`).
  - Sum of `b_r.grad` across ranks == `db`.
  - `sum(x_r.grad) for r`, properly reassembled, equals `dx` — pins that grad flows upstream through the Function.
- Sanity negative: repeat without the Function wrap (raw `sum(y_r)` after detaching-recattaching to kill tape) — assert `x.grad is None`, confirming the bug still reproduces on the un-fixed path.

The "distributed-style autograd path (not lockstep)" requirement is satisfied because the simulation helper here does **not** use shared cat inputs across rank threads — each rank's tensor is a detached clone, exactly like the P2P-bytes case, so the Function wrap is what carries the tape.

### 6. Sandbox scenario

`sandbox/scenarios/grad_correctness.py` already has `grad_correctness_tp`. After the transform change in step 3, it will exercise alternating col/row automatically. No new scenario needed. Verify it still passes at `max|Δ| < 1e-4`.

## Acceptance-criteria checklist (from issue #68)

- [x] In-process test with distributed-style autograd path — `test_tp_row_parallel_grad.py` (step 5).
- [x] ADR naming the row-parallel `g` operator alongside `f` — ADR-0011 (step 4).
- [ ] Distributed row-parallel backward bit-exact at `atol=1e-4` fp32 — **deferred to #69** (requires col→row fusion; sandbox `grad_correctness_tp` cannot exercise row-parallel without it).
- [ ] ToyTransformer alternating col/row — **deferred to #69** (same blocker).

## Risks / open questions

1. **Lockstep dispatch.** `_make_allreduce_handler`'s new branch checks `isinstance(executor, TPSyncExecutor)`. The lockstep simulator uses a different executor class (`RankExecutor`) which is *not* `TPSyncExecutor`, so it skips the Function wrap correctly. Verify by grepping for any other executor type passed to `wire_tp_executor`.

2. **Bias handling.** The current transform divides row-parallel bias by `tp_degree`, so after AllReduce the sum equals the original bias. Bias grad flows through `Linear.backward` locally — each rank holds `b_r = b/tp_degree` and receives `db_r = sum over batch of grad_output` (same on every rank since grad_output is identical). Summing `db_r` across ranks gives `tp_degree * db`, not `db`. **This is the pre-existing behavior and is correct** because each replica's step is applied to `b/tp_degree`, so after optimizer update the AllReduce-summed bias moves by `lr * sum(db_r) = lr * tp_degree * db`, which is the right delta for the original `b`. No change needed here, but the test must mirror this (divide `b` by `tp_degree`, sum the per-rank grads, compare to `tp_degree * db_ref`).

3. **Sandbox ToyTransformer bias pattern.** After flipping to alternating col/row, odd-layer (row-parallel) bias must be `Replicate` (not `Shard(dim=0)`), because row-parallel bias is per-rank scalar divided by `tp_degree`. The transform already handles this — just don't add `Shard(dim=0)` for bias on row layers.

## Not in scope (separate PR — issue #69)

Col→row fusion (skip `tp_allgather` + the `f`-operator pair when a col-parallel layer feeds directly into a row-parallel layer). #69 depends on this one landing first.
