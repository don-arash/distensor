# ADR 0013: ZeRO-3 Sharding and ReduceScatter on the DP Path

- **Status:** Accepted
- **Date:** 2026-04-25
- **Deciders:** core / training-stack

## Context

Standard data parallelism replicates the full model, gradients, and
optimizer state on every DP rank and reconciles via AllReduce on grads.
For the heterogeneous consumer-compute target (see
`docs/architecture/system-design/context.rst`) optimizer-state memory is
often the binding constraint: an Adam state for an N-parameter model
costs roughly 8N bytes in fp32 on top of the parameters themselves.
ZeRO-3 (Rajbhandari et al., 2020) shards parameters, gradients, and
optimizer state across DP ranks so each rank holds only `1/N` of each.
We needed a path to integrate it without reworking the existing
[ADR-0011](0011-tp-row-parallel-g-operator.md) DP/TP collective layering.

## Decision

1. **Flat-buffer + per-stage handle.** A single `Zero3ShardHandle`
   (`distensor/optim/zero3.py`) flattens every parameter of one stage
   into one contiguous buffer and shards that buffer at the DP-group
   level. Per-tensor handles were rejected; the flat layout is what
   makes a single ReduceScatter and a single AllGather sufficient.
2. **ReduceScatter, not AllReduce, on the DP path.** Gradient
   reconciliation uses `ring_reducescatter`
   (`distensor/sync/ring_reducescatter.py`). Each rank ends up with the
   reduced gradient slice for the param shard it owns — no rank ever
   holds the full averaged gradient.
3. **Materialize-on-demand.** `Zero3ShardHandle.materialize()` performs
   a DP AllGather to reconstruct the full param buffer before
   forward/backward; `release()` frees it after. The full buffer is
   transient.
4. **Adam / AdamW only.** `create_optimizer` raises
   `ConfigurationError` for any other optimizer. SGD-style training
   continues to use the standard AllReduce path
   (`distensor/optim/grad_sync.py`).
5. **Requires DP > 1.** Sharding is undefined for DP=1; callers fall
   back to the replicated path.

## Consequences

### Positive

- Optimizer-state memory drops to `~1/dp_degree` per rank. Unlocks
  larger models on the same worker pool.
- Gradient memory peak is also `1/dp_degree` (each rank only ever
  materializes its slice after ReduceScatter).
- Layered cleanly above the existing collective primitives —
  ReduceScatter and AllGather already exist for the TP path; ZeRO-3
  reuses them on the DP group.

### Negative

- Two collectives per step on the DP path (AllGather to materialize +
  ReduceScatter on grads) instead of one AllReduce. Net traffic is
  the same, but the latency of two rounds is higher than one.
- Restricted optimizer set. Adding SGD requires designing a separate
  state-sharding scheme (no per-parameter momentum buffer in the
  current handle).
- Flat buffer means non-leaf parameter views and parameter groups with
  heterogeneous hyperparameters need extra plumbing (one handle per
  group).

### Neutral

- Activation memory is unchanged — ZeRO-3 shards parameters and
  optimizer state, not activations. SP/CP would address activations.
- DP=1 fast path remains the standard AllReduce-on-grads loop.

## Alternatives considered

- **Flat AllReduce + per-rank optimizer slicing (ZeRO-1 / ZeRO-2).**
  Rejected: shards optimizer state but every rank still materializes
  the full gradient and parameter — the activation/grad peak that
  motivates ZeRO-3 is unaddressed.
- **Per-tensor `Zero3ShardHandle` (one handle per `nn.Parameter`).**
  Rejected: bookkeeping overhead grows with parameter count and the
  collective path becomes one round-trip per tensor instead of one
  round-trip per stage. Flat buffers are how DeepSpeed and FSDP both
  ship.
- **Defer ZeRO-3 entirely; rely on TP for memory relief.** Rejected:
  TP needs NVLink/InfiniBand for good performance (see Production
  Notes), which the consumer-worker target lacks.

## References

- Code: `distensor/optim/zero3.py`
  (`Zero3ShardHandle`, `ParamShardSpec`, `materialize`, `release`,
  `create_optimizer`).
- Code: `distensor/sync/ring_reducescatter.py` (`ring_reducescatter`).
- Code: `distensor/optim/grad_sync.py` (replicated AllReduce path).
- Reference: Rajbhandari et al., "ZeRO: Memory Optimizations Toward
  Training Trillion Parameter Models" (2020).
- Related ADRs: [0011](0011-tp-row-parallel-g-operator.md).
