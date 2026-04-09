# Implement ZeRO-1 and ZeRO-2 optimizer strategies

**Priority:** High
**Component:** `distensor/optim/`, `distensor/node/shard.py`
**Labels:** `feature`, `optimizer`, `distributed`

## Problem

`ZeRO1Strategy` and `ZeRO2Strategy` are registered in the optimizer algorithm registry (`training/algorithms/optimizer.py:187-188`) and their `plan()` methods produce valid `OptimizerPlan` dataclasses, but there is **no execution code** backing them. `distensor/optim/` contains `zero3.py` only.

If a user selects `optimizer_strategy="zero1"` or `"zero2"`, the compile phase succeeds (plan metadata is generated), but worker-side execution will either silently fall through to classic DP behavior or crash, depending on how `_process_sync` interprets the strategy string.

## Context

ZeRO (Zero Redundancy Optimizer) is a family of three stages:
- **ZeRO-1**: Optimizer state partitioned across DP ranks. Gradients AllReduced. Params replicated.
- **ZeRO-2**: Optimizer state + gradients partitioned. Gradients ReduceScattered. Params replicated.
- **ZeRO-3**: Everything partitioned (already implemented in `optim/zero3.py`).

ZeRO-1 and ZeRO-2 are lower memory savings but also lower communication overhead than ZeRO-3 — they're the right default for many workloads.

## Requirements

### ZeRO-1

- Optimizer state (momentum, variance for Adam) partitioned across DP ranks
- Gradients: standard AllReduce (same as classic DP)
- After optimizer step: AllGather updated params from each rank's shard
- No change to forward/backward path

### ZeRO-2

- Optimizer state partitioned (same as ZeRO-1)
- Gradients: ReduceScatter (each rank gets its gradient shard)
- After optimizer step: AllGather updated params
- No change to forward/backward path

### Shared

- `ModelShard` creates the appropriate shard handle when `optimizer_strategy` matches
- Worker-side `_process_sync` dispatches to the correct collective
- State dict save/load for checkpointing

## Acceptance criteria

- [ ] `distensor/optim/zero1.py` — `Zero1ShardHandle` with partitioned optimizer state + AllReduce grads + AllGather params
- [ ] `distensor/optim/zero2.py` — `Zero2ShardHandle` with partitioned state + ReduceScatter grads + AllGather params
- [ ] `node/shard.py` creates the correct handle based on `optimizer_strategy`
- [ ] `node/services/compute.py` `_process_sync` routes ZeRO-1/2 correctly
- [ ] Unit tests for each handle (modeled on `tests/optim/test_zero3.py`)
- [ ] Sandbox scenario with `optimizer_strategy="zero1"` and `"zero2"` trains successfully
- [ ] Memory usage: ZeRO-1 < classic DP optimizer memory, ZeRO-2 < ZeRO-1

## Files to touch

- `distensor/optim/zero1.py` — new
- `distensor/optim/zero2.py` — new
- `distensor/optim/__init__.py` — export new handles
- `distensor/node/shard.py` — routing logic for ZeRO-1/2
- `distensor/node/services/compute.py` — `_process_sync` dispatch
- `tests/optim/test_zero1.py`, `tests/optim/test_zero2.py` — new
- `sandbox/scenarios/` — add ZeRO-1/2 scenarios

## References

- Rajbhandari et al., "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models" (2020)
- Existing ZeRO-3: `distensor/optim/zero3.py`
- Algorithm registry: `distensor/training/algorithms/optimizer.py:115-157`
- Plan context: `plan/rework/thought-checkpoints.md` checkpoint 5 "What to do next"
