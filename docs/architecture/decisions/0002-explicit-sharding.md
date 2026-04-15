# ADR 0002: Users declare sharding explicitly

- **Status:** Accepted
- **Date:** 2025-03-10
- **Deciders:** core team

## Context

Most distributed-training systems attempt automatic partitioning —
heuristics, cost models, or compiler passes that decide DP/TP/PP boundaries
and tensor shard dims. These choices are opaque, fail at scale edges, and
break silently when the user swaps models or hardware.

disTensor's users are assumed technical (they already reason about
parallelism). We value a predictable, debuggable system over a "magic" one.

## Decision

Users supply two explicit objects to `DistributedModel`:

1. **`StageMapping`** — which module names go on which pipeline stage.
2. **`ShardingSpec`** — which parameters are sharded along which dim (`Shard(dim=N)`)
   versus replicated (`Replicate()`).

`DistributedModel.__init__` validates both at construction time against the
actual model: every module must be covered exactly once, shard dims must
divide by `tensor_parallel`, the computed `total_workers` must match the
mesh. Errors surface immediately, not 20 minutes into a run.

## Consequences

### Positive

- Validation is fail-fast. Misconfiguration can't produce silent correctness
  bugs.
- Sharding logic is reviewable in user code — no hidden decisions.
- Model-specific tricks (non-uniform stage depth, fused QKV, etc.) are
  expressible without working around a heuristic.

### Negative

- Users must understand Megatron-style column/row parallelism to write a
  `ShardingSpec` for attention. We partially mitigate this with
  `plan_and_allocate`, which picks DP/TP/PP from a `ModelSpecs` but does
  **not** fill in the `ShardingSpec`.
- No out-of-the-box support for unknown architectures; every model needs a
  spec file.

### Neutral

- We carry a small library of reference specs for common transformer shapes,
  but the user always has to opt in.

## Alternatives considered

- **Auto-partition via FX / cost model** — rejected: unreliable for
  non-standard architectures; the decisions are hard to inspect.
- **Config-only sharding (YAML)** — rejected: the spec needs to reference
  Python types (`Shard`, `Replicate`) and glob module names; code is more
  honest than a DSL.

## References

- Code: `distensor/nn/sharding/`, `distensor/nn/distributed_model.py`
- Runbook: [Model setup](../../runbooks/training-lifecycle/model-setup.rst)
- Architecture: [Model distribution](../training-stack/model-distribution.rst)
