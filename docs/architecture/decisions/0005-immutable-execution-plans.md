# ADR 0005: ExecutionPlan is immutable after compilation

- **Status:** Accepted
- **Date:** 2025-04-20
- **Deciders:** core team

## Context

The `Trainer` takes a `DistributedModel`, a topology, pipeline schedule,
optimizer strategy, and comm algorithm selections, then runs thousands of
iterations against them. If any of those can change between steps, the
resulting bugs are nearly impossible to reason about — a sharding spec that
mutates mid-run, a pipeline schedule that silently re-selects itself, etc.

## Decision

At the start of a run, the trainer compiles an `ExecutionPlan` that freezes:

- Topology (`WorkerTopology`: DP × TP × PP grid, SP reserved).
- Pipeline schedule (`GPipe` / `1F1B` / `Interleaved`).
- Optimizer strategy (classic DP / ZeRO-3).
- Comm algorithms (ring / tree / butterfly, compression toggles).
- Stage mapping and sharding spec.

The plan is then:

- **Validated fail-fast** — all preconditions checked before the first step.
- **Immutable** — dataclass with frozen fields; any reconfiguration requires
  a new plan and a new run.
- **Replayable** — the same plan on the same topology produces the same
  per-step comm pattern, which makes debugging deterministic.

## Consequences

### Positive

- Bug reports reduce to "plan + step N" — no hidden state drift.
- Trainer loop has zero conditionals against config; all branching is done
  at compile time.
- Enables future ahead-of-time analysis (bubble estimation, allocation
  feasibility) on the plan object.

### Negative

- No in-flight adaptation: switching pipeline schedules mid-run (e.g. from
  GPipe to 1F1B as memory pressure changes) requires stopping and
  recompiling.
- Users can't hot-swap optimizer strategy. ZeRO-3 ↔ classic DP needs a run
  restart.

### Neutral

- Checkpointing stores the plan alongside weights, so resume rebuilds the
  same plan.

## Alternatives considered

- **Mutable config object** — rejected: invites subtle drift bugs.
- **Plan rebuilt per epoch** — rejected: no observed benefit and doubles
  validation cost.

## References

- Code: `distensor/training/plan.py`, `distensor/training/compiler.py`
- Architecture: [Training module](../training-stack/training-module.rst)
