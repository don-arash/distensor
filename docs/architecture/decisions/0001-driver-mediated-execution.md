# ADR 0001: Driver-mediated execution

- **Status:** Accepted
- **Date:** 2025-03-01
- **Deciders:** core team

## Context

Distributed training frameworks typically centralize orchestration either in
the workers (all-peer SPMD, e.g. `torchrun`) or in a scheduler that owns the
training loop (e.g. Ray Train, SageMaker). disTensor targets heterogeneous
consumer compute behind NAT, where the hub cannot be on the critical path of
every iteration without becoming a bottleneck, and users need a loop they can
step through a debugger.

## Decision

The **user's process is the driver**. It:

1. Owns the training loop, data pipeline, and logging.
2. Calls `Trainer.run(...)` which issues `ExecuteCommand` streaming RPCs to
   workers.
3. Receives results and drives the next step.

Workers execute forward/backward/optimizer commands and synchronize **directly
peer-to-peer** for tensor transfers (TP AllReduce, PP hand-off, DP gradient
sync). The hub coordinates topology and lifecycle but is not on the per-step
critical path.

## Consequences

### Positive

- Users get a Python loop they can `pdb` into — same mental model as
  single-host PyTorch.
- Hub scales sub-linearly with workers; a 128-worker job and an 8-worker job
  put similar load on the hub.
- Data loading runs on the user's machine, so datasets never need to be
  uploaded or pre-sharded to workers.

### Negative

- The driver is a single point of failure for the training loop. If the
  user's laptop goes to sleep mid-epoch, the run stalls.
- Driver-to-worker latency is now on the critical path. LAN/WAN latency
  between user and workers directly impacts step time.
- Harder to support "submit and walk away" semantics without wrapping the
  driver in a managed process (future work: headless driver mode).

### Neutral

- Loss computation, metric collection, and callbacks all run in the driver
  process — observability is local-first by default.

## Alternatives considered

- **Worker-owned SPMD (`torchrun` model)** — rejected: every worker would
  need the dataset and the orchestration logic; heterogeneous topology
  becomes painful.
- **Hub-owned loop** — rejected: puts the hub on the per-step path and forces
  data movement through the hub.

## References

- Code: `distensor/training/trainer.py`, `distensor/node/services/compute.py`
- Architecture: [Overview](../system-design/overview.rst),
  [Execution Modes](../system-design/execution-modes.rst)
