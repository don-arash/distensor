# ADR 0016: Fail-Stop Failure Model

- **Status:** Accepted
- **Date:** 2026-04-25
- **Deciders:** core / hub

## Context

Training across heterogeneous consumer compute means worker loss
(crashes, network partitions, evictions) is the common case, not the
exception. Two recovery models are defensible:

- **Fail-stop:** the run aborts on any worker loss; recovery is
  checkpoint-and-restart with a fresh allocation.
- **In-run elastic recovery:** a replacement worker rejoins mid-run,
  receiving consistent param/optimizer state from peers without
  losing progress.

Elastic recovery requires consistent cross-rank state hand-off. With
ZeRO-3 ([ADR-0013](0013-zero3-sharding-and-reducescatter-dp-path.md))
each surviving rank holds a different shard of optimizer state; with
TP, the replacement also needs the right column/row of every weight;
with PP, it needs the right stage. Synchronizing all of that against
heterogeneous workers mid-step is a substantial control-plane project.

## Decision

1. **Fail-stop.** A worker becoming unreachable aborts the run.
2. **Heartbeat-driven liveness.** Workers send heartbeats to the hub
   via the `Heartbeat` RPC implemented in
   `distensor/hub/services/mesh.py`. The hub tracks heartbeat
   timestamps in the node registry. The pool client manager
   (`distensor/hub/connections.py`) uses a worker `heartbeat` probe
   for connection health.
3. **Lease sweep.** Allocations carry a `lease_expires_at` and a
   background sweeper (`MeshService.expire_stale_leases`) returns
   workers whose lease elapsed without renewal back to `idle`.
4. **Recovery is checkpoint-and-restart.** The trainer restarts from
   the most recent checkpoint with a fresh allocation. The runbook
   `docs/runbooks/fault-management/recovery.rst` documents the user
   procedure.
5. **Non-goal: in-run elastic recovery.** Worker hot-swap during a
   running step is explicitly out of scope and tracked for a future
   ADR if/when we tackle it.

## Consequences

### Positive

- Hub state machine is small: a worker is `idle`, `busy`, or gone.
  No partial-membership states, no resharding-mid-step protocol.
- Run-level semantics are deterministic and easy to reason about —
  either the run completed on the original mesh or it didn't.
- Plays cleanly with [ADR-0007](0007-unified-rank-assignment.md):
  ranks are assigned once at allocation; they don't churn within a
  run.

### Negative

- Work is lost between checkpoints. Trainers must size checkpoint
  cadence against tolerable loss-on-failure, which competes with
  checkpoint I/O cost.
- A single transient worker hiccup kills a long run. Operators
  mitigate with retry policies at the run level, not within it.
- We give up on the "10000 spot VMs, lose half, keep going"
  story until in-run elasticity is addressed.

### Neutral

- Heartbeat TTL and sweep cadence are configuration knobs in
  `MeshService`, not hardcoded protocol invariants. Tightening or
  loosening them is a config change, not an ADR change.
- Trainer-side checkpoint format is orthogonal to this decision; see
  `distensor/hub/services/checkpoint.py` for the storage path.

## Alternatives considered

- **In-run replacement worker hot-swap.** Rejected at this stage:
  needs consistent param/optimizer-state hand-off across
  heterogeneous workers, plus hub-side mesh-mutation protocol, plus
  ZeRO-3 reshard. Deferred to a future ADR.
- **Partial-failure forward (continue with surviving ranks).**
  Rejected: silently changing the effective DP/TP/PP degree
  mid-step is indistinguishable from data corruption at our
  consistency guarantees, and would invalidate gradient averaging.
- **Cooperative draining (workers signal "leaving" before they
  go).** Useful, but doesn't help the unannounced-failure case which
  dominates on consumer compute. Orthogonal — we may add it as a
  shutdown hook without changing this decision.

## References

- Code: `distensor/hub/connections.py`
  (`NodeConnectionPool`, heartbeat probe).
- Code: `distensor/hub/services/mesh.py`
  (`MeshService`, `Heartbeat`, `expire_stale_leases`).
- Code: `distensor/hub/registry/mesh_leases.py` (lease store).
- Code: `distensor/node/server.py` (worker `_heartbeat_loop`).
- Runbook: `docs/runbooks/fault-management/recovery.rst`.
- Related ADRs: [0007](0007-unified-rank-assignment.md).
