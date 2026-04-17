# ADR 0007: Unified Worker-to-Position Rank Assignment

- **Status:** Proposed
- **Date:** 2026-04-17
- **Deciders:** @don-arash

## Context

disTensor maps an ordered list of workers onto a 4D parallelism grid
(DP × PP × TP × SP). The mapping is **load-bearing for correctness**:
it determines which workers are peers in each collective (TP AllReduce,
PP send/recv, DP gradient sync), which in turn determines whether
gradients combine with the intended replicas, whether activations flow
to the correct pipeline stage, and whether the model converges to
anything meaningful at all. A one-off error in the decomposition
silently trains a different model than the user asked for.

Today, three independent code paths assign ranks:

1. **Trainer / worker side** — `WorkerTopology.from_worker_ids`
   (`distensor/sync/groups.py:229-271`). Used by `Trainer`, `DistributedModel`,
   and `SyncCoordinator` to map compiled worker IDs to positions. Uses a
   row-major decomposition where TP varies fastest:

   ```python
   tp_rank  = i %  tp
   pp_stage = (i // tp) % pp
   dp_rank  = i // (tp * pp)
   ```

2. **Hub side** — `TopologyRegistry.assign`
   (`distensor/hub/registry/topology.py:207-271`). Used by the hub's
   `SyncService` and standalone-mode orchestration. Expresses the same
   mapping as nested loops:

   ```python
   for dp in range(dp_degree):
       for pp in range(pp_degree):
           for tp in range(tp_degree):
               for sp in range(sp_degree):
                   ...  # idx increments in this order
   ```

3. **Cloud side** — `AllocationService.request_allocation`
   (`distensor/cloud/services/allocation.py:187-215`). Writes
   `Allocation` rows to Postgres. Currently **hardcodes** `tp_rank=0,
   pp_rank=0` and uses `dp_rank=i`, regardless of the requested
   topology.

Paths 1 and 2 produce identical mappings (TP fastest, then PP, then DP,
then SP) — confirmed by running both for `dp=2, tp=2, pp=2` and
`dp=2, tp=3, pp=2`. But the fact that they are two independent
implementations of the same formula is itself a drift hazard: a
well-meaning change to either one silently desyncs the fabric.

Path 3 has never been correct for anything beyond pure DP. Multi-D
parallelism requested through the cloud API gets uniform `tp=0, pp=0`
on every worker, which then conflicts with whatever the trainer or hub
computes from the same worker list. No current scenario exercises this
(all shipped sandbox scenarios run through the trainer-local path), so
the divergence is currently latent — but it is in the training
critical path the moment anyone submits a 3D run through the cloud
HTTP API.

## Decision

1. **Canonical formula.** Worker index → `(dp_rank, pp_rank, tp_rank, sp_rank)`
   is row-major with innermost-to-outermost: SP fastest, then TP, then PP,
   then DP. For the common `sp=1` case this reduces to:
   `tp_rank = i % tp; pp_rank = (i//tp) % pp; dp_rank = i // (tp*pp)`.
   The principle is **locality for the highest-bandwidth collective**:
   TP AllReduce sits on the training critical path (sub-millisecond
   budget), so workers in the same TP group get adjacent indices and,
   under any reasonable sort key, adjacent placement.

2. **One implementation.** A new helper in `distensor/core/topology.py`
   exposes `decompose_rank(index, dp, tp, pp, sp=1) -> (dp, pp, tp, sp)`
   and its inverse `compose_rank(...)`. Both are pure, tested, and
   ~10 lines. Every caller — trainer, hub, cloud — delegates to this
   helper. No caller open-codes the decomposition.

3. **Deterministic worker ordering.** Before calling `decompose_rank`,
   the caller sorts candidate workers by a stable, locality-aware key
   (`(region, gpu_type, node_id)` where available, `node_id` otherwise).
   The sort must be deterministic across runs so that rerunning an
   allocation on the same worker pool produces the same assignment.

4. **Cloud consumes the contract.** `AllocationConstraints` gains
   explicit `data_parallel`, `tensor_parallel`, `pipeline_parallel`,
   and (optionally) `sequence_parallel` fields, and the HTTP request
   schema is updated to carry them. `AllocationService` validates
   `dp*tp*pp*sp == worker_count` and raises `InvalidTopologyError`
   (new, in `distensor/core/exceptions.py`) if they disagree. It then
   calls `decompose_rank` instead of hardcoding zeros.

5. **Hub consumes the contract.** `TopologyRegistry.assign`'s nested
   loops are replaced with a single pass over `decompose_rank`. The
   external signature does not change.

6. **Worker consumes the contract.** `WorkerTopology.from_worker_ids`'s
   modular arithmetic is replaced with a single pass over
   `decompose_rank`. The external signature does not change.

## Consequences

### Positive

- Cloud-path 3D training becomes correct for the first time.
  `AllocationService` stops producing topologies that disagree with
  what workers compute from the same ID list.
- Future changes to the decomposition (e.g. to reserve the 0-index for
  a coordinator role, or to interleave differently for an NVLink group)
  happen in exactly one place. The drift hazard goes away.
- `decompose_rank` is trivially unit-testable against the reference
  formula; a single parametrized test covers every caller's correctness.
- Deterministic sort means a re-allocation on the same pool produces
  the same ranks — so a worker that re-registers after a flap goes back
  to its previous slot, and resumed training does not silently shuffle
  replicas.

### Negative

- Small public-API additive change: `AllocationConstraints` gains
  required topology degrees. Callers that submit `AllocationRequest`
  with only `worker_count` will need to also supply `dp/tp/pp`. In
  practice this affects only sandbox seed scripts and future HTTP API
  consumers; no current trainer code submits topology through the
  cloud HTTP surface.
- Shared helper = shared blast radius. A bug in `decompose_rank`
  breaks the fabric in all three places at once. The compensating
  control is that the helper is tiny (≤15 lines) and the mapping is
  mathematically checkable.

### Neutral

- SP (sequence parallel) is included in the formula but defaults to
  `sp=1`. Supporting `sp>1` end-to-end is out of scope for this ADR —
  the `WorkerTopology` model would have to gain an `sp_rank` field to
  match the hub and cloud schemas. Tracked as follow-up.
- The `hub/registry/topology.py` `TopologyRegistry` API remains
  useful (it tracks job→assignment mapping for the standalone hub
  path). Only its internal decomposition moves to the shared helper.

## Alternatives considered

- **Leave cloud as DP-only and document the limitation.** Reject. The
  product roadmap and the mesh proto both promise arbitrary 4D topology
  allocation. Shipping with "cloud-submitted runs can only do DP"
  silently contradicts the interface.
- **Canonicalize on the hub formula (nested loops) and delete the
  worker modular form.** Cosmetic only — they produce identical
  mappings. Picking the modular form for the canonical
  implementation is marginally cleaner because it's O(1) per index and
  reads like the mathematical identity. The nested-loop form remains
  a valid way to *iterate*, so we leave it as an implementation
  choice in any caller that iterates.
- **Canonicalize with DP fastest (NVLink-in-DP pattern).** Reject for
  now. TP has a tighter latency budget than DP (ms vs tens of ms) and
  benefits more from adjacency. If we later build a placement engine
  that knows NVLink topology, it should decide locality above the
  rank-decomposition layer, not inside it.
- **Per-caller custom decomposition (shard-aware, region-aware, etc.).**
  Reject. The whole point is that all three call sites agree. Any
  placement intelligence (capability scoring, region preference,
  locality hints) lives in the *worker sort order* that feeds into
  `decompose_rank`, not in three divergent index functions.

## References

- Code:
  - `distensor/sync/groups.py:257-261` (current worker formula)
  - `distensor/hub/registry/topology.py:244-257` (current hub formula)
  - `distensor/cloud/services/allocation.py:196-198` (current cloud stub)
  - `distensor/nn/distributed_model.py:546`, `distensor/training/trainer.py:370,545`,
    `distensor/sync/coordinator.py:457` (worker-side callers of
    `WorkerTopology.from_worker_ids`)
  - `distensor/hub/services/sync.py:137`, `distensor/hub/server.py:364`
    (hub-side callers of `TopologyRegistry.assign`)
- Issue: item #14 in `plan/thoughts/claimed_vs_wired_audit.md`
  §"2026-04-17 follow-up".
- Related ADRs: `0001-driver-mediated-execution`, `0003-hub-cloud-split`.
