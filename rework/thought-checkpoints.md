# Training rework — thought checkpoints

This document is a running log of design observations + proposed direction for `distensor/training`.
What I found in distensor/training today (and why it feels “non-compiled”)
Training driver responsibilities are spread across multiple layers:
Trainer.train_step() does microbatching + chooses distributed vs local execution.
PipelineScheduler.execute_forward_backward() drives PP (GPipe / simplified 1F1B).
DistributedModel.forward_backward() is also a (second) “driver” that can call the scheduler.
Worker-side ComputeServiceImpl + ModelShard actually execute forward/backward and TP sync.
DP/TP/PP group semantics are modeled correctly in distensor.sync.groups.WorkerTopology, but the scheduler doesn’t use it. It builds stage -> [workers] and mixes different dp_rank and tp_rank at the same stage.
This makes DP semantics incorrect/unclear (it forwards the same microbatch to all dp_ranks), and TP semantics ambiguous (it assumes stage outputs are “replica-equivalent” and picks the first output).
Sync points are happening in multiple places:
TP sync patterns are constructed in ShardLoader, but there’s duplicate TP-pattern/config logic in PipelineScheduler (and another helper in node/server.py).
DP sync is triggered by Trainer, but worker-side it’s currently a local scaling simulation, not a true allreduce.
PP transfer is implicitly “where the scheduler calls RPCs”; there’s no explicit barrier model.
How I’d improve the design (reusing parent modules)
1) Make a compiler-like ExecutionPlan the source of truth
Introduce an internal “compile once → execute repeatedly” split:
Compile: convert hub topology → WorkerTopology, attach TP sync points from TensorParallelSpec, decide DP batch partitioning + pipeline schedule (1F1B/GPipe), and emit an explicit step IR (ForwardOp, BackwardOp, DPAllReduceOp, OptimizerStepOp, BarrierOp, …).
Execute: a single runtime function consumes the plan and issues worker RPCs in the plan’s order.
This directly reuses:
Group semantics: distensor.sync.groups.WorkerTopology
Central comm orchestration: distensor.sync.coordinator.SyncCoordinator
Planning inputs (for future auto decisions): distensor.nn.analysis, distensor.nn.partition_plan, distensor.mesh.feasibility, distensor.mesh.cost, distensor.profiling.recommendations
2) Enforce a single distributed “forward_backward” entry point
Distributed runs: Trainer.train_step() becomes the only entry point (calls runtime).
Local-only/testing: DistributedModel.forward_backward() remains, but stops being a distributed orchestrator.
This removes the current “3 drivers + worker ops” situation and gives you one place to reason about ordering + barriers.
3) Make TP vs DP vs PP groups explicit everywhere
Training code should never operate on “workers at stage” without specifying which dp replica and which group:
TPGroup(dp_rank, pp_stage) for TP collectives inside a stage
PPStage(dp_rank, stage_id) for stage-to-stage transfers
DPGroup(tp_rank, pp_stage) for gradient allreduce at step boundary
4) Remove duplicate TP-sync config logic
Keep TP sync pattern generation/config in one place (best candidate: ShardLoader, since it already sends TP config during shard load). Drop the scheduler’s duplicate TP config helpers.
Notes on your specific concerns
(1) Training driver decisions (TP split, shard assignment, schedule + 1F1B):
Shard assignment: already cleanly belongs in ShardLoader + hub topology.
TP split “how much to break”: today it’s entirely user-driven via TensorParallelSpec + ParallelConfig.tensor_parallel. There’s no auto-tuning; the compiler approach is the right home for adding it later, using existing mesh/ + profiling/ utilities.
1F1B: current implementation is simplified; a plan/IR is the cleanest path to a correct dependency-driven schedule.
(2) Multiple forward_backward + scattered syncs: unify under Trainer.train_step() + explicit plan barriers.
(3) TP groups vs DP groups: adopt WorkerTopology in training/scheduling so it’s impossible to accidentally mix ranks.

## 2025-12-29 — checkpoint 1: map current control flow & pain points

### What drives training today (end-to-end)

- **Topology assignment / worker selection**
  - `distensor.training.trainer.Trainer._assign_topology_from_hub()` requests a topology from the hub (`hub.sync.assign_topology`) using `ParallelismConfig(data_parallel, tensor_parallel, pipeline_parallel)`.
  - Result is stored as a hub-side `TopologyAssignment` (positions include `dp_rank`, `tp_rank`, `pp_stage`) and mirrored locally in `Trainer`.

- **Shard assignment / model load**
  - `Trainer._load_model_shards()` creates `training.shard_loader.ShardLoader` and sends `LoadShardRequest` to each worker for its `pp_stage`.
  - **TP sync config** and **DP sync config** are built here and sent to each worker:
    - TP: `ShardLoader._build_tp_sync_config_for_worker()` uses `detect_tp_sync_points(TensorParallelSpec)` to generate per-layer sync patterns, and sets peer endpoints for other `tp_rank` within `(dp_rank, pp_stage)`.
    - DP: `ShardLoader._build_dp_sync_config_for_worker()` sets peer endpoints for other `dp_rank` within `(tp_rank, pp_stage)`.

- **Pipeline schedule execution**
  - `Trainer._setup_workers()` creates `training.scheduler.PipelineScheduler` from topology + gRPC clients.
  - `Trainer.train_step()` splits the batch into microbatches and calls:
    - Distributed path: `PipelineScheduler.execute_forward_backward(micro_batches, micro_labels)`
    - Local fallback: `DistributedModel.forward_backward(batch, labels)`

- **DP sync + optimizer step**
  - Distributed path: `Trainer._distributed_optimizer_step()` sends two commands to each worker:
    - `SyncGradients` (intended DP allreduce)
    - `OptimizerStepCommand` (local optimizer update per worker shard)
  - Worker-side, `node/services/compute.py::_process_sync()` **currently only scales gradients locally** (simulates DP sync).

### Where “TP degree / tensor split” is decided today

- `ParallelConfig.tensor_parallel` decides **how many TP workers per stage**.
- The *semantics* of how parameters are sharded + where TP reductions occur is entirely user-driven via `TensorParallelSpec` (required when `tp > 1`).
- There is **no automatic TP split decision** in `training/` today. Some relevant primitives for future automation exist:
  - `distensor.nn.analysis` + `graph/` for per-stage compute/memory estimates.
  - `distensor.mesh.feasibility` / `mesh.cost` / `profiling.recommendations` for feasibility + “which parallelism should I choose” style heuristics.

### Current “forward_backward” entry points (duplication)

There isn’t a single global entry point; there are several layers doing “fwd+bwd” in different ways:

- `Trainer.train_step()` does microbatching + picks **distributed** vs **local** execution.
- `DistributedModel.forward_backward()` also accepts an optional `PipelineScheduler`, and has its own local/remote switching.
- `PipelineScheduler.execute_forward_backward()` drives PP execution (GPipe / simplified 1F1B).
- Worker-side `ComputeServiceImpl` processes `ForwardMicrobatch` and `BackwardMicrobatch` which call `ModelShard.forward()` / `ModelShard.backward()`.

This fragmentation makes it hard to reason about “the” training step semantics, and makes sync points appear in multiple layers.

### Sync points today (scattered / overlapping)

- **PP transfer**: implicitly coupled to `PipelineScheduler` sending forward/backward RPCs stage-by-stage.
- **TP sync**:
  - Configured at shard-load time (good), but there’s also a duplicate TP-config builder in `PipelineScheduler` (`get_tp_sync_patterns()` / `build_tp_sync_config_for_worker()`), plus `node/server.py` has another TP-pattern helper.
  - Execution occurs inside `ModelShard._forward_with_tp_sync()`, which calls `TPSyncExecutor.allreduce()` after layers matching `sync_point_patterns`.
- **DP sync**:
  - Triggered by `Trainer._distributed_optimizer_step()` via `SyncGradients`.
  - Implemented (today) as local scaling in `ComputeServiceImpl._process_sync()` (simulation), not a true allreduce.

### The “DP vs TP vs PP groups” confusion (core issue)

Good news: `distensor.sync.groups.WorkerTopology` already defines the correct conceptual model:

- **TP group**: fixed `(dp_rank, pp_stage)`, varying `tp_rank`
- **DP group**: fixed `(tp_rank, pp_stage)`, varying `dp_rank`
- **PP stage**: fixed `(dp_rank, stage_id)`, varying `tp_rank`

But `PipelineScheduler` currently builds only a `stage -> [workers]` mapping, which mixes different `dp_rank` and `tp_rank` at the same stage.

That leads to a major semantic mismatch:

- For a given microbatch, `PipelineScheduler` forwards to **all workers at a stage** and then assumes they are “replicas” and uses the **first output** as the activation to send downstream.
- This effectively treats **DP and TP as replication dimensions**, which:
  - does *not* implement data-parallelism semantics (different `dp_rank` should see different data, not the same microbatch),
  - and is incompatible with TP sharding semantics for column-parallel layers (where outputs may differ per `tp_rank` unless an explicit gather/reduce occurs).

This is likely the root cause behind:

- “multiple definitions of forward_backward”
- “sync points happening in multiple places”
- “tp groups vs dp groups must be clear”

## Proposed direction: a compiler-like “Execution Plan” with one entry point

### High-level idea

Treat training as: **compile once**, then **execute repeatedly**.

- **Compile phase** produces an immutable `ExecutionPlan` (a small IR) that answers:
  - Which workers participate in each DP replica and each PP stage?
  - What schedule (1F1B/GPipe/Interleaved) and microbatch mapping do we use?
  - Where are the explicit sync barriers (TP, PP, DP, optimizer)?
  - What do we expect the tensor shapes/ownership semantics to be at PP boundaries (replicated vs sharded)?

- **Execute phase** is a single entry point, e.g.:
  - `Trainer.step(batch, labels)` → delegates to `TrainingRuntime.execute_step(plan, batch, labels)`
  - This call is the only “forward_backward” API for distributed runs.

### Concrete module reuse targets (parent directories)

- **Group semantics / topology**: `distensor.sync.groups.WorkerTopology`
  - Add a small adapter: `TopologyAssignment -> WorkerTopology` (same ranks, different types).

- **Sync orchestration**: `distensor.sync.coordinator.SyncCoordinator`
  - Use it as the canonical place for TP/PP/DP group ownership and “where sync happens” semantics.
  - Training should not invent group logic inside `training.scheduler`.

- **Planning inputs**:
  - `distensor.nn.partition_plan.PartitionPlan` (already a “plan”, but currently informational)
  - `distensor.nn.analysis` + `distensor.graph.*` (compute/memory estimates)
  - `distensor.mesh.feasibility` + `distensor.mesh.cost` + `distensor.profiling.recommendations` (to evolve toward auto-selection of `(dp,tp,pp)` and schedule type)

### What changes in responsibilities

- `Trainer` becomes thin: lifecycle, checkpointing, callbacks, and calling a single runtime entry point.
- `PipelineScheduler` becomes either:
  - a pure **schedule generator** that emits a list of “PP ops” for one DP replica, or
  - replaced entirely by `ExecutionPlan` + schedule compiler.
- `ShardLoader` remains the home of “configure workers for TP/DP”, but its TP sync detection should be the only one (remove duplicates elsewhere).
- Worker-side `ModelShard` remains the executor of TP reductions, but sync points should be explicitly modeled in the plan (at least as “this stage emits replicated activations at boundary” vs “sharded activations at boundary”).

### Make sync points explicit and centralized

Define a minimal IR for a training step, for example:

- `PPForward(dp_rank, stage, microbatch)`
- `PPBackward(dp_rank, stage, microbatch)`
- `Barrier(kind="dp_allreduce", scope=(tp_rank, stage))`
- `Barrier(kind="optimizer_step", scope="all")`

Then the runtime:

- Executes ops in order.
- Has one place where it:
  - triggers DP sync (true allreduce in the future)
  - triggers optimizer steps
  - aggregates loss across DP replicas

### Immediate “cleanup” wins (low-risk refactor)

1. **Single config builder for TP sync patterns**
   - Keep: `ShardLoader._build_tp_sync_config_for_worker()`
   - Remove/relocate: `PipelineScheduler.get_tp_sync_patterns()` and `PipelineScheduler.build_tp_sync_config_for_worker()`

2. **Stop mixing DP+TP in the scheduler API**
   - Even before implementing true DP semantics, the scheduler should conceptually be parameterized by `dp_rank` and only address workers in that replica.
   - That enforces the right mental model and prevents accidental “replica mixing”.

3. **Consolidate the public entry point**
   - Distributed: `Trainer.train_step()` is the entry point.
   - Local/testing: `DistributedModel.forward_backward()` can stay for single-process mode, but should not also be a “distributed orchestrator”.

### Open questions / design decisions to settle

- **TP boundary semantics**: Do we require that each PP boundary tensor is *replicated* across TP ranks (via required allreduce/gather), or do we support *sharded pipeline activations* (requires TP-aware PP transfer, e.g. send per-`tp_rank`)?
- **DP input semantics**: When `dp > 1`, does the trainer split the *global batch* across dp replicas and run N independent pipelines (then DP sync), or does it replicate data (only useful for redundancy)?
- **1F1B correctness**: current 1F1B logic is a simplified “forward-all-stages then backward-all-stages” loop; a real 1F1B schedule needs per-stage concurrency and careful dependency tracking. The plan/IR approach is a clean path to implement this incrementally.

## 2025-12-29 — checkpoint 2: concrete “compiler/runtime” layout + migration plan

### Suggested new internal API surface (small, composable)

Keep `distensor/training` as the “orchestration” package, but make it reuse the parent modules by structuring it as:

- `distensor/training/compiler.py`
  - `compile_execution_plan(model: DistributedModel, topology: TopologyAssignment, *, schedule: str, micro_batch_size: int, grad_accum: int) -> ExecutionPlan`
  - Responsibilities:
    - Convert hub topology → `sync.groups.WorkerTopology`
    - Attach `TensorParallelSpec`-derived sync points (reusing `sync.tp_sync.detect_tp_sync_points`)
    - Decide **DP batch partitioning** strategy (even split by default)
    - Decide pipeline schedule type and compute microbatch counts

- `distensor/training/plan.py`
  - Dataclasses for immutable IR:
    - `ExecutionPlan(topology: WorkerTopology, schedule: list[StepOp], invariants: PlanInvariants, ...)`
    - `StepOp` variants: `ForwardOp`, `BackwardOp`, `DPAllReduceOp`, `OptimizerStepOp`, `BarrierOp`, etc.
  - Also stores plan invariants:
    - “PP boundary tensors are replicated” vs “PP boundary tensors are sharded-by-TP-rank”
    - “DP partitions data” vs “DP replicates data” (for redundancy/debug)

- `distensor/training/runtime.py`
  - `execute_step(plan: ExecutionPlan, batch, labels, *, clients: dict[str, ClientManager]) -> StepResult`
  - Responsibilities:
    - Issue worker RPCs in the exact order specified by `plan.schedule`
    - Aggregate loss across DP replicas (mean by default)
    - Trigger DP sync once per optimizer step (true allreduce later; simulated today)
    - Trigger optimizer steps

This yields **one** distributed entry point: `Trainer.train_step()` calls `compile_execution_plan()` once (or on config changes) and then calls `execute_step()` each step.

### How this directly addresses your concerns

1) **Training driver (scheduling, shard assignment, TP split decision, pipeline drive + 1F1B)**

- Shard assignment stays in `ShardLoader` (already correct layering).
- Scheduling becomes data-driven:
  - `compile_execution_plan()` chooses *which* schedule and emits explicit ops.
  - `runtime.execute_step()` just executes ops; it does not “decide policy”.
- TP split decision is currently user-provided; the compiler can evolve to optionally propose/validate:
  - Use `nn.analysis` + `mesh.feasibility` to propose feasible `(dp,tp,pp)` and stage mappings.
  - Use `profiling.recommendations` / `profiling.bottleneck` to adjust (e.g., “pipeline bubble high → increase microbatches or switch to 1F1B”).

2) **Single forward_backward entry point + clear sync points**

- Distributed path: only `Trainer.train_step()` (runtime).
- Local-only: `DistributedModel.forward_backward()` remains as a convenience but no longer orchestrates remote workers.
- Sync points become explicit ops in the plan:
  - TP sync stays inside workers (via `ModelShard`), but the plan makes the *assumptions* explicit (“replicated at PP boundary”).
  - DP sync and optimizer step are explicit ops with defined barriers.

3) **TP groups vs DP groups must be clear**

- Training code should never talk about “workers at stage” without specifying **which dp replica** and whether it means:
  - `TPGroup(dp_rank, pp_stage)`
  - `PPStage(dp_rank, stage_id)`
  - `DPGroup(tp_rank, pp_stage)`
- This is already modeled in `sync.groups.WorkerTopology`; training just needs to adopt it.

### Migration plan (minimize blast radius)

Phase 0 (docs + invariants):
- Document invariants that the current system *implicitly* assumes.
- Add `ExecutionPlan` types behind the scenes (no behavior change).

Phase 1 (dedupe & clarify):
- Remove TP-config builders from `PipelineScheduler`; make `ShardLoader` the only source of TP sync patterns.
- Add a topology adapter (`TopologyAssignment -> WorkerTopology`) and start using it in new code paths.

Phase 2 (DP correctness, still single-process schedule):
- Change scheduler/runtime to execute per-`dp_rank` pipeline replicas (DP actually splits data).
- Keep TP as “activation replicated at PP boundaries” initially (consistent with “row-parallel allreduce points” only).

Phase 3 (real 1F1B & TP-aware PP boundaries):
- Implement a true 1F1B plan generator that emits per-stage ops with dependencies.
- Decide and support “TP-sharded pipeline activations” if needed (PP transfer becomes TP-rank aware).

## 2025-12-29 — checkpoint 3: Phase 1 cleanup COMPLETED ✅

### What was implemented (7 commits)

**Branch: `training-tp-sharding-rework`**

1. **`46e2991` training: implement real TP sharding + TP-sharded PP boundaries**
   - `ShardLoader` now dynamically shards `nn.Linear` layers based on `TensorParallelSpec`
   - Creates unique module blob for each `(stage_id, tp_rank)` combination
   - `PipelineScheduler` now operates on a single `dp_rank` (enforces DP semantics)
   - PP boundaries route activations/gradients per `tp_rank` (TP-sharded transfers)
   - Added invariant: last-stage loss must be replicated across TP ranks

2. **`32343f6` + `9aeb458` fix: sandbox TP sharding compatibility**
   - Fixed `_replace_submodule` to handle `nn.Sequential` naming conventions
   - Fixed parameter name sanitization (`.` → `_`) in sharded modules

3. **`57f57f2` feat: add AllGather support for column-parallel TP sharding**
   - Added `TPAllGatherPoint` dataclass and `detect_tp_allgather_points()` detection
   - Extended `TPSyncConfig` proto with `allgather_point_patterns`
   - Added `allgather()` method to `TPSyncExecutor`

4. **`be75ff2` feat: implement production-ready distributed AllGather**
   - Ring-based AllGather using P2P communication
   - Extended `TensorBuffer` with AllGather chunk storage
   - Extended `P2PService` with `TRANSFER_TYPE_ALLGATHER` handling
   - `ModelShard._forward_with_tp_sync` now calls AllGather after column-parallel layers

5. **`f63d0ff` fix: execute TP ranks in parallel for AllGather synchronization**
   - `PipelineScheduler` uses `ThreadPoolExecutor` to run TP ranks concurrently
   - Fixes deadlock: all participants in AllGather must be active simultaneously

6. **`88449ca` feat(tp): implement Megatron-style col→row TP pattern**
   - `ToyTransformer` uses alternating column-parallel (even) / row-parallel (odd) layers
   - `detect_tp_allgather_points()` now skips column→row pairs (Megatron-style)
   - Data flow: `embed → col → row → AllReduce → col → row → AllReduce → head → AllGather`
   - Exercises both AllReduce (row-parallel) and AllGather (column-parallel)

### Phase 1 checklist from migration plan

| Task | Status |
|------|--------|
| Make `ShardLoader` the single source of TP sync config | ✅ Done |
| Make scheduler DP/TP-safe (parameterized by `dp_rank`) | ✅ Done |
| Implement real TP sharding (not just config) | ✅ Done |
| TP-sharded PP boundaries (route per `tp_rank`) | ✅ Done |
| Last-stage loss replicated invariant | ✅ Done |
| Production AllGather for column-parallel | ✅ Done |
| Megatron-style col→row pattern | ✅ Done |

### What's next: Phase 2 (DP correctness)

From the migration plan:
> Phase 2 (DP correctness, still single-process schedule):
> - Change scheduler/runtime to execute per-`dp_rank` pipeline replicas (DP actually splits data).
> - Keep TP as "activation replicated at PP boundaries" initially.

**Concrete tasks for Phase 2:**

1. **DP data splitting**: `Trainer.train_step()` should split the global batch across DP replicas
   - Currently: same microbatch sent to all `dp_rank` (incorrect DP semantics)
   - Target: each `dp_rank` gets a disjoint slice of the batch

2. **True DP AllReduce**: Replace simulated gradient scaling with real AllReduce
   - `ComputeServiceImpl._process_sync()` currently does local scaling
   - Need: actual allreduce across `DPGroup(tp_rank, pp_stage)`

3. **DP loss aggregation**: Mean loss across DP replicas for logging/callbacks

4. **Multiple `PipelineScheduler` instances**: One per `dp_rank`, running concurrently

---

## Future — checkpoint 4: "choose the distributed algo" (where it lives + how to extend)

### What "algorithm" means in disTensor (separate knobs)

In practice this is multiple, composable algorithm choices (they should not be conflated):

- **Pipeline schedule algorithm (PP)**: GPipe, 1F1B, interleaved/chunked, etc.
- **Optimizer / state algorithm (DP optimizer state)**: classic DP, ZeRO-1/2/3, gradient accumulation strategies.
- **Communication algorithm (collectives)**: ring/tree allreduce, compression, overlap strategies.
- **Sharding strategy (PP/TP layout)**: stage mapping, tensor-parallel spec semantics at boundaries.

The system will be much easier to reason about if we treat these as **orthogonal “algo families”** with explicit interfaces.

### Where the algorithm should live

**Compile-time** is where we *choose* an algorithm; **runtime** is where we *execute* it.

- **Choice point**: `training/compiler.py`
  - Reads `ParallelConfig`, `PartitionPlan`, topology, and user-specified preferences.
  - Emits an `ExecutionPlan` + the chosen algorithm metadata (for attribution/observability).

- **Implementation location**: `distensor/training/algorithms/`
  - This package contains pluggable algorithm implementations that compile into plan IR.
  - Runtime stays algorithm-agnostic: it just executes plan ops.

Rationale: this is the “compiler-like” structure you mentioned—algorithms become different compilers from `(model, topology, config)` → `ExecutionPlan`.

### Proposed contributor-facing extension points (registries)

Add small registries for each algorithm family:

- `training/algorithms/pipeline.py`
  - `PipelineScheduleCompiler` interface
  - Implementations: `GPipeCompiler`, `OneFOneBCompiler`, `Interleaved1F1BCompiler`
  - Registry key: `"gpipe" | "1f1b" | "interleaved"`

- `training/algorithms/optimizer.py`
  - `OptimizerStrategyCompiler` interface
  - Implementations: `"dp"`, `"zero1"`, `"zero2"`, `"zero3"` (when ready)
  - Registry key lives in config (e.g. `parallel_config.optimizer_strategy`)

- `training/algorithms/comm.py` (optional; might belong in `sync/` long-term)
  - Registry for allreduce backend selection, compression, overlap toggles, etc.
  - Reuse existing primitives in `distensor.primitives` and orchestrators in `distensor.sync`.

The compiler wires them together:

```
plan = compile_execution_plan(
  pipeline_algo="1f1b",
  optimizer_algo="zero2",
  comm_algo="ring",
)
```

### How a contributor adds a new algorithm (concrete workflow)

Example: add a new pipeline schedule algorithm.

1) **Implement the interface**
   - Create `distensor/training/algorithms/pipeline_mynew.py`
   - Provide a `compile(...) -> list[StepOp]` that emits `ForwardOp/BackwardOp/BarrierOp` with explicit dependencies.

2) **Register it**
   - Add one line to the registry in `training/algorithms/pipeline.py`, e.g.:
     - `register_pipeline_schedule("mynew", MyNewCompiler())`

3) **Add tests**
   - Unit tests compile-only (no RPC): verify the emitted op sequence respects invariants:
     - no backward before forward dependency,
     - correct number of warmup/steady/cooldown ops for `pp_degree` and `num_microbatches`,
     - barriers placed consistently.
   - Integration tests (optional) can use existing worker mocks.

4) **Document it**
   - Add a short section to `distensor/training/README.md` listing available algorithms and the config knob.

This makes algorithms easy to extend without touching runtime execution logic.

### Where “Zero” should live

ZeRO is primarily an **optimizer/state sharding strategy**, so it belongs in:

- **Planning**: `training/algorithms/optimizer.py` (compiler emits DP-reduce-scatter/allgather ops, or marks a different “gradient sync” op type).
- **Execution**:
  - Worker-side state handling likely lives under `distensor/optim/` (since it’s optimizer semantics),
  - Communication for ZeRO collectives can reuse `distensor/sync/` primitives (DP groups are already modeled in `sync.groups`).

Key: avoid implementing ZeRO “inside the trainer”. The trainer should just execute a plan that includes ZeRO’s extra collectives.

### Config surface suggestion (minimal)

Add explicit knobs, instead of overloading `ScheduleType`:

- `ParallelConfig.pipeline_schedule: str = "1f1b"`
- `ParallelConfig.optimizer_strategy: str = "dp"`  (future: "zero1/2/3")
- `ParallelConfig.allreduce_op: str = "ring"` (already exists conceptually)

Then `training/compiler.py` is the only place that interprets these into concrete plan compilers.





## 2025-12-29 — checkpoint 4: Phase 2 DP correctness + sandbox observability COMPLETED ✅

This checkpoint records what was implemented **in-repo** to make DP semantics correct and to make the sandbox logs show the “real” distributed structure (topology, DP replicas, TP specs/config at workers).

### What changed (behavior)

- **DP data semantics are now correct**
  - Global batch is **split across DP replicas** (each `dp_rank` gets a disjoint slice).
  - Training runs **one pipeline per `dp_rank`** (no “mixing” workers across replicas).
  - Reported step loss is a **batch-size-weighted mean** across DP replicas.

- **DP gradient sync is now a true distributed AllReduce**
  - `SyncGradients` now executes a **ring AllReduce** over P2P transfers across the DP group (`DPGroup(tp_rank, pp_stage)`).
  - This replaces the previous “scale gradients locally” simulation.

- **TP distributed AllReduce is now real (and uses the same ring primitive)**
  - `TPSyncExecutor`’s distributed AllReduce path now uses the ring implementation over P2P + `TensorBuffer`.

- **Sandbox / logs (requested observability)**
  - **Coordinator** logs:
    - the assigned topology (worker → dp/tp/pp + endpoints),
    - the DP replicas layout (per `dp_rank`, per `pp_stage`, mapping of `tp_rank → worker_id`).
  - **Workers** log:
    - the shard load position `(dp_rank, tp_rank, pp_stage)`,
    - DP peer endpoints,
    - TP sync/allgather patterns and TP peer endpoints.
  - `sandbox/orchestrator.py` logs the **TensorParallelSpec** (pattern → sharding intent) at scenario start.

### Bugfix discovered via `make sandbox-logs`

`ring_allreduce` originally used an in-place add on chunk views, which can crash under autograd:
> “Output of SplitBackward0 is a view and is being modified inplace”

This was fixed by switching the reduction step to **out-of-place addition** for chunk views.

### Commits (main)

- `a4367d3` — feat(training): DP-correct execution + real DP allreduce + sandbox topology logging
- `1c4db03` — fix(sync): avoid in-place ops on chunk views in ring allreduce


## 2026-01-09 — checkpoint 5: Algorithm selection + ZeRO-3 COMPLETED ✅

This checkpoint implements the "Future — checkpoint 4" design for algorithm selection and ZeRO-3 optimizer sharding.

### Quick note (status as of this commit)

- **Algorithm selection is now real plumbing, not just design**: selection/validation happens at compile time and is carried through to workers via protos and runtime commands.
- **ZeRO-3 is implemented end-to-end for DP optimizer sharding** using:
  - **DP AllGather** to materialize full params before forward/backward
  - **DP ReduceScatter** to shard gradients before the optimizer step
  - **Shard-local optimizer step** on each DP rank’s param shard
- **Ring is the only supported backend** for ZeRO collectives right now (by design constraints).

### What was implemented

**1. Algorithm validation unification**
- Removed hardcoded algorithm allow-lists from `ParallelConfig.__post_init__`
- Algorithm name validation now happens at compile time via registries in `training/compiler.py`
- Added `_validate_cross_constraints()` for ZeRO-specific requirements:
  - ZeRO-3 requires `dp_degree > 1`
  - ZeRO-3/2 requires `allreduce_op == "ring"` (until other backends implemented)

**2. Proto & plumbing for algorithm selection**
- Extended `worker.proto` with algorithm fields:
  - `TPSyncConfig.allreduce_algorithm`
  - `DPSyncConfig.allreduce_algorithm`, `DPSyncConfig.optimizer_strategy`
  - `SyncGradients.allreduce_algorithm`, `SyncGradients.optimizer_strategy`
- `ShardLoader` populates fields from `ParallelConfig`
- `distributed_optimizer_step` passes selections to workers
- Worker-side parsing extracts and logs algorithm config

**3. Ring DP AllGather + ReduceScatter**
- `distensor/sync/ring_allgather.py` — ring all-gather for ZeRO-3 param materialization
- `distensor/sync/ring_reducescatter.py` — ring reduce-scatter for ZeRO-2/3 gradient sharding
- Uses same P2P + `TensorBuffer` infrastructure as `ring_allreduce`
- Exported from `distensor.sync` module

**4. ZeRO-3 implementation (Adam/AdamW)**
- `distensor/optim/zero3.py`:
  - `Zero3ShardHandle` — manages sharded params/grads/state
  - Parameter flattening and partitioning across DP ranks
  - `materialize()` — DP AllGather to restore full params before forward/backward
  - `reduce_scatter_grads()` — DP ReduceScatter to partition gradients
  - `optimizer_step()` — shard-local optimizer step
  - `release()` — free transient full params to reclaim memory
- `distensor/node/shard.py` (`ModelShard`):
  - Creates `Zero3ShardHandle` when `optimizer_strategy == "zero3"`
  - Added `zero3_materialize`, `zero3_reduce_scatter_grads`, `zero3_release` methods
  - `optimizer_step` handles ZeRO-3 path
- `distensor/node/services/compute.py`:
  - `_zero3_materialize_for_shard` helper for forward pass
  - `_process_sync` uses ReduceScatter for ZeRO-3 (not AllReduce)

**5. Sandbox ZeRO-3 scenario**
- `sandbox/scenarios/zero3_dp.py` — full 3D parallelism with ZeRO-3
  - Configuration: `DP=2, TP=2, PP=2` (8 workers)
  - `optimizer_strategy="zero3"`, `allreduce_op="ring"`
- Run via: `python -m sandbox.runner --scenario zero3_dp`

**6. Tests**
- `tests/training/test_compiler_constraints.py` — compiler validation
- `tests/sync/test_ring_collectives.py` — ring allgather/reducescatter
- `tests/optim/test_zero3.py` — Zero3ShardHandle unit tests

### Algorithm registry status

| Family | Location | Algorithms |
|--------|----------|------------|
| Pipeline schedule | `training/algorithms/pipeline.py` | gpipe, 1f1b, interleaved |
| Optimizer strategy | `training/algorithms/optimizer.py` | dp, zero1, zero2, zero3 ✅ |
| Comm algorithm | `training/algorithms/comm.py` | ring, tree, butterfly, etc. |

### Config surface (as designed in checkpoint 4)

```python
ParallelConfig(
    data_parallel=2,
    tensor_parallel=2,
    pipeline_parallel=2,
    pipeline_schedule="1f1b",        # Pipeline algorithm
    optimizer_strategy="zero3",      # ZeRO-3 sharding
    allreduce_op="ring",             # Required for ZeRO
)
```

### ZeRO-3 communication pattern

For each training step:
1. **Materialize** (before forward): DP AllGather to restore full params
2. **Forward**: Normal forward pass with TP sync
3. **Backward**: Normal backward pass with TP sync
4. **Reduce-scatter grads**: DP ReduceScatter to partition gradients
5. **Optimizer step**: Update local param shard only
6. **Release**: Free transient full params

### What to do next (clear checklist)

1. **Correctness / invariants**
   - Add an integration test that runs a tiny model through **DP×TP×PP with `optimizer_strategy="zero3"`** and asserts:
     - loss decreases for a few steps (sanity),
     - weights update consistently,
     - no leftover materialized params after `release()`.

2. **Finish the ZeRO family**
   - Implement **ZeRO-1** (optimizer state replicated, grads replicated, DP AllReduce grads).
   - Implement **ZeRO-2** (optimizer state sharded, grads sharded with ReduceScatter or equivalent).
   - Decide whether ZeRO-2 uses ReduceScatter grads + AllGather state, or a different layout.

3. **Backend expansion**
   - Add **non-ring** (tree / hierarchical) AllGather + ReduceScatter backends for ZeRO.
   - Keep compile-time constraints until alternative backends are implemented.

4. **Performance / memory**
   - Add **activation checkpointing** and measure peak memory improvements.
   - Add overlap opportunities (materialize prefetch, async collectives) once correctness is stable.

5. **Pipeline scheduling**
   - Implement **true interleaved 1F1B** (not the current simplified fallback) using explicit dependency tracking.

### What's next (ideas backlog)

- **ZeRO-1/2**: Implement gradient-only (ZeRO-1) and gradient+optimizer-state (ZeRO-2) sharding
- **Non-ring collectives for ZeRO**: Tree-based AllGather/ReduceScatter
- **Activation checkpointing**: Memory optimization for large models
- **Interleaved 1F1B**: True interleaved pipeline schedule

