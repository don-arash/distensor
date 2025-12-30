Training Module – Developer Guide
=================================

What lives here (and why)
-------------------------
- `trainer.py`: orchestration entrypoint (`Trainer`) — callbacks, DP/PP execution, optimizer steps.
- `scheduler.py`: pipeline execution per `dp_rank` (GPipe/1F1B).
- `shard_loader.py`: builds per-stage, per-tp_rank modules and ships them with TP/DP sync configs.
- `inputs.py`: DP-aware batch splitting + dict input validation against `InputShardingPolicy`.
- `optimizer_step.py`: distributed SyncGradients + OptimizerStepCommand orchestration.
- `compiler.py` / `plan.py`: compile-time validation (topology, algorithms, input policy) into `ExecutionPlan`.
- `algorithms/`: registries for pipeline/optimizer/comm algorithm selection.
- Shared TP sharding logic lives in `distensor.nn.sharding.apply` (used by training + weights loading); model presets live in `distensor.nn.sharding.presets`.

Key invariants
--------------
- TP sharding semantics come from `TensorParallelSpec` (glob patterns). Sharding execution is centralized in `nn/sharding/apply.py`.
- `ShardLoader` only handles stage extraction + shipping; sharding uses the shared helpers.
- DP batches are split per `dp_rank` (disjoint slices); losses are weighted means across DP replicas.
- Dict batches must satisfy `InputShardingPolicy` (sharded vs replicated keys). Non-tensor extras require `allow_extra_keys=True` and default rule set to replicate.

How to use `Trainer` (quick start)
----------------------------------
```python
import distensor as ds
import torch.nn as nn

# 1) Init session and model
ds.init(mode="local")  # or hub/sandbox modes
model = nn.Sequential(nn.Linear(10, 5))
config = ds.ParallelConfig(data_parallel=2, pipeline_parallel=1, tensor_parallel=1)
stage_mapping = ds.StageMapping.from_dict({0: ["0"]})
dist_model = ds.nn.DistributedModel(model, config, stage_mapping)

# 2) Optimizer
opt = ds.optim.DistributedOptimizer(torch.optim.AdamW(dist_model.parameters()), dist_model)

# 3) Trainer
trainer = ds.training.Trainer(model=dist_model, optimizer=opt, hub_endpoint="localhost:50051")
result = trainer.train_step(batch, labels)   # or trainer.fit(loader)
```
Notes:
- For dict batches, set `InputShardingPolicy` via `ParallelConfig.input_sharding_policy` if the defaults (input_ids/attention_mask/labels) don’t fit.
- In distributed mode, `Trainer` compiles an `ExecutionPlan` once (topology, algorithm choices) and reuses it; pipeline schedulers are per-`dp_rank`.
- Optimizer steps trigger DP AllReduce (`SyncGradients`) then per-worker `OptimizerStepCommand` concurrently.

Assumptions & invariants
------------------------
- TP sharding: defined by `TensorParallelSpec` (glob → Shard/Replicate), executed via `nn/sharding/apply`.
  - Row-parallel (Shard dim=1): `bias=False`, AllReduce after layer.
  - Column-parallel (Shard dim=0): may require AllGather depending on spec.
- DP: disjoint batch slices per `dp_rank`; loss is weighted mean across DP replicas; DP gradient sync is real AllReduce (ring) over `DPGroup(tp_rank, pp_stage)`.
- Pipeline: scheduler scoped to one `dp_rank`; TP ranks run in parallel per stage; last-stage loss must be replicated across TP ranks.
- Inputs: dict batches must satisfy `InputShardingPolicy`; non-tensor extras require `allow_extra_keys=True` and a replicate default rule.
- Plan invariants (current defaults): `pp_boundary_semantics=TP_SHARDED`, `last_stage_loss_replicated=True`, `dp_splits_data=True`.
- Algorithm selection: pipeline schedule / optimizer strategy / comm algo come from `ParallelConfig`; compiler validates; runtime reads schedule from the plan.

End-to-end flow (compile → load → run)
--------------------------------------
1) Compile: `compile_execution_plan(...)` (once, cached). Validates topology, input policy, algorithm selections.
2) Load shards: `ShardLoader` extracts per-stage modules (via `StageMapping`), applies TP sharding per tp_rank using `nn/sharding/apply`, ships shards + TP/DP sync configs.
3) Execute step:
   - Per-`dp_rank` `PipelineScheduler` runs GPipe/1F1B, routing activations/gradients per tp_rank.
   - Inputs split across DP via `training/inputs`.
   - Optimizer step: `training/optimizer_step` does `SyncGradients` (DP AllReduce) then `OptimizerStepCommand`.

Observability pointers
----------------------
- Topology formatting: `trainer.py` `_format_topology_assignment`, `_format_dp_replicas`.
- Shard load stats and TP/DP sync configs are logged from `ShardLoader`.
- Scheduler logs stage timings per microbatch.

