Model Distribution
==================

How user-supplied models are partitioned and distributed across workers.

.. seealso::

   Module references:

   - :doc:`/modules/nn`
   - :doc:`/modules/training`

Overview
--------

.. mermaid::

   flowchart TB
       subgraph User["User API (distensor.nn)"]
           PM[PyTorch Model]
           SM[StageMapping]
           SS[ShardingSpec]
           DM[DistributedModel]
           PM --> DM
           SM --> DM
           SS --> DM
       end

       subgraph System["distensor.training / distensor.node"]
           PP[PartitionPlan]
           SL[ShardLoader]
           MS[(ModelShard<br/>on each worker)]
           DM --> PP --> SL --> MS
       end

       style User fill:#e3f2fd
       style System fill:#e8f5e9

DistributedModel
----------------

Central user abstraction. The user provides a ``StageMapping`` (always)
and a ``ShardingSpec`` (only when ``tensor_parallel > 1``):

.. code-block:: python

   import torch.nn as nn
   from distensor.core.config import ParallelConfig
   from distensor.nn import DistributedModel, StageMapping
   from distensor.nn.sharding import ShardingSpec, Shard, Replicate

   model = MyModel()
   config = ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)

   stage_mapping = StageMapping.from_dict({
       0: ["embed_tokens", "layers.0:6"],
       1: ["layers.6:12", "norm", "lm_head"],
   })

   tensor_parallel_spec = ShardingSpec.from_dict({
       "layers.*.self_attn.q_proj.weight": Shard(dim=0),
       "layers.*.self_attn.k_proj.weight": Shard(dim=0),
       "layers.*.self_attn.v_proj.weight": Shard(dim=0),
       "layers.*.self_attn.o_proj.weight": Shard(dim=1),
       "layers.*.mlp.gate_proj.weight":    Shard(dim=0),
       "layers.*.mlp.up_proj.weight":      Shard(dim=0),
       "layers.*.mlp.down_proj.weight":    Shard(dim=1),
       "layers.*.input_layernorm.weight":  Replicate(),
   })

   dist_model = DistributedModel(
       model=model,
       parallel_config=config,
       stage_mapping=stage_mapping,
       tensor_parallel_spec=tensor_parallel_spec,
   )

Responsibilities:

- Validate the sharding configuration against the traced model
  (``distensor.graph.trace_model`` + ``distensor.nn.analysis``).
- Build an immutable ``PartitionPlan``.
- Expose ``forward_backward()`` which drives the ``PipelineScheduler``.
- Expose ``parameters()`` for the optimizer.

StageMapping
------------

Declares which modules belong to which pipeline stage. Range syntax is
supported:

.. code-block:: python

   StageMapping.from_dict({
       0: ["embed_tokens", "layers.0:8"],   # layers.0 ... layers.7
       1: ["layers.8:16", "norm", "lm_head"],
   })

Rules:

- Every module must be assigned to exactly one stage.
- Stages must be contiguous integers starting at 0.
- The number of stages must equal ``parallel_config.pipeline_parallel``.

ShardingSpec
------------

Declares *how* each parameter is sharded across the tensor-parallel group.
Patterns are glob-style (``*`` matches a single path segment) and the
first match wins:

.. code-block:: python

   from distensor.nn.sharding import ShardingSpec, Shard, Replicate

   spec = ShardingSpec.from_dict({
       "layers.*.mlp.gate_proj.weight": Shard(dim=0),   # output-dim shard
       "layers.*.mlp.down_proj.weight": Shard(dim=1),   # input-dim shard
       "layers.*.input_layernorm.weight": Replicate(),
   })

- ``Shard(dim=N)`` splits the tensor along dimension ``N`` evenly across
  the TP group. The sharded dimension size must be divisible by
  ``tensor_parallel``.
- ``Replicate()`` keeps a full copy of the parameter on every TP rank.

Validation happens against observed parameter shapes
(``ShardingSpec.validate_against_params``); unmatched patterns and
non-divisible shard dims produce ``ConfigurationError`` at construction.

**Shard(dim=0)** - output-dimension sharding (no intra-layer sync on
input, AllReduce or AllGather used at the module boundary depending on the
surrounding pattern):

.. mermaid::

   flowchart LR
       O1["weight [out, in]"] --> S1["Rank 0: [out/tp, in]"]
       O1 --> S2["Rank 1: [out/tp, in]"]

**Shard(dim=1)** - input-dimension sharding (partial sums on each rank,
AllReduce after the matmul):

.. mermaid::

   flowchart LR
       O1["weight [out, in]"] --> S1["Rank 0: [out, in/tp]"]
       O1 --> S2["Rank 1: [out, in/tp]"]
       S1 --> AR[AllReduce]
       S2 --> AR

ShardLoader and ModelShard
--------------------------

The training stack compiles the ``DistributedModel`` into a
``PartitionPlan`` and hands it to ``distensor.training.ShardLoader``, which
for each ``(pp_stage, tp_rank)`` position:

1. Extracts the subset of modules assigned to the stage.
2. Slices each matching parameter according to ``ShardingSpec`` (for
   ``Shard(dim=N)``, keeps ``tensor[..., rank*chunk:(rank+1)*chunk, ...]``
   on dimension ``N``; for ``Replicate()``, copies the full tensor).
3. Issues a gRPC ``LoadShard`` RPC to the target worker.

On the worker, ``distensor.node.ModelShard`` holds the loaded submodule
plus the local optimizer and is driven by ``ComputeService`` commands.

Meta-Device Loading
-------------------

For large models, construct on the meta device so the full weights never
land in host memory; ``ShardLoader`` materializes only the slice each
worker needs (see ``distensor.nn.large_model``):

.. code-block:: python

   import torch
   with torch.device("meta"):
       model = LargeModel()

   dist_model = DistributedModel(model, config, stage_mapping, tensor_parallel_spec)
   # ShardLoader pulls per-shard weights from a WeightsSource (checkpoint,
   # HuggingFace, safetensors) at load time.

See Also
--------

- :doc:`training-module` - Training orchestration
- :doc:`/architecture/data-plane/sync-patterns` - TP / PP sync semantics
- :doc:`/architecture/supporting-systems/graph-analysis` - Tracing and
  graph-level sharding types
- :doc:`/runbooks/training-lifecycle/model-setup` - User guide
