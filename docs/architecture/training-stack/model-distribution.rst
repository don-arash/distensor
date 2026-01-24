Model Distribution
==================

How models are distributed across workers.

.. seealso::

   Module references:

   - :doc:`/modules/nn`
   - :doc:`/modules/training`

Overview
--------

.. mermaid::

   flowchart TB
       subgraph Distribution["Model Distribution"]
           PM[PyTorch Model]
           DM[DistributedModel]
           SM[Stage Mapping]
           TS[TP Spec]
           PS[Pipeline Stages]
           WS[Weight Sharding]
           SL[ShardLoader]
           
           PM --> DM
           DM --> SM
           DM --> TS
           SM --> PS
           TS --> WS
           WS --> SL
       end
       
       subgraph Workers["Worker Shards"]
           S1[ModelShard<br/>pp=0, tp=0]
           S2[ModelShard<br/>pp=0, tp=1]
           S3[ModelShard<br/>pp=1, tp=0]
       end
       
       SL --> S1
       SL --> S2
       SL --> S3
       
       style Distribution fill:#e3f2fd
       style Workers fill:#e8f5e9

DistributedModel
----------------

Wraps a PyTorch model with distribution configuration:

.. code-block:: python

   dist_model = DistributedModel(
       model=model,
       parallel_config=config,
       stage_mapping=stage_mapping,
       tensor_parallel_spec=tp_spec,
   )

Key responsibilities:

- Validate model structure against distribution config
- Provide parameter iteration for optimizer
- Track which layers are on which workers

Stage Mapping
-------------

Maps layer prefixes to pipeline stages:

.. code-block:: python

   stage_mapping = {
       "embedding": 0,
       "layers.0": 0,
       "layers.1": 0,
       "layers.2": 1,
       "layers.3": 1,
       "head": 1,
   }

**Algorithm**:

1. Traverse ``model.named_modules()``
2. Match each module path against stage_mapping prefixes
3. Assign to the first matching stage
4. Validate all modules are assigned

TensorParallelSpec
------------------

Defines sharding strategy for tensor parallelism:

.. code-block:: python

   tp_spec = TensorParallelSpec(
       column_parallel=["layers.*.mlp.fc1", "layers.*.attn.qkv"],
       row_parallel=["layers.*.mlp.fc2", "layers.*.attn.proj"],
   )

**Column-parallel** (shard output dimension):

.. mermaid::

   flowchart LR
       subgraph Original
           O1["[hidden, 4*hidden]"]
       end
       subgraph Sharded["Sharded (no sync needed)"]
           S1["Rank 0: [hidden, 4*hidden/tp]"]
           S2["Rank 1: [hidden, 4*hidden/tp]"]
       end
       O1 --> S1
       O1 --> S2

**Row-parallel** (shard input dimension):

.. mermaid::

   flowchart LR
       subgraph Original
           O1["[4*hidden, hidden]"]
       end
       subgraph Sharded["Sharded (AllReduce after)"]
           S1["Rank 0: [4*hidden/tp, hidden]"]
           S2["Rank 1: [4*hidden/tp, hidden]"]
       end
       subgraph Sync
           AR[AllReduce]
       end
       O1 --> S1
       O1 --> S2
       S1 --> AR
       S2 --> AR

ShardLoader
-----------

Distributes model shards to workers:

.. code-block:: python

   from distensor.training import ShardLoader

   loader = ShardLoader(
       model=dist_model,
       worker_endpoints=endpoints,
       topology=topology,
   )

   await loader.load_all()

**Process**:

1. For each ``(pp_stage, tp_rank)`` position:
2. Extract layers belonging to that stage
3. Slice parameters according to TP spec
4. Build sync configuration (peer endpoints)
5. Send shard via gRPC ``LoadShardRequest``

Weight Slicing
--------------

For TP, weights are sliced before sending:

**Column-parallel (Linear)**:

- ``weight: [out_features, in_features]`` → Shard dim 0: ``weight[tp_rank*chunk : (tp_rank+1)*chunk, :]``
- ``bias: [out_features]`` → Shard: ``bias[tp_rank*chunk : (tp_rank+1)*chunk]``

**Row-parallel (Linear)**:

- ``weight: [out_features, in_features]`` → Shard dim 1: ``weight[:, tp_rank*chunk : (tp_rank+1)*chunk]``
- ``bias``: No sharding (replicated, or only on rank 0)

ModelShard
----------

Worker-side representation of a model portion:

.. code-block:: python

   from distensor.node import ModelShard

   shard = ModelShard(
       metadata=ShardMetadata(stage_id=0, is_last_stage=False),
       module=loaded_module,
       device="cuda:0",
       tp_executor=tp_executor,
   )

**Responsibilities**:

- Execute forward/backward for assigned layers
- Trigger TP AllReduce at sync points
- Store activations for pipeline scheduling
- Apply optimizer updates

Meta Device Loading
-------------------

For large models, use meta device to avoid OOM:

.. code-block:: python

   with torch.device("meta"):
       model = LargeModel()

   # Model exists but tensors have no memory
   # ShardLoader materializes only needed shards

**Process**:

1. Model created on meta device (no memory)
2. ShardLoader identifies shard boundaries
3. Only materialize parameters for each shard
4. Load weights from checkpoint/HuggingFace

See Also
--------

- :doc:`training-module` - Training orchestration
- :doc:`/architecture/data-plane/sync-patterns` - TP/PP sync
- :doc:`/runbooks/training-lifecycle/model-setup` - User guide
