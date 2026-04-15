Training Module Architecture
============================

The training module implements high-level orchestration for distributed training,
coordinating data flow, pipeline schedules, and synchronization.

.. seealso::

   Full implementation guide: :doc:`/modules/training`

Overview
--------

.. mermaid::

   flowchart TB
       subgraph Driver["User Process (Driver)"]
           subgraph TrainerBox["Trainer"]
               T["High-level API: run(), train_step()<br/>Manages training loop, checkpointing, callbacks<br/>Coordinates topology assignment via Hub"]
           end
           
           PS["PipelineScheduler<br/>GPipe / 1F1B"]
           LD["LabelDistributor<br/>Stream labels"]
           SL["ShardLoader<br/>Dist. weights"]
           CM["gRPC (ClientManager)"]
           
           TrainerBox --> PS
           TrainerBox --> LD
           TrainerBox --> SL
           PS --> CM
           LD --> CM
           SL --> CM
       end
       
       subgraph Mesh["Worker Nodes (Mesh)"]
           S0["ModelShard<br/>Stage 0"]
           S1["ModelShard<br/>Stage 1"]
           SN["ModelShard<br/>Stage N"]
           P2P["P2P Sync (TP AllReduce, DP AllReduce)"]
           
           S0 <--> P2P
           S1 <--> P2P
           SN <--> P2P
       end
       
       CM --> Mesh
       
       style Driver fill:#e3f2fd
       style Mesh fill:#e8f5e9

Key Components
--------------

.. list-table::
   :header-rows: 1

   * - Component
     - File
     - Purpose
   * - ``Trainer``
     - ``trainer.py``
     - Main entry point; training loop, checkpointing, hub integration
   * - ``PipelineScheduler``
     - ``scheduler.py``
     - Executes pipeline schedules (GPipe, 1F1B); routes activations
   * - ``ShardLoader``
     - ``shard_loader.py``
     - Distributes model shards with TP weight slicing
   * - ``LabelDistributor``
     - ``label_dist.py``
     - Streams labels to last-stage workers
   * - ``ExecutionPlan``
     - ``plan.py``
     - Immutable compile-time decisions
   * - ``LossConfig``
     - ``loss.py``
     - Serializable loss configuration

Algorithm Registries
--------------------

.. list-table::
   :header-rows: 1

   * - Registry
     - File
     - Purpose
   * - ``PipelineScheduleCompiler``
     - ``algorithms/pipeline.py``
     - Pluggable schedules (GPipe, 1F1B, Interleaved)
   * - ``OptimizerStrategy``
     - ``algorithms/optimizer.py``
     - Optimizer distribution (DP, ZeRO-1/2/3)
   * - ``CommAlgorithm``
     - ``algorithms/comm.py``
     - AllReduce algorithms (ring, tree, butterfly)

Execution Flow
--------------

1. **Initialization**: Trainer contacts Hub, receives ``TopologyAssignment``
2. **Model Distribution**: ShardLoader slices parameters for TP, sends to workers
3. **Training Loop**: PipelineScheduler executes forward/backward across stages
4. **Gradient Sync**: DP AllReduce across replicas
5. **Optimizer Step**: Apply updates on each worker

Design Decisions
----------------

.. list-table::
   :header-rows: 1

   * - Decision
     - Rationale
     - Implication
   * - Driver-Mediated PP
     - Simplifies worker logic
     - Driver is latency-sensitive
   * - P2P TP/DP Sync
     - Reduces bottleneck
     - Requires robust P2P connections
   * - Deferred DP Sync
     - Fewer AllReduces
     - Higher memory (all grads stored)
   * - Serializable LossConfig
     - Loss sent to workers via proto
     - Custom losses need ``@register_loss``

API Reference
-------------

.. automodule:: distensor.training
   :members:
   :noindex:

.. automodule:: distensor.training.trainer
   :members:

.. automodule:: distensor.training.scheduler
   :members:
