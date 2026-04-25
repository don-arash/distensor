Key Concepts
============

Understanding the core concepts behind disTensor's distributed training.

4D Parallelism
--------------

disTensor provides explicit control over four dimensions of parallelism:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Dimension
     - Description
     - Use Case
   * - **Data Parallel (DP)**
     - Replicate model, split data batches
     - Scale throughput with more workers
   * - **Tensor Parallel (TP)**
     - Shard layers across workers
     - Fit large layers in memory
   * - **Pipeline Parallel (PP)**
     - Split model into sequential stages
     - Fit large models across workers
   * - **Context Parallel (CP)**
     - Split sequence dimension
     - Long sequences (coming soon)

Configure parallelism with ``ParallelConfig``:

.. code-block:: python

   from distensor import ParallelConfig

   config = ParallelConfig(
       data_parallel=4,      # 4 DP replicas
       tensor_parallel=2,    # 2-way TP sharding per stage
       pipeline_parallel=2,  # 2 pipeline stages
   )
   # Total workers = 4 × 2 × 2 = 16

System Components
-----------------

Hub
^^^
The central gRPC control plane. Manages worker registration, job lifecycle,
and topology assignment. Single source of truth for mesh state.

Cloud API
^^^^^^^^^
HTTP API layer for dashboards, SDK, allocations, and billing. Reads from
Hub state. Not on the critical path—training continues if Cloud is unavailable.

Workers (Nodes)
^^^^^^^^^^^^^^^
Compute workers that execute forward/backward passes. Register with the Hub
and communicate P2P for tensor operations.

Trainer
^^^^^^^
Your driver process that coordinates training. Submits jobs, receives topology,
orchestrates pipeline schedules, and manages checkpoints.

Mesh
^^^^
The collection of available workers. Queryable via ``distensor.query_mesh()``.

Training Concepts
-----------------

Topology Assignment
^^^^^^^^^^^^^^^^^^^
When you start a training job, the Hub assigns workers to positions in the
4D grid: ``(dp_rank, tp_rank, pp_stage)``.

Stage Mapping
^^^^^^^^^^^^^
Defines which layers belong to which pipeline stage. You provide this as a
dictionary mapping layer names to stage indices.

Tensor Parallel Spec
^^^^^^^^^^^^^^^^^^^^
Defines how to shard layers for tensor parallelism:

- **Column-parallel**: Shard output dimension (dim=0)
- **Row-parallel**: Shard input dimension (dim=1), requires AllReduce after

Micro-batching
^^^^^^^^^^^^^^
Pipeline parallelism splits batches into smaller micro-batches to reduce
pipeline bubble overhead. Configure via ``num_micro_batches``.

Communication Patterns
----------------------

.. mermaid::

   flowchart LR
       subgraph TP["TP AllReduce"]
           T1["During forward/backward"]
           T2["Critical <1ms"]
       end
       
       subgraph PP["PP Transfer"]
           P1["Between stages"]
           P2["Medium 1-10ms"]
       end
       
       subgraph DP["DP AllReduce"]
           D1["At optimizer.step"]
           D2["Tolerant 10-100ms"]
       end
       
       style TP fill:#ffebee
       style PP fill:#fff3e0
       style DP fill:#e8f5e9

See Also
--------

- :doc:`quickstart` - Get started quickly
- :doc:`/runbooks/training-lifecycle/sharding-strategies` - Megatron-style
  TP patterns, with a worked example
- :doc:`/architecture/system-design/overview` - Detailed architecture
