Performance Tuning
==================

Optimize training throughput and efficiency.

Pipeline Schedule Selection
---------------------------

Choose the appropriate pipeline schedule:

.. list-table::
   :header-rows: 1

   * - Schedule
     - Memory
     - Throughput
     - Use Case
   * - GPipe
     - High
     - Lower
     - Simple, debugging
   * - 1F1B
     - Medium
     - Higher
     - Production default
   * - Interleaved
     - Lowest
     - Highest
     - Large models

Configure schedule:

.. code-block:: python

   from distensor.training import Trainer, PipelineSchedule

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
       pipeline_schedule=PipelineSchedule.ONE_F_ONE_B,
   )

Micro-batch Sizing
------------------

Rule of thumb: ``num_micro_batches >= 4 × pp_degree``

.. code-block:: python

   # For pp_degree=4, use at least 16 micro-batches
   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
       num_micro_batches=16,
   )

More micro-batches reduce pipeline bubble but increase memory for stored activations.

Tensor Parallelism Optimization
-------------------------------

TP should be fast (<1ms per sync):

1. **Intra-node TP**: Use NVLink/NVSwitch for 2-8 GPUs per node
2. **Cross-node TP**: Only if necessary, requires InfiniBand
3. **TP degree**: Higher = more communication overhead

Check TP latency:

.. code-block:: python

   from distensor.profiling import profile_training

   result = profile_training(trainer, loader, num_steps=100)
   print(f"TP AllReduce avg: {result.tp_sync_avg_ms:.2f}ms")
   print(f"TP AllReduce p99: {result.tp_sync_p99_ms:.2f}ms")

Gradient Synchronization
------------------------

Bucketing
^^^^^^^^^

Group small gradients for efficient AllReduce:

.. code-block:: python

   dist_optimizer = DistributedOptimizer(
       base_optimizer=base_optimizer,
       model=dist_model,
       bucket_size_mb=25.0,  # Default, good for most cases
   )

- Larger buckets: fewer AllReduces, higher peak memory
- Smaller buckets: more AllReduces, lower peak memory

Overlap
^^^^^^^

Overlap gradient sync with backward computation:

.. code-block:: python

   dist_optimizer = DistributedOptimizer(
       base_optimizer=base_optimizer,
       model=dist_model,
       overlap_grad_sync=True,  # Start sync during backward
   )

Data Loading
------------

Prefetching
^^^^^^^^^^^

Hide data loading latency:

.. code-block:: python

   loader = DataLoader(
       source=source,
       global_batch_size=256,
       prefetch_batches=4,   # Prefetch 4 batches
       num_workers=4,        # Parallel data loading
   )

Batch Size
^^^^^^^^^^

Larger batches improve GPU utilization but require more memory:

- Start with largest batch that fits in memory
- Scale learning rate with batch size: ``lr = base_lr × batch_size / 256``

Memory Optimization
-------------------

Activation Checkpointing
^^^^^^^^^^^^^^^^^^^^^^^^

Trade compute for memory:

.. code-block:: python

   dist_model = DistributedModel(
       model=model,
       parallel_config=config,
       stage_mapping=stage_mapping,
       activation_checkpointing=True,
   )

ZeRO Strategies
^^^^^^^^^^^^^^^

Reduce memory per worker:

.. code-block:: python

   # ZeRO-1: Partition optimizer states
   dist_optimizer = DistributedOptimizer(
       base_optimizer=base_optimizer,
       model=dist_model,
       strategy=OptimizerStrategy.ZERO_1,
   )

Mixed Precision
^^^^^^^^^^^^^^^

Use FP16/BF16 for faster compute and lower memory:

.. code-block:: python

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
       precision="bf16",  # or "fp16"
   )

Benchmarking
------------

Profile before and after optimizations:

.. code-block:: python

   from distensor.profiling import profile_training

   result = profile_training(trainer, loader, num_steps=100)

   print(f"Throughput: {result.samples_per_second:.1f} samples/sec")
   print(f"Step time: {result.avg_step_time_ms:.1f}ms")
   print(f"GPU utilization: {result.avg_gpu_utilization:.1%}")

   # Breakdown
   print(f"Forward: {result.avg_forward_time_ms:.1f}ms")
   print(f"Backward: {result.avg_backward_time_ms:.1f}ms")
   print(f"DP sync: {result.avg_dp_sync_time_ms:.1f}ms")
   print(f"Optimizer: {result.avg_optimizer_time_ms:.1f}ms")

Tuning Checklist
----------------

1. **Pipeline**: Use 1F1B, micro-batches >= 4 × pp_degree
2. **TP**: Keep intra-node, check latency <1ms
3. **DP**: Enable bucketing, overlap grad sync
4. **Memory**: Activation checkpointing, ZeRO if needed
5. **Data**: Prefetch, maximize batch size
6. **Precision**: Use BF16 when possible

See Also
--------

- :doc:`profiling` - Detailed profiling
- :doc:`/architecture/optimization/opportunities` - Optimization opportunities
