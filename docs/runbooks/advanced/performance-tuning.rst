Performance Tuning
==================

Optimize training throughput and efficiency. All tuning knobs below map to real
fields on ``ParallelConfig``, ``DistributedOptimizer``, ``DataLoader``, and
``Trainer``.

.. note::

   Before tuning, pick the right axes. See
   :doc:`pick-your-parallelism` for the DP/TP/PP/ZeRO-3 decision matrix
   and the composition rules. Tuning a misconfigured layout has
   diminishing returns.

Pipeline Schedule Selection
---------------------------

Pipeline schedules are selected on ``ParallelConfig`` (not on the ``Trainer``)
and compiled into the ``ExecutionPlan``. Available schedules come from
``distensor.training.algorithms.pipeline``.

.. list-table::
   :header-rows: 1

   * - Schedule
     - Value
     - Memory
     - Throughput
     - Use Case
   * - GPipe
     - ``"gpipe"``
     - High
     - Lower
     - Simple, debugging
   * - 1F1B
     - ``"1f1b"``
     - Medium
     - Higher
     - Production default
   * - Interleaved
     - ``"interleaved"``
     - Lowest
     - Highest
     - Large models (registered; execution not yet implemented)

Configure the schedule on ``ParallelConfig``:

.. code-block:: python

   from distensor.core import ParallelConfig, PipelineSchedule

   config = ParallelConfig(
       data_parallel=2,
       tensor_parallel=2,
       pipeline_parallel=4,
       pipeline_schedule=PipelineSchedule.ONE_F_ONE_B,  # or "1f1b"
   )

The compiler validates the name against ``list_pipeline_schedules()`` and
records the choice in the compiled plan.

Micro-batch Sizing
------------------

The ``Trainer`` takes ``micro_batch_size`` and ``gradient_accumulation_steps``
directly. The number of micro-batches per optimizer step is
``gradient_accumulation_steps`` (each DP replica sees this many micro-batches
before the optimizer step).

Rule of thumb for pipeline parallelism:
``gradient_accumulation_steps >= 4 × pipeline_parallel``.

.. code-block:: python

   from distensor.training import Trainer

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
       micro_batch_size=8,
       gradient_accumulation_steps=16,  # >= 4 * pp_degree when pp_degree=4
   )

More micro-batches reduce the pipeline bubble but keep more activations live.

Tensor Parallelism Optimization
-------------------------------

TP AllReduce is on the forward/backward critical path and should stay under
~1 ms:

1. **Intra-node TP**: keep TP shards on a single host with NVLink/NVSwitch.
2. **Cross-node TP**: only if unavoidable; requires InfiniBand-class fabric.
3. **TP degree**: higher degree increases per-step communication.

Use the profiler to measure actual step time and communication overhead:

.. code-block:: python

   from distensor.profiling import profile_training

   result = profile_training(dist_model, num_steps=10)
   print(f"Avg step:      {result.actual_time_per_step_ms:.2f} ms")
   print(f"Comm overhead: {result.communication_overhead:.1%}")

Gradient Synchronization
------------------------

Bucketing
^^^^^^^^^

``DistributedOptimizer`` groups gradients into buckets for AllReduce:

.. code-block:: python

   from distensor.optim import DistributedOptimizer

   dist_optimizer = DistributedOptimizer(
       base_optimizer=base_optimizer,
       model=dist_model,
       bucket_size_mb=25.0,  # default
   )

- Larger buckets: fewer AllReduces, higher peak memory during sync.
- Smaller buckets: more AllReduces, lower peak memory.

AllReduce Algorithm
^^^^^^^^^^^^^^^^^^^

The AllReduce algorithm is selected via ``ParallelConfig.allreduce_op`` (or
overridden with ``DistributedOptimizer(allreduce_algorithm=...)``). Values come
from ``AllReduceOp`` (``ring``, ``tree``, ``hierarchical``,
``recursive_halving_doubling``, ``butterfly``, ``direct``).

.. code-block:: python

   from distensor.core import AllReduceOp, ParallelConfig

   config = ParallelConfig(data_parallel=8, allreduce_op=AllReduceOp.RING)

Gradient Accumulation
^^^^^^^^^^^^^^^^^^^^^

Accumulate gradients across micro-batches without syncing every step using
``sync_frequency`` on the optimizer or ``gradient_accumulation_steps`` on the
``Trainer``:

.. code-block:: python

   dist_optimizer = DistributedOptimizer(
       base_optimizer=base_optimizer,
       model=dist_model,
       sync_frequency=4,  # sync every 4 steps
   )

Data Loading
------------

Prefetching
^^^^^^^^^^^

Hide I/O latency with the built-in prefetch queue:

.. code-block:: python

   from distensor.data import DataLoader

   loader = DataLoader(
       source=source,
       global_batch_size=256,
       micro_batch_size=8,
       dp_degree=4,
       prefetch_batches=4,
       num_workers=2,
       pin_memory=True,
   )

Batch Size
^^^^^^^^^^

Larger global batches improve compute/communication ratio. Start with the
largest that fits and scale LR accordingly (e.g. linear rule:
``lr = base_lr × global_batch_size / 256``).

Memory Optimization
-------------------

ZeRO Strategies
^^^^^^^^^^^^^^^

Shard optimizer state, gradients, or parameters via
``ParallelConfig.optimizer_strategy``. Values come from ``OptimizerStrategy``:
``dp``, ``zero1``, ``zero2``, ``zero3``.

.. code-block:: python

   from distensor.core import OptimizerStrategy, ParallelConfig

   config = ParallelConfig(
       data_parallel=8,
       optimizer_strategy=OptimizerStrategy.ZERO3,
   )

Tensor and Pipeline Parallelism
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If a single replica's memory is the limit, increase ``tensor_parallel`` or
``pipeline_parallel`` instead of reducing batch size.

Benchmarking
------------

Use ``profile_training`` to compare configurations before and after changes:

.. code-block:: python

   from distensor.profiling import profile_training

   result = profile_training(dist_model, num_steps=20, warmup_steps=2)
   print(result.summary())
   print(f"Throughput: {result.actual_throughput:.1f} samples/sec")
   print(f"Step time:  {result.actual_time_per_step_ms:.1f} ms")
   print(f"Bottleneck: {result.bottleneck} ({result.bottleneck_details})")

Tuning Checklist
----------------

1. **Pipeline**: use ``1f1b``; ``gradient_accumulation_steps >= 4 × pp``.
2. **TP**: keep intra-node; verify step time with the profiler.
3. **DP**: tune ``bucket_size_mb``; pick ``allreduce_op`` for your topology.
4. **Memory**: step up ``optimizer_strategy`` (``zero1`` → ``zero3``) or
   increase ``tensor_parallel`` / ``pipeline_parallel`` before shrinking
   batches.
5. **Data**: set ``prefetch_batches`` >= 4; enable ``pin_memory`` for GPU.

See Also
--------

- :doc:`profiling` - Detailed profiling
- :doc:`/architecture/optimization/opportunities` - Optimization opportunities
