Optimizer Architecture
======================

Distributed optimizer and gradient synchronization.

.. seealso::

   Module reference: :doc:`/modules/optim`

Overview
--------

.. mermaid::

   flowchart TB
       subgraph DistOpt["distensor.optim"]
           DO[DistributedOptimizer]
           BO[base_optimizer<br/>torch.optim.Optimizer]
           GS[GradientSynchronizer]
           CL["clip_grad_norm /<br/>clip_grad_value"]
           AR["AllReduce<br/>(ring/tree/...)"]
           SS[SyncStats]

           DO --> GS
           DO --> CL
           DO --> BO
           GS --> AR
           GS --> SS
       end

       style DistOpt fill:#e3f2fd

DistributedOptimizer
--------------------

Wraps a PyTorch optimizer, adds DP gradient sync, clipping, accumulation,
and NaN handling:

.. code-block:: python

   import torch
   from distensor.core.config import ParallelConfig
   from distensor.nn import DistributedModel, StageMapping
   from distensor.optim import DistributedOptimizer

   dist_model = DistributedModel(
       model, ParallelConfig(data_parallel=4), StageMapping.from_dict({0: ["0"]})
   )

   base = torch.optim.AdamW(dist_model.parameters(), lr=1e-4)
   optimizer = DistributedOptimizer(
       base_optimizer=base,
       model=dist_model,
       grad_clip=1.0,
       grad_clip_type="norm",        # or "value"
       sync_frequency=1,              # >1 enables gradient accumulation
       skip_on_nan=False,
       allreduce_algorithm=None,      # defaults to config
       bucket_size_mb=25.0,
       dp_context=None,               # optional collective context
   )

GradientSynchronizer
--------------------

Owns the AllReduce of parameter gradients across DP replicas. Buckets
parameters into flat buffers to amortize AllReduce latency.

.. code-block:: python

   from distensor.optim import GradientSynchronizer, create_dp_context

   sync = GradientSynchronizer(algorithm="ring", bucket_size_mb=25.0)

   # With an explicit CollectiveContext:
   stats = sync.sync_gradients(model.parameters(), context)

   # Or directly from a WorkerTopology DPGroup:
   stats = sync.sync_gradients_from_dp_group(model.parameters(), dp_group)

``algorithm`` is forwarded to ``distensor.primitives.create_allreduce`` and
may be any registered backend (``ring``, ``tree``, ``direct``, ...).
Setting ``bucket_size_mb=0`` disables bucketing and falls back to
per-parameter AllReduce.

``SyncStats`` returns ``grad_norm_before``, ``grad_norm_after``,
``num_params``, ``total_elements``, and ``sync_time_ms``.

Bucketing
~~~~~~~~~

.. mermaid::

   flowchart LR
       subgraph Gradients
           g1["g1: 1MB"]
           g2["g2: 5MB"]
           g3["g3: 10MB"]
           g4["g4: 8MB"]
           g5["g5: 3MB"]
       end
       subgraph B1["Bucket 1"]
           b1["g1+g2+g3"]
       end
       subgraph B2["Bucket 2"]
           b2["g4+g5"]
       end
       g1 --> b1
       g2 --> b1
       g3 --> b1
       g4 --> b2
       g5 --> b2
       b1 --> AR1[AllReduce]
       b2 --> AR2[AllReduce]

Gradient Averaging
------------------

``GradientSynchronizer`` constructs the AllReduce with
``ReduceOp.AVG`` - the primitive averages across participants, so no
explicit post-AllReduce scale-by-``1/dp_degree`` is applied in user code.

Gradient Clipping
-----------------

.. code-block:: python

   from distensor.optim import (
       clip_grad_norm,
       clip_grad_value,
       compute_grad_norm,
       compute_global_grad_norm,
       check_grad_health,
   )

   # Distributed-aware norm clipping (global norm when context is provided)
   total_norm = clip_grad_norm(
       model.parameters(),
       max_norm=1.0,
       norm_type=2.0,
       context=dp_context,   # None for single-worker / local mode
   )

   clip_grad_value(model.parameters(), clip_value=5.0)

   healthy, stats = check_grad_health(model.parameters())
   # stats: {"nan_count", "inf_count", "total_params"}

``compute_global_grad_norm`` AllReduces local ``norm^p`` values across the
DP group and takes the p-th root, so the returned norm matches a
single-process reference.

ZeRO-3 Sharding
---------------

``distensor.optim.zero3`` exposes the ZeRO-3 handle used by the model for
full parameter sharding:

.. code-block:: python

   from distensor.optim import (
       ParamShardSpec,
       Zero3ShardHandle,
       create_zero3_handle,
       estimate_optimizer_state_size,
   )

See :doc:`/architecture/data-plane/sync-patterns` for the AllGather /
ReduceScatter flows driven by the handle.

LR Schedulers
-------------

All schedulers are distributed-state-dict aware (``DistributedLRScheduler``):

.. code-block:: python

   from distensor.optim import (
       create_cosine_annealing_lr,
       create_linear_warmup_lr,
       create_one_cycle_lr,
       create_step_lr,
       create_warmup_cosine_lr,
   )

   scheduler = create_warmup_cosine_lr(
       optimizer, warmup_steps=1000, total_steps=10_000
   )

State Dict
----------

.. code-block:: python

   from distensor.optim import (
       DistributedOptimizerState,
       OptimizerStateMetadata,
       build_param_id_mapping,
       extract_state_dict,
       restore_state_dict,
   )

Used by the checkpoint subsystem to persist optimizer state across
distributed workers.

Integration with Training
-------------------------

.. mermaid::

   sequenceDiagram
       participant T as Trainer
       participant W as Workers
       Note over W: Backward pass completes
       T->>W: SyncGradients
       Note over W: AllReduce(AVG) via GradientSynchronizer
       T->>W: OptimizerStep
       Note over W: base_optimizer.step() + zero_grad()

See Also
--------

- :doc:`training-module` - Training loop
- :doc:`/architecture/data-plane/sync-patterns` - AllReduce patterns
- :doc:`/runbooks/training-lifecycle/optimizer-config` - User guide
