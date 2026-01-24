Optimizer Configuration
=======================

Configure distributed optimizers for training.

.. seealso::

   Module reference: :doc:`/modules/optim`

DistributedOptimizer
--------------------

Wrap your PyTorch optimizer with ``DistributedOptimizer``:

.. code-block:: python

   import torch
   from distensor.optim import DistributedOptimizer

   # Create base optimizer
   base_optimizer = torch.optim.AdamW(
       dist_model.parameters(),
       lr=1e-4,
       weight_decay=0.01,
   )

   # Wrap for distributed training
   dist_optimizer = DistributedOptimizer(
       base_optimizer=base_optimizer,
       model=dist_model,
   )

The ``DistributedOptimizer``:

- Coordinates gradient synchronization across DP replicas
- Handles gradient scaling for DP averaging
- Manages optimizer state for checkpointing

Gradient Synchronization
------------------------

By default, gradients are synchronized at ``optimizer.step()`` using Ring AllReduce:

.. code-block:: text

   Backward pass completes
         │
         ▼
   SyncGradients (Ring AllReduce)
         │
         ▼
   Scale by 1/dp_degree
         │
         ▼
   Optimizer.step()

Gradient Clipping
-----------------

Configure gradient clipping:

.. code-block:: python

   dist_optimizer = DistributedOptimizer(
       base_optimizer=base_optimizer,
       model=dist_model,
       grad_clip_norm=1.0,        # Max gradient norm
       grad_clip_value=None,      # Or max absolute value
   )

Learning Rate Schedulers
------------------------

Use standard PyTorch schedulers:

.. code-block:: python

   from torch.optim.lr_scheduler import CosineAnnealingLR

   scheduler = CosineAnnealingLR(dist_optimizer.base_optimizer, T_max=10000)

   for step in range(num_steps):
       result = trainer.train_step(batch, labels)
       scheduler.step()

ZeRO Strategies
---------------

For large models, use ZeRO to reduce memory per worker:

.. code-block:: python

   from distensor.optim import DistributedOptimizer, OptimizerStrategy

   # ZeRO-1: Partition optimizer states
   dist_optimizer = DistributedOptimizer(
       base_optimizer=base_optimizer,
       model=dist_model,
       strategy=OptimizerStrategy.ZERO_1,
   )

   # ZeRO-2: Partition optimizer states + gradients
   dist_optimizer = DistributedOptimizer(
       base_optimizer=base_optimizer,
       model=dist_model,
       strategy=OptimizerStrategy.ZERO_2,
   )

   # ZeRO-3: Partition optimizer states + gradients + parameters
   dist_optimizer = DistributedOptimizer(
       base_optimizer=base_optimizer,
       model=dist_model,
       strategy=OptimizerStrategy.ZERO_3,
   )

.. list-table::
   :header-rows: 1

   * - Strategy
     - Memory Savings
     - Communication
   * - Classic DP
     - None
     - AllReduce gradients
   * - ZeRO-1
     - Optimizer state
     - AllReduce gradients + AllGather params
   * - ZeRO-2
     - Optimizer + gradients
     - ReduceScatter + AllGather
   * - ZeRO-3
     - Everything
     - AllGather params during forward/backward

Gradient Bucketing
------------------

For large models, gradients are bucketed for efficient AllReduce:

.. code-block:: python

   dist_optimizer = DistributedOptimizer(
       base_optimizer=base_optimizer,
       model=dist_model,
       bucket_size_mb=25.0,    # Bucket size for AllReduce
   )

Larger buckets reduce AllReduce count but increase memory.

See Also
--------

- :doc:`training-loop` - Training step API
- :doc:`/architecture/training-stack/optimizer` - Gradient sync internals
- :doc:`/runbooks/advanced/performance-tuning` - Tuning optimizer performance
