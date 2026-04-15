Optimizer Configuration
=======================

Configure distributed optimizers for training.

.. seealso::

   Module reference: :doc:`/modules/optim`

DistributedOptimizer
--------------------

:class:`~distensor.optim.DistributedOptimizer` wraps a standard PyTorch
optimizer. On ``step()`` it runs gradient-health checks, optional
clipping, AllReduce across DP replicas, and then the base optimizer
update:

.. code-block:: python

   import torch
   from distensor.optim import DistributedOptimizer

   base_optimizer = torch.optim.AdamW(
       dist_model.parameters(),
       lr=1e-4,
       weight_decay=0.01,
   )

   optimizer = DistributedOptimizer(
       base_optimizer=base_optimizer,
       model=dist_model,
       grad_clip=1.0,
       grad_clip_type="norm",
       sync_frequency=1,
       bucket_size_mb=25.0,
       skip_on_nan=False,
   )

Constructor arguments:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Argument
     - Meaning
   * - ``base_optimizer``
     - Any ``torch.optim.Optimizer`` (AdamW, SGD, …).
   * - ``model``
     - The :class:`~distensor.nn.DistributedModel` being optimized.
   * - ``grad_clip``
     - Clipping threshold; ``None`` disables clipping.
   * - ``grad_clip_type``
     - ``"norm"`` (default) or ``"value"``.
   * - ``sync_frequency``
     - Steps between DP gradient syncs. ``>1`` enables gradient
       accumulation; gradients are scaled by ``1 / sync_frequency``
       on sync.
   * - ``skip_on_nan``
     - If ``True``, skip the step on NaN/Inf grads instead of raising.
   * - ``bucket_size_mb``
     - Size (MB) of the flattened gradient buckets used for AllReduce.
   * - ``allreduce_algorithm``
     - Override the algorithm (defaults to
       ``ParallelConfig.allreduce_op``).
   * - ``dp_context``
     - Explicit DP collective context; required for real DP sync.
       In single-process/local mode it is ``None`` and DP sync is a
       no-op.

Training Loop
-------------

.. code-block:: python

   for batch, labels in loader:
       optimizer.zero_grad()
       result = dist_model.forward_backward(batch, labels)
       optimizer.step()

       print(f"loss={result.loss:.4f} grad_norm={optimizer.last_grad_norm}")

Gradient Clipping
-----------------

Clipping is applied before the DP AllReduce. Two modes are available
via ``grad_clip_type``:

.. code-block:: python

   # Norm clipping (L2)
   optimizer = DistributedOptimizer(base_optimizer, dist_model, grad_clip=1.0,
                                    grad_clip_type="norm")

   # Value clipping (per-element)
   optimizer = DistributedOptimizer(base_optimizer, dist_model, grad_clip=0.5,
                                    grad_clip_type="value")

The free functions :func:`~distensor.optim.clip_grad_norm`,
:func:`~distensor.optim.clip_grad_value`,
:func:`~distensor.optim.compute_grad_norm`, and
:func:`~distensor.optim.check_grad_health` are also exposed for custom
flows.

Gradient Accumulation
---------------------

Set ``sync_frequency > 1`` to accumulate gradients locally and sync
every N micro-steps:

.. code-block:: python

   optimizer = DistributedOptimizer(
       base_optimizer=base_optimizer,
       model=dist_model,
       sync_frequency=4,   # AllReduce every 4 backward passes
   )

On the sync step, accumulated gradients are scaled by
``1 / sync_frequency`` before the update.

Learning Rate Schedulers
------------------------

:class:`~distensor.optim.DistributedLRScheduler` wraps any
``torch.optim.lr_scheduler.LRScheduler``. The following convenience
constructors are available:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Function
     - Wraps
   * - :func:`~distensor.optim.create_cosine_annealing_lr`
     - ``CosineAnnealingLR``
   * - :func:`~distensor.optim.create_linear_warmup_lr`
     - ``LinearLR``
   * - :func:`~distensor.optim.create_one_cycle_lr`
     - ``OneCycleLR``
   * - :func:`~distensor.optim.create_warmup_cosine_lr`
     - Linear warmup + cosine (``SequentialLR``)
   * - :func:`~distensor.optim.create_step_lr`
     - ``StepLR``

.. code-block:: python

   from distensor.optim import create_warmup_cosine_lr

   scheduler = create_warmup_cosine_lr(
       optimizer,
       warmup_steps=1000,
       total_steps=10_000,
       min_lr=1e-6,
   )

   for step in range(num_steps):
       optimizer.zero_grad()
       result = dist_model.forward_backward(batch, labels)
       optimizer.step()
       scheduler.step()

To wrap a scheduler directly, pass it through
``DistributedLRScheduler(base_scheduler, optimizer)``.

ZeRO
----

disTensor ships one implemented ZeRO tier: **ZeRO-3** (full parameter
sharding, in :mod:`distensor.optim.zero3`). ZeRO-1 and ZeRO-2 are not
available as ``DistributedOptimizer`` options.

For ZeRO-3, build a shard handle via
:func:`~distensor.optim.create_zero3_handle`; it manages AllGather
before forward/backward and ReduceScatter for gradients, with optimizer
steps running against the locally held shard. See
:doc:`/architecture/training-stack/optimizer` for the full flow.

Checkpointing
-------------

``DistributedOptimizer.state_dict`` / ``load_state_dict`` serialize the
base optimizer state together with disTensor metadata (step count,
clipping configuration, sync frequency):

.. code-block:: python

   torch.save(optimizer.state_dict(), "checkpoint/optim.pt")
   optimizer.load_state_dict(torch.load("checkpoint/optim.pt", weights_only=True))

See Also
--------

- :doc:`training-loop` — training step API
- :doc:`/architecture/training-stack/optimizer` — gradient sync internals
- :doc:`/runbooks/advanced/performance-tuning` — tuning optimizer performance
