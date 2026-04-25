Custom Callbacks
================

Extend training behavior with hooks and callbacks.

.. seealso::

   Module reference: :doc:`/modules/training`

Built-in Callbacks
------------------

disTensor ships two built-in callbacks in
``distensor.training.hooks``:

.. code-block:: python

   from distensor.training import (
       EarlyStoppingCallback,
       LoggingCallback,
       Trainer,
   )

   callbacks = [
       LoggingCallback(log_every_n_steps=10),
       EarlyStoppingCallback(patience=100, min_delta=0.001),
   ]

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
       callbacks=callbacks,
   )

There is intentionally **no built-in** ``CheckpointCallback`` yet —
checkpointing policy (frequency, path template, what counts as a
milestone) varies enough between workloads that the project prefers a
copy-paste template over a rigid class hierarchy. A ready-to-use
template appears in the
:ref:`distributed-checkpoint-callback` section below.

TrainingCallback Interface
--------------------------

Implement custom callbacks by subclassing
:class:`distensor.training.TrainingCallback`. Every hook receives the
live ``Trainer`` plus a :class:`distensor.training.hooks.TrainingState`
snapshot; step-level hooks additionally receive a
:class:`distensor.training.StepResult`. All methods are optional and
have default no-op implementations, so override only the hooks you
care about.

.. code-block:: python

   from distensor.training import StepResult, TrainingCallback
   from distensor.training.hooks import TrainingState


   class MyCallback(TrainingCallback):
       """Illustrates the full hook surface."""

       def on_train_begin(self, trainer, state: TrainingState) -> None:
           print(f"Training started at step {state.step}")

       def on_train_end(self, trainer, state: TrainingState) -> None:
           print(f"Training finished at step {state.step}")

       def on_epoch_begin(self, trainer, state: TrainingState) -> None:
           print(f"Epoch {state.epoch} started")

       def on_epoch_end(self, trainer, state: TrainingState) -> None:
           print(f"Epoch {state.epoch} done")

       def on_step_begin(self, trainer, state: TrainingState) -> None:
           pass

       def on_step_end(
           self, trainer, state: TrainingState, result: StepResult
       ) -> None:
           if result.loss < 0.1:
               print(f"Low loss achieved at step {state.step}")

       def on_checkpoint_save(
           self, trainer, state: TrainingState, path: str
       ) -> None:
           print(f"Checkpoint saved to {path}")

       def should_stop(self, trainer, state: TrainingState) -> bool:
           """Return True to request early stopping."""
           return False

When the training loop invokes ``should_stop`` at every step, a ``True``
return from **any** callback stops training cleanly at the next epoch
boundary.

.. _distributed-checkpoint-callback:

Example: Distributed Checkpoint Callback
----------------------------------------

This is the pattern the sandbox's
:class:`sandbox.orchestrator.SandboxOrchestrator` uses, and it is the
**only** correct way to trigger a distributed checkpoint during training:

.. code-block:: python

   from pathlib import Path
   from distensor.training import TrainingCallback
   from distensor.training.hooks import TrainingState


   class DistributedCheckpointCallback(TrainingCallback):
       """Save a distributed checkpoint at the end of every epoch.

       Saving from ``on_epoch_end`` (or ``on_train_end``) fires the hook
       *inside* ``Trainer.run()``'s ``try`` block, while
       ``_client_managers`` and ``_topology`` are still populated.
       ``Trainer.save_checkpoint`` then routes through
       ``DistributedCheckpointer.save_distributed``, which asks every
       worker to dump its own post-step shard via
       ``SaveCheckpointShard``. Saving *after* ``trainer.run()`` returns
       would silently fall through to the legacy single-process path
       and persist the driver's stale initial weights instead.
       """

       def __init__(self, path_template: str) -> None:
           self._template = path_template

       def on_epoch_end(self, trainer, state: TrainingState) -> None:
           path = Path(self._template.format(epoch=state.epoch))
           path.mkdir(parents=True, exist_ok=True)
           manifest = trainer.save_checkpoint(str(path))
           print(
               f"Saved distributed checkpoint to {path}: "
               f"{len(manifest.shard_files)} model shards, "
               f"DP={manifest.model_info.data_parallel} "
               f"TP={manifest.model_info.tensor_parallel} "
               f"PP={manifest.model_info.pipeline_parallel}"
           )


   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
       callbacks=[DistributedCheckpointCallback("checkpoints/epoch_{epoch:04d}")],
   )
   trainer.run(data_loader, epochs=10)

See :doc:`/runbooks/fault-management/checkpointing` for the full
explanation of why the timing matters, and
:doc:`/architecture/data-plane/numerical-correctness` for the end-to-end
numerical validation scenario that exercises this same path.

Example: Weights & Biases Logging
---------------------------------

.. code-block:: python

   import wandb
   from distensor.training import StepResult, TrainingCallback
   from distensor.training.hooks import TrainingState


   class WandbCallback(TrainingCallback):
       """Log metrics to Weights & Biases."""

       def __init__(self, project: str, run_name: str | None = None) -> None:
           self.project = project
           self.run_name = run_name

       def on_train_begin(self, trainer, state: TrainingState) -> None:
           wandb.init(project=self.project, name=self.run_name)
           config = trainer._model.parallel_config  # DistributedModel
           wandb.config.update(
               {
                   "dp_degree": config.data_parallel,
                   "tp_degree": config.tensor_parallel,
                   "pp_degree": config.pipeline_parallel,
               }
           )

       def on_step_end(
           self, trainer, state: TrainingState, result: StepResult
       ) -> None:
           wandb.log(
               {
                   "loss": result.loss,
                   "step": state.step,
                   "grad_norm": result.grad_norm,
               }
           )

       def on_train_end(self, trainer, state: TrainingState) -> None:
           wandb.finish()


   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
       callbacks=[WandbCallback(project="my-training")],
   )

Example: Dynamic Learning Rate
------------------------------

.. code-block:: python

   from distensor.training import TrainingCallback
   from distensor.training.hooks import TrainingState


   class WarmupCallback(TrainingCallback):
       """Linear warmup for learning rate.

       Mutates the underlying torch optimizer's param groups directly.
       ``trainer._optimizer`` is the DistributedOptimizer;
       ``._base_optimizer`` exposes the wrapped ``torch.optim.Optimizer``.
       """

       def __init__(self, warmup_steps: int, target_lr: float) -> None:
           self.warmup_steps = warmup_steps
           self.target_lr = target_lr

       def on_step_begin(self, trainer, state: TrainingState) -> None:
           if state.step >= self.warmup_steps:
               return
           lr = self.target_lr * (state.step + 1) / self.warmup_steps
           for group in trainer._optimizer._base_optimizer.param_groups:
               group["lr"] = lr

Example: Early-Exit on Loss Plateau
-----------------------------------

.. code-block:: python

   from distensor.training import StepResult, TrainingCallback
   from distensor.training.hooks import TrainingState


   class PlateauStop(TrainingCallback):
       """Stop training if loss hasn't improved in N steps."""

       def __init__(self, patience: int, min_delta: float = 0.0) -> None:
           self._patience = patience
           self._min_delta = min_delta
           self._best: float | None = None
           self._since_improvement = 0

       def on_step_end(
           self, trainer, state: TrainingState, result: StepResult
       ) -> None:
           if self._best is None or result.loss < self._best - self._min_delta:
               self._best = result.loss
               self._since_improvement = 0
           else:
               self._since_improvement += 1

       def should_stop(self, trainer, state: TrainingState) -> bool:
           return self._since_improvement >= self._patience

Callback Ordering
-----------------

Callbacks are executed in the order they're passed to the ``Trainer``
constructor. For the hook surface that's side-effect-sensitive (e.g.
``on_step_begin``/``on_step_end``), this order is the observable order
of invocation:

.. code-block:: python

   callbacks = [
       WarmupCallback(warmup_steps=1000, target_lr=1e-4),        # 1st
       LoggingCallback(log_every_n_steps=10),                    # 2nd
       DistributedCheckpointCallback("checkpoints/e{epoch:03d}"),  # 3rd
   ]

``should_stop`` aggregates across callbacks with an OR: if **any**
callback returns ``True``, training stops at the next step boundary.

See Also
--------

- :doc:`/runbooks/training-lifecycle/training-loop` — Trainer API
- :doc:`/runbooks/fault-management/checkpointing` — distributed save path and timing rules
- :doc:`/architecture/data-plane/numerical-correctness` — numerical validation of the save path
- :doc:`profiling` — profiling callbacks
