Custom Callbacks
================

Extend training behavior with hooks and callbacks.

.. seealso::

   Module reference: :doc:`/modules/training`

Built-in Callbacks
------------------

disTensor provides several built-in callbacks:

.. code-block:: python

   from distensor.training import (
       Trainer,
       LoggingCallback,
       EarlyStoppingCallback,
       CheckpointCallback,
   )

   callbacks = [
       LoggingCallback(log_every_n_steps=10),
       EarlyStoppingCallback(patience=100, min_delta=0.001),
       CheckpointCallback(every_n_steps=500, path="checkpoints"),
   ]

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
       callbacks=callbacks,
   )

TrainingCallback Interface
--------------------------

Implement custom callbacks by subclassing ``TrainingCallback``:

.. code-block:: python

   from distensor.training import TrainingCallback, StepResult

   class MyCallback(TrainingCallback):
       """Custom training callback."""

       def on_train_begin(self, trainer: "Trainer") -> None:
           """Called at the start of training."""
           print("Training started")

       def on_train_end(self, trainer: "Trainer", result: "TrainingResult") -> None:
           """Called at the end of training."""
           print(f"Training finished, final loss: {result.final_loss:.4f}")

       def on_step_begin(self, trainer: "Trainer", step: int) -> None:
           """Called before each training step."""
           pass

       def on_step_end(self, trainer: "Trainer", step: int, result: StepResult) -> None:
           """Called after each training step."""
           if result.loss < 0.1:
               print(f"Low loss achieved at step {step}")

       def on_epoch_begin(self, trainer: "Trainer", epoch: int) -> None:
           """Called at the start of each epoch."""
           print(f"Epoch {epoch} started")

       def on_epoch_end(self, trainer: "Trainer", epoch: int) -> None:
           """Called at the end of each epoch."""
           pass

       def on_checkpoint(self, trainer: "Trainer", path: str) -> None:
           """Called when a checkpoint is saved."""
           print(f"Checkpoint saved to {path}")

Example: Weights & Biases Logging
---------------------------------

.. code-block:: python

   import wandb
   from distensor.training import TrainingCallback, StepResult

   class WandbCallback(TrainingCallback):
       """Log metrics to Weights & Biases."""

       def __init__(self, project: str, run_name: str = None):
           self.project = project
           self.run_name = run_name

       def on_train_begin(self, trainer) -> None:
           wandb.init(project=self.project, name=self.run_name)
           wandb.config.update({
               "dp_degree": trainer.parallel_config.data_parallel,
               "tp_degree": trainer.parallel_config.tensor_parallel,
               "pp_degree": trainer.parallel_config.pipeline_parallel,
           })

       def on_step_end(self, trainer, step: int, result: StepResult) -> None:
           wandb.log({
               "loss": result.loss,
               "step": step,
               "learning_rate": trainer.get_lr(),
           })

       def on_train_end(self, trainer, result) -> None:
           wandb.finish()

   # Use it
   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
       callbacks=[WandbCallback(project="my-training")],
   )

Example: Gradient Monitoring
----------------------------

.. code-block:: python

   from distensor.training import TrainingCallback, StepResult

   class GradientMonitor(TrainingCallback):
       """Monitor gradient statistics."""

       def __init__(self, log_every: int = 100):
           self.log_every = log_every

       def on_step_end(self, trainer, step: int, result: StepResult) -> None:
           if step % self.log_every != 0:
               return

           total_norm = 0.0
           for p in trainer.model.parameters():
               if p.grad is not None:
                   param_norm = p.grad.data.norm(2)
                   total_norm += param_norm.item() ** 2
           total_norm = total_norm ** 0.5

           print(f"Step {step}: grad_norm={total_norm:.4f}")

           if total_norm > 100:
               print("WARNING: Gradient explosion detected!")

Example: Dynamic Learning Rate
------------------------------

.. code-block:: python

   from distensor.training import TrainingCallback, StepResult

   class WarmupCallback(TrainingCallback):
       """Linear warmup for learning rate."""

       def __init__(self, warmup_steps: int, target_lr: float):
           self.warmup_steps = warmup_steps
           self.target_lr = target_lr

       def on_step_begin(self, trainer, step: int) -> None:
           if step < self.warmup_steps:
               lr = self.target_lr * (step + 1) / self.warmup_steps
               for param_group in trainer.optimizer.param_groups:
                   param_group["lr"] = lr

Callback Ordering
-----------------

Callbacks are executed in the order they're provided:

.. code-block:: python

   callbacks = [
       WarmupCallback(warmup_steps=1000, target_lr=1e-4),  # First
       LoggingCallback(log_every_n_steps=10),              # Second
       CheckpointCallback(every_n_steps=500),              # Third
   ]

See Also
--------

- :doc:`/runbooks/training-lifecycle/training-loop` - Trainer API
- :doc:`profiling` - Profiling callbacks
