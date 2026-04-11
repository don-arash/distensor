Checkpointing and Recovery
==========================

Save and restore distributed training state.

Periodic Checkpointing via Callbacks
------------------------------------

``Trainer`` does not have a built-in ``checkpoint_every_n_steps``
constructor argument. Instead, register a ``TrainingCallback`` that
calls ``trainer.save_checkpoint(path)`` from one of the training hooks:

.. code-block:: python

   from distensor.training import Trainer, TrainingCallback
   from distensor.training.hooks import TrainingState


   class PeriodicCheckpoint(TrainingCallback):
       def __init__(self, path_template: str, every_n_steps: int) -> None:
           self._template = path_template
           self._every = every_n_steps

       def on_step_end(self, trainer, state: TrainingState, result) -> None:
           if state.step > 0 and state.step % self._every == 0:
               trainer.save_checkpoint(self._template.format(step=state.step))


   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
       callbacks=[PeriodicCheckpoint("checkpoints/step_{step:06d}", every_n_steps=500)],
   )
   result = trainer.run(data_loader, epochs=10)

Why a callback and not a loop-level call? The ``Trainer`` tears down
worker connections in ``trainer.run()``'s ``finally`` block
(``_teardown_workers``), so any ``trainer.save_checkpoint`` call issued
**after** ``run()`` returns will silently fall through to the
legacy single-process ``save_local`` path and persist the driver's
stale initial weights instead of the real post-step state. The
callback hooks all fire *inside* the ``try`` block with workers still
live, so the save correctly routes through
``DistributedCheckpointer.save_distributed``. See
:doc:`/runbooks/advanced/custom-callbacks` for the complete hook
surface and the
:ref:`distributed-checkpoint-callback` template.

Manual Checkpointing Mid-Training
---------------------------------

When you drive the loop yourself with ``trainer.train_step()`` instead
of ``trainer.run()``, you control when workers are torn down and can
call ``trainer.save_checkpoint`` directly between steps. This requires
manually invoking ``trainer._setup_workers()`` first:

.. code-block:: python

   trainer = Trainer(model=dist_model, optimizer=dist_optimizer, hub_endpoint="localhost:50051")
   trainer._setup_workers()
   trainer._load_model_shards()
   try:
       for step, batch in enumerate(data_loader):
           trainer.train_step(batch["input_ids"], batch["labels"])
           if step % 500 == 0:
               trainer.save_checkpoint(f"checkpoints/step_{step:06d}")
   finally:
       trainer._teardown_workers()

This pattern is used by the ``grad_correctness`` scenario (indirectly,
via the ``on_train_end`` hook rather than a bare try/finally) and by
tests that need full control over the setup/teardown boundary. It is
not the recommended public API — prefer the callback pattern above.

Resume from Checkpoint
----------------------

``resume_from`` is an argument to ``Trainer.run()``, not the
constructor. Passing it triggers ``load_checkpoint`` before the
training loop starts:

.. code-block:: python

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
   )

   # Training resumes from the specified checkpoint
   result = trainer.run(
       data_loader,
       epochs=10,
       resume_from="checkpoints/step_005000",
   )

Checkpoint Contents
-------------------

Distributed checkpoints include:

- **Model shards**: Each worker's portion of the model
- **Optimizer state**: Per-shard optimizer state (momentum, variance)
- **Training state**: Current step, epoch, RNG states
- **Topology**: Shard-to-worker mapping for validation

How the distributed save path works
-----------------------------------

When ``Trainer.save_checkpoint(path)`` is called against a live
distributed run (``self._client_managers`` populated and ``self._topology``
set), it routes through ``DistributedCheckpointer.save_distributed``:

1. Every worker in ``Trainer._topology`` is asked to dump its own
   post-step shard via the ``SaveCheckpointShard`` gRPC call. The
   driver **never** reads parameter tensors from its local model copy
   — in a real distributed run, the driver's copy holds only the
   initial weights used for the compile step.
2. Each worker writes its shard to
   ``{path}/dp{dp}_tp{tp}_pp{pp}/model_{node_id}.pt`` on the shared
   checkpoint volume, so the directory layout encodes the topology
   coordinate even if the manifest is lost.
3. The coordinator writes ``{path}/manifest.json`` with one
   ``ShardFileInfo`` per worker, tagged with the writing worker's
   ``(pp_stage, dp_rank, tp_rank)``. The topology is the authoritative
   source when the caller (i.e. the ``Trainer``) supplies it; for
   out-of-band tools that lack a topology, the worker's self-reported
   ``ShardLocation`` now carries ``tp_rank`` natively as a fallback.
4. The underlying ``LocalStorage`` is rooted at ``Path("/")`` so the
   absolute ``checkpoint_dir`` can pass through the storage backend
   unchanged — the ``parent/manifest.json`` path layout avoids a
   double-rooted manifest.

For single-process (non-distributed) mode, ``save_checkpoint`` falls
back to ``save_local``, which snapshots the driver's local
``model.state_dict()`` directly.

For numerical validation that the distributed save path is producing
correct post-step weights, see the sandbox
:doc:`/runbooks/advanced/gradient-correctness` scenario.

Checkpoint Storage
------------------

Checkpoints can be stored locally or in cloud storage:

.. code-block:: python

   # Local filesystem
   trainer = Trainer(..., checkpoint_dir="/local/path")

   # S3 (requires distensor[cloud])
   trainer = Trainer(..., checkpoint_dir="s3://bucket/checkpoints")

   # GCS
   trainer = Trainer(..., checkpoint_dir="gs://bucket/checkpoints")

Failure Recovery
----------------

When a worker fails during training:

1. The hub detects the failure via missed heartbeats
2. Training pauses automatically
3. A replacement worker is allocated (if available)
4. The trainer restores the failed worker's shard from the latest checkpoint
5. Training resumes

Best Practices
--------------

1. **Checkpoint frequency**: Balance between recovery time and storage/overhead.
   Recommended: every 500-1000 steps for large models.

2. **Checkpoint retention**: Keep the last N checkpoints to limit storage.
   The trainer auto-prunes older checkpoints by default.

3. **Async checkpointing**: Checkpointing runs asynchronously to minimize
   training overhead. The trainer ensures consistency.

4. **Validate on restore**: The trainer validates topology matches when
   resuming. Mismatched topologies require re-sharding.
