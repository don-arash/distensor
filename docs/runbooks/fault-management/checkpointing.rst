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

Periodic Checkpointing via Callback
-----------------------------------

To checkpoint every N steps inside ``trainer.run()``, write a small
:class:`~distensor.training.TrainingCallback` that delegates to
``trainer.save_checkpoint`` from ``on_step_end``. The callback fires
while workers are live, so the save routes through
``DistributedCheckpointer.save_distributed`` correctly:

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
   trainer.run(data_loader, epochs=10)

The callback pattern is the recommended public API. See
:doc:`/runbooks/advanced/custom-callbacks` for the full hook surface.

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
:doc:`/architecture/data-plane/numerical-correctness` scenario.

Checkpoint Storage
------------------

The storage backend is derived from the ``path`` argument passed to
``trainer.save_checkpoint(path)`` / ``trainer.load_checkpoint(path)``.
``distensor.checkpoint.get_storage_backend`` parses the URI scheme:

.. code-block:: python

   # Local filesystem
   trainer.save_checkpoint("/local/path/step_1000")
   trainer.save_checkpoint("file:///local/path/step_1000")

   # AWS S3 (requires boto3)
   trainer.save_checkpoint("s3://my-bucket/checkpoints/step_1000")

   # Google Cloud Storage (requires google-cloud-storage)
   trainer.save_checkpoint("gs://my-bucket/checkpoints/step_1000")

Backends are implemented in ``distensor.checkpoint.storage``
(``LocalStorage``, ``S3Storage``, ``GCSStorage``).

Failure Recovery
----------------

Recovery today is **driver-side** — there is no automatic pause / replace
/ resume flow in the ``Trainer``. The building blocks below are in
place; orchestration on top of them is the caller's responsibility:

1. The hub detects the failure via missed worker heartbeats.
2. ``trainer.run()`` raises ``TrainingError`` (or ``CommunicationError``)
   and tears down worker connections.
3. The driver catches the exception, requests replacement workers, and
   rebuilds ``Trainer`` with a fresh topology + endpoint map.
4. ``trainer.run(..., resume_from=path)`` triggers ``load_checkpoint``
   and reloads every worker's shard from the checkpoint directory.

See :doc:`recovery` for the full pattern.

Best Practices
--------------

1. **Checkpoint frequency**: Balance between recovery time and storage/overhead.
   Recommended: every 500-1000 steps for large models.

2. **Checkpoint retention**: Prune old checkpoints from your driver or
   scheduler — the library does not auto-prune.

3. **Validate on restore**: Each worker's shard is matched by topology
   coordinate (``dp``/``tp``/``pp``) from the manifest. Mismatched
   topologies require re-sharding before resume.
