Recovery and Fault Tolerance
============================

Handle failures and recover training jobs.

Failure Detection
-----------------

disTensor detects failures at multiple levels:

Worker Failures
^^^^^^^^^^^^^^^

The Hub detects worker failures via missed heartbeats (default: 30 seconds).

.. code-block:: text

   Worker ──heartbeat──► Hub
   Worker ──heartbeat──► Hub
   Worker ──────×───────► Hub (timeout)
           │
           └── Hub marks worker as FAILED

Training Failures
^^^^^^^^^^^^^^^^^

The Trainer surfaces worker-side errors as ``TrainingError`` with the
offending worker's id in ``details``. Network hiccups surface as
``CommunicationError``.

Network Failures
^^^^^^^^^^^^^^^^

gRPC retries with exponential backoff inside
``distensor.comm.grpc_client.retry_call`` (default: 3 attempts, 1s base
delay). Retries are only applied to idempotent calls — the checkpoint
save path retries ``SaveCheckpointShard`` automatically, while
non-idempotent calls like ``ForwardBackward`` surface the error to the
caller on the first failure.

Manual Recovery
---------------

Today, recovery is **driver-side**: catch the training exception, rebuild
the ``Trainer`` with a fresh topology that excludes the failed worker,
and resume from the latest checkpoint via ``trainer.run(..., resume_from=...)``.

.. code-block:: python

   from distensor.core.exceptions import CommunicationError, TrainingError
   from distensor.training import Trainer

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
   )

   try:
       result = trainer.run(data_loader, epochs=10)
   except (TrainingError, CommunicationError) as e:
       print(f"Training failed: {e.message}")
       print(f"Details: {e.details}")

       # Request replacement workers from the hub and rebuild the trainer
       # with a new topology + endpoint map.
       new_trainer = Trainer(
           model=dist_model,
           optimizer=dist_optimizer,
           hub_endpoint="localhost:50051",
           topology=new_topology,
           node_endpoints=new_endpoints,
       )
       new_trainer.run(
           data_loader,
           epochs=10,
           resume_from="checkpoints/latest",
       )

The ``resume_from`` argument is passed to ``Trainer.run()`` (not the
constructor) and triggers ``load_checkpoint`` on the restored path
before the training loop starts.

.. note::

   There is no ``auto_recovery=True`` flag on the Trainer today. The
   fully automatic detect-pause-replace-restore-resume flow described in
   earlier design docs is aspirational; what exists now is the
   mechanism above (raise → catch → rebuild → resume) plus the building
   blocks (heartbeats, checkpointing, topology reassignment) to
   implement automation on top when needed.

Checkpoint-Based Recovery
-------------------------

To make manual recovery fast, checkpoint regularly. Because the Trainer
tears down worker connections in ``trainer.run()``'s ``finally`` block,
a save that runs **after** ``run()`` returns would silently fall
through to the single-process ``save_local`` path and persist stale
initial weights. Drive the save from a ``TrainingCallback`` instead,
so the save hook fires while workers are still live and routes
through ``DistributedCheckpointer.save_distributed``:

.. code-block:: python

   from distensor.training import Trainer
   from distensor.training.hooks import TrainingCallback


   class PeriodicCheckpoint(TrainingCallback):
       """Save every N steps via the distributed path."""

       def __init__(self, path_template: str, every_n_steps: int) -> None:
           self._template = path_template
           self._every = every_n_steps

       def on_step_end(self, trainer, state, result) -> None:
           if state.step > 0 and state.step % self._every == 0:
               trainer.save_checkpoint(self._template.format(step=state.step))


   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
       callbacks=[PeriodicCheckpoint("checkpoints/step_{step:06d}", every_n_steps=500)],
   )
   result = trainer.run(data_loader, epochs=10)

   # Later, in a recovery process:
   new_trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
   )
   new_trainer.run(data_loader, epochs=10, resume_from="checkpoints/step_005000")

Why a callback and not a line in the training loop? The
orchestrator-level training loop lives *inside* ``trainer.run()`` — you
can only get at it by registering a callback. Saving from outside
``run()`` misses the live-worker window. See
:doc:`/runbooks/fault-management/checkpointing` for the full rationale
and the list of hook points.

Preemption Handling
-------------------

For spot/preemptible workers, a signal handler can still call
``trainer.save_checkpoint(path)`` directly because it fires *while*
``trainer.run()`` is mid-execution — workers are still live and the
distributed save path applies:

.. code-block:: python

   import signal

   def handle_preemption(signum, frame):
       print("Preemption signal received, saving checkpoint...")
       trainer.save_checkpoint("checkpoints/preempted")
       raise SystemExit("Preempted")

   signal.signal(signal.SIGTERM, handle_preemption)

   try:
       result = trainer.run(data_loader, epochs=10)
   except SystemExit:
       pass  # Already saved checkpoint

.. warning::

   Avoid issuing any *other* distensor gRPC calls from inside a signal
   handler. The gRPC client is not async-signal-safe and may deadlock
   if the interrupted thread held a lock. ``save_checkpoint`` is
   tolerated because the happy path is dominated by worker-side writes,
   but longer-running operations (``train_step``, ``load_checkpoint``)
   should be scheduled onto the main loop instead.

Best Practices
--------------

1. **Checkpoint frequently**: Every 500-1000 steps for large models, via
   a ``TrainingCallback`` so the save reaches the distributed path.
2. **Use cloud storage**: S3/GCS for checkpoints survives node failures.
   ``CheckpointManager`` auto-detects the backend from the ``s3://`` /
   ``gs://`` path prefix.
3. **Validate numerical correctness**: The sandbox
   :doc:`/architecture/data-plane/numerical-correctness` scenario exercises
   the full save + reconstruct path against a single-process torch
   reference — run it after any change to the checkpoint, DP sync, or
   optimizer code to catch correctness regressions before they reach
   production.
4. **Monitor heartbeats**: Track the ``distensor_workers_total`` metric
   on the hub dashboard.
5. **Lease headroom**: Extend cloud-plane worker leases before expiry
   (15 min buffer) to avoid spurious failures mid-step.

See Also
--------

- :doc:`checkpointing` — checkpoint configuration and the two-path model
- :doc:`/architecture/data-plane/numerical-correctness` — end-to-end numerical validation
- :doc:`troubleshooting` — debugging failures
- :doc:`/runbooks/job-management/worker-allocation` — requesting replacements
