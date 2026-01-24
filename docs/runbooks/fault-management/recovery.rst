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
The Trainer receives ``MicroBatchResult.success=False`` on worker errors.

Network Failures
^^^^^^^^^^^^^^^^
gRPC retries with exponential backoff (default: 3 attempts, 1s base delay).

Automatic Recovery
------------------

When a worker fails during training:

1. **Detection**: Hub detects missed heartbeat
2. **Pause**: Training pauses automatically
3. **Replacement**: New worker allocated (if available)
4. **Restore**: Failed worker's shard restored from checkpoint
5. **Resume**: Training continues

Enable automatic recovery:

.. code-block:: python

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
       auto_recovery=True,           # Enable automatic recovery
       checkpoint_dir="checkpoints", # Required for recovery
   )

Manual Recovery
---------------

For manual control, handle failures explicitly:

.. code-block:: python

   from distensor.core.exceptions import TrainingError, WorkerFailedError

   try:
       result = trainer.run(data_loader, epochs=10)
   except WorkerFailedError as e:
       print(f"Worker {e.worker_id} failed: {e.message}")

       # Request replacement workers
       new_allocations = request_replacement_workers(e.failed_positions)

       # Resume from checkpoint
       trainer = Trainer(
           model=dist_model,
           optimizer=dist_optimizer,
           resume_from="checkpoints/latest",
           topology=new_topology,
           node_endpoints=new_endpoints,
       )
       result = trainer.run(data_loader, epochs=10)
   except TrainingError as e:
       print(f"Training failed: {e.message}")
       # Handle other errors

Checkpoint-Based Recovery
-------------------------

Regular checkpoints enable recovery from any failure:

.. code-block:: python

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
       checkpoint_dir="checkpoints",
       checkpoint_every_n_steps=500,
   )

   # If training fails, resume from latest checkpoint
   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       resume_from="checkpoints/latest",  # Auto-find latest
   )
   result = trainer.run(data_loader, epochs=10)

Preemption Handling
-------------------

For spot/preemptible workers, handle preemption signals:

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

Best Practices
--------------

1. **Checkpoint frequently**: Every 500-1000 steps for large models
2. **Use cloud storage**: S3/GCS for checkpoints survives node failures
3. **Monitor heartbeats**: Track ``distensor_workers_total`` metric
4. **Test recovery**: Run failure injection tests in sandbox
5. **Lease headroom**: Extend leases before expiry (15 min buffer)

See Also
--------

- :doc:`checkpointing` - Checkpoint configuration
- :doc:`troubleshooting` - Debugging failures
- :doc:`/runbooks/job-management/worker-allocation` - Requesting replacements
