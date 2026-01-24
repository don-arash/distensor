Monitoring Runs
===============

Track training progress, metrics, and worker status using the Python API.

API Reference
-------------

Key functions and classes used in this guide:

- :func:`distensor.query_mesh` - Query mesh status
- :func:`distensor.get_allocation` - Get allocation details
- :func:`distensor.profiling.profile_training` - Profile training performance
- :class:`distensor.training.Trainer` - Training orchestrator
- :class:`distensor.training.trainer.StepResult` - Training step result
- :class:`distensor.training.LoggingCallback` - Console logging callback
- :class:`distensor.MeshInfo` - Mesh status information
- :class:`distensor.ProfileResult` - Profiling results

Training Progress
-----------------

Monitor progress with :class:`distensor.training.LoggingCallback` or
:meth:`distensor.training.Trainer.train_step`:

.. code-block:: python

   import distensor as ds
   from distensor.training import Trainer, LoggingCallback

   ds.init(mode="production")

   # Use logging callback for automatic progress tracking
   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint=allocation.hub_endpoint,
       job_id=allocation.job_id,
       topology=allocation.topology,
       node_endpoints=allocation.worker_endpoints,
       callbacks=[
           LoggingCallback(log_every_n_steps=10),
       ],
   )

   # Or monitor manually with train_step
   for batch in data_loader:
       result = trainer.train_step(batch["input_ids"], batch["labels"])

       print(f"Step {result.step}:")
       print(f"  Loss: {result.loss:.4f}")
       print(f"  Grad norm: {result.grad_norm:.4f}")
       print(f"  Forward: {result.forward_ms:.1f}ms")
       print(f"  Backward: {result.backward_ms:.1f}ms")
       print(f"  Sync: {result.sync_ms:.1f}ms")

Step Result Details
^^^^^^^^^^^^^^^^^^^

The :class:`distensor.training.trainer.StepResult` provides detailed metrics:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Attribute
     - Description
   * - ``loss``
     - Aggregated loss value
   * - ``grad_norm``
     - Gradient norm (before clipping)
   * - ``forward_ms``
     - Forward pass time in milliseconds
   * - ``backward_ms``
     - Backward pass time in milliseconds
   * - ``sync_ms``
     - Gradient sync time in milliseconds
   * - ``step_ms``
     - Optimizer step time in milliseconds
   * - ``step``
     - Current step number
   * - ``micro_batch_losses``
     - Per micro-batch losses
   * - ``used_workers``
     - Workers that participated in this step

Querying Topology
-----------------

Verify shard placement using :class:`distensor.comm.ClientManager`:

.. code-block:: python

   import distensor as ds
   from distensor.comm import ClientConfig, ClientManager
   from distensor.proto import GetTopologyRequest, JobId

   ds.init(mode="production")

   # Connect to hub
   manager = ClientManager(
       ClientConfig(
           endpoint=allocation.hub_endpoint,
           credentials=ds.get_session().api_key,
       )
   )

   try:
       # Get topology
       response = manager.sync.get_topology(
           GetTopologyRequest(job_id=JobId(uuid=allocation.job_id))
       )

       print(f"Topology for job {allocation.job_id}:")
       for worker in response.workers:
           print(f"  {worker.worker_id}:")
           print(f"    DP rank: {worker.dp_rank}")
           print(f"    TP rank: {worker.tp_rank}")
           print(f"    PP stage: {worker.pp_stage}")
           print(f"    Status: {worker.status}")
   finally:
       manager.close()

Worker Health Monitoring
------------------------

Use :func:`distensor.get_allocation` to check worker health:

.. code-block:: python

   import distensor as ds

   ds.init(mode="production")

   # Get allocation status
   allocation = ds.get_allocation(allocation_id)

   for worker in allocation.workers:
       print(f"\n{worker.node_id}:")
       print(f"  Status: {worker.status}")
       print(f"  Last heartbeat: {worker.last_heartbeat}")
       print(f"  GPU utilization: {worker.gpu_utilization}%")
       print(f"  Memory used: {worker.memory_used_gb:.1f}GB")

Profiling
---------

Use :func:`distensor.profiling.profile_training` for performance analysis:

.. code-block:: python

   import distensor as ds
   from distensor.profiling import profile_training

   ds.init(mode="production")

   # Profile a training run
   profile = profile_training(
       trainer=trainer,
       data_loader=data_loader,
       num_steps=100,
   )

   print(f"Average step time: {profile.avg_step_ms:.1f}ms")
   print(f"Throughput: {profile.samples_per_second:.1f} samples/s")
   print(f"\nBreakdown:")
   print(f"  Forward: {profile.forward_pct:.1f}%")
   print(f"  Backward: {profile.backward_pct:.1f}%")
   print(f"  Sync: {profile.sync_pct:.1f}%")
   print(f"  Optimizer: {profile.optimizer_pct:.1f}%")

   # Identify bottlenecks
   for bottleneck in profile.bottlenecks:
       print(f"\nBottleneck: {bottleneck.name}")
       print(f"  Impact: {bottleneck.impact_pct:.1f}%")
       print(f"  Suggestion: {bottleneck.suggestion}")

Training Callbacks
------------------

Use callbacks for structured monitoring:

.. code-block:: python

   from distensor.training import (
       Trainer,
       LoggingCallback,
       MetricsCallback,
       TensorBoardCallback,
       WandbCallback,
   )

   callbacks = [
       # Console logging
       LoggingCallback(log_every_n_steps=10),

       # Collect metrics for analysis
       MetricsCallback(),

       # TensorBoard integration
       TensorBoardCallback(log_dir="./runs/my_experiment"),

       # Weights & Biases integration
       WandbCallback(
           project="my-project",
           name="training-run-1",
       ),
   ]

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint=allocation.hub_endpoint,
       job_id=allocation.job_id,
       topology=allocation.topology,
       node_endpoints=allocation.worker_endpoints,
       callbacks=callbacks,
   )

Allocation Status
-----------------

Monitor allocation lease and usage:

.. code-block:: python

   import distensor as ds

   ds.init(mode="production")

   # Check allocation status
   allocation = ds.get_allocation(allocation_id)

   print(f"Status: {allocation.status}")
   print(f"Workers: {len(allocation.workers)}")
   print(f"Lease remaining: {allocation.lease_remaining_seconds}s")
   print(f"Cost so far: ${allocation.cost_accrued:.2f}")

   # Extend if running low
   if allocation.lease_remaining_seconds < 600:  # Less than 10 min
       ds.extend_allocation(
           allocation_id=allocation.allocation_id,
           additional_seconds=1800,
       )
       print("Extended lease by 30 minutes")

Mesh Metrics
------------

Use :func:`distensor.query_mesh` for overall mesh status:

.. code-block:: python

   import distensor as ds

   ds.init(mode="production")

   mesh = ds.query_mesh()

   print(f"Total workers: {mesh.total_workers}")
   print(f"Available workers: {mesh.available_workers}")
   print(f"Total GPU memory: {mesh.total_gpu_memory_gb:.1f}GB")
   print(f"Available GPU memory: {mesh.available_gpu_memory_gb:.1f}GB")

   print(f"\nBy GPU type:")
   for gpu_type, count in mesh.workers_by_gpu_type.items():
       print(f"  {gpu_type}: {count}")

   print(f"\nBy region:")
   for region, count in mesh.workers_by_region.items():
       print(f"  {region}: {count}")

See Also
--------

- :doc:`cloud-api` - Run management
- :doc:`worker-allocation` - Allocation details
- :doc:`/runbooks/advanced/profiling` - Advanced profiling
- :doc:`/runbooks/fault-management/troubleshooting` - Troubleshooting issues
