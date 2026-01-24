Creating and Managing Runs
==========================

This guide covers the full lifecycle of training runs using the Python API
with proper cloud authentication.

API Reference
-------------

Key functions and classes used in this guide:

- :func:`distensor.init` - Initialize session with mode and credentials
- :func:`distensor.query_mesh` - Query available mesh resources
- :func:`distensor.check_availability` - Check worker availability
- :func:`distensor.request_allocation` - Request worker allocation
- :func:`distensor.release_allocation` - Release allocated workers
- :func:`distensor.estimate_cost` - Estimate training costs
- :class:`distensor.ParallelConfig` - Parallelism configuration
- :class:`distensor.AllocationConstraints` - Allocation requirements
- :class:`distensor.training.Trainer` - Training orchestrator

Authentication Setup
--------------------

API keys are loaded automatically from environment or credentials file:

.. code-block:: bash

   # Option 1: Environment variable
   export DISTENSOR_API_KEY="dt_u_your_api_key_here"

   # Option 2: Credentials file
   mkdir -p ~/.distensor
   echo "dt_u_your_api_key_here" > ~/.distensor/credentials
   chmod 600 ~/.distensor/credentials

For local development with the sandbox:

.. code-block:: bash

   make sandbox-cloud-up
   make sandbox-cloud-migrate

Initialize Session
------------------

Use :func:`distensor.init` to start a session:

.. code-block:: python

   import distensor as ds

   # Production mode (requires API key)
   ds.init(mode="production")

   # Or sandbox mode for testing
   ds.init(mode="sandbox")

   # Explicit API key (overrides env/file)
   ds.init(mode="production", api_key="dt_u_...")

Query Available Resources
-------------------------

Use :func:`distensor.query_mesh` and :func:`distensor.check_availability`
to inspect resources before allocating:

.. code-block:: python

   import distensor as ds

   ds.init(mode="production")

   # Query the mesh
   mesh = ds.query_mesh()
   print(f"Available workers: {mesh.available_workers}")
   print(f"Total GPU memory: {mesh.total_gpu_memory_gb:.1f} GB")
   print(f"GPU types: {mesh.gpu_types}")

   # Check availability for your config
   config = ds.ParallelConfig(
       data_parallel=4,
       tensor_parallel=2,
       pipeline_parallel=2,
   )

   availability = ds.check_availability(config)
   print(f"Can allocate: {availability.can_allocate}")
   print(f"Wait time estimate: {availability.estimated_wait_seconds}s")

Request Worker Allocation
-------------------------

Use :func:`distensor.request_allocation` with :class:`distensor.AllocationConstraints`:

.. code-block:: python

   import distensor as ds

   ds.init(mode="production")

   # Define parallelism configuration
   config = ds.ParallelConfig(
       data_parallel=2,
       tensor_parallel=2,
       pipeline_parallel=2,
   )

   # Request allocation with constraints
   allocation = ds.request_allocation(
       constraints=ds.AllocationConstraints(
           worker_count=config.total_workers,
           min_gpu_memory_gb=40,
           preferred_gpu_types=["A100", "H100"],
           max_cost_per_hour=20.0,
           region="us-west",
           lease_duration_seconds=3600,
       ),
   )

   print(f"Allocation ID: {allocation.allocation_id}")
   print(f"Job ID: {allocation.job_id}")
   print(f"Hub endpoint: {allocation.hub_endpoint}")

   # Access allocated workers
   for worker in allocation.workers:
       print(f"  {worker.node_id}: {worker.endpoint}")
       print(f"    GPU: {worker.gpu_type} ({worker.gpu_memory_gb}GB)")
       print(f"    Position: DP={worker.dp_rank}, TP={worker.tp_rank}, PP={worker.pp_rank}")

The :class:`distensor.AllocationResult` includes:

- ``allocation_id`` - Unique allocation identifier
- ``job_id`` - Job ID for the training run
- ``hub_endpoint`` - Hub gRPC endpoint
- ``topology`` - Pre-built topology assignment
- ``worker_endpoints`` - Dict of node_id to endpoint mappings
- ``workers`` - List of :class:`distensor.AllocatedWorker` details

Create Trainer with Allocation
------------------------------

Use :class:`distensor.training.Trainer` with the allocation:

.. code-block:: python

   from distensor.nn import DistributedModel
   from distensor.optim import DistributedOptimizer
   from distensor.training import Trainer

   # ... model setup ...

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint=allocation.hub_endpoint,
       job_id=allocation.job_id,
       topology=allocation.topology,
       node_endpoints=allocation.worker_endpoints,
   )

   # Run training
   try:
       result = trainer.run(data_loader, epochs=10)
   finally:
       ds.release_allocation(allocation.allocation_id)

Estimate Costs
--------------

Use :func:`distensor.estimate_cost` before allocating:

.. code-block:: python

   import distensor as ds

   ds.init(mode="production")

   config = ds.ParallelConfig(
       data_parallel=4,
       tensor_parallel=2,
       pipeline_parallel=2,
   )

   cost = ds.estimate_cost(
       parallel_config=config,
       estimated_hours=4.0,
   )

   print(f"Total estimated cost: ${cost.total:.2f}")
   print(f"Cost breakdown:")
   print(f"  Compute: ${cost.compute:.2f}")
   print(f"  Network: ${cost.network:.2f}")
   print(f"  Storage: ${cost.storage:.2f}")

Extend Leases
-------------

Use :func:`distensor.extend_allocation` before lease expires:

.. code-block:: python

   import distensor as ds

   # Extend by 30 minutes
   ds.extend_allocation(
       allocation_id=allocation.allocation_id,
       additional_seconds=1800,
   )

Release Workers
---------------

Use :func:`distensor.release_allocation` when done:

.. code-block:: python

   import distensor as ds

   # Release allocation (stops billing)
   ds.release_allocation(allocation.allocation_id)

   # Or use context manager for automatic cleanup
   with ds.allocate(constraints=constraints) as allocation:
       trainer = Trainer(...)
       trainer.run(data_loader, epochs=10)
   # Automatically released on exit

Complete Example
----------------

.. code-block:: python

   import distensor as ds
   import torch

   from distensor.nn import DistributedModel
   from distensor.optim import DistributedOptimizer
   from distensor.training import Trainer

   # Initialize with cloud authentication
   ds.init(mode="production")

   # Define model and parallelism
   model = YourModel()
   config = ds.ParallelConfig(
       data_parallel=2,
       tensor_parallel=2,
       pipeline_parallel=2,
   )

   # Wrap model
   dist_model = DistributedModel(
       model=model,
       parallel_config=config,
       stage_mapping=stage_mapping,
       tensor_parallel_spec=tp_spec,
   )

   dist_optimizer = DistributedOptimizer(
       base_optimizer=torch.optim.AdamW(dist_model.parameters(), lr=1e-4),
       model=dist_model,
   )

   # Allocate and train
   allocation = ds.request_allocation(
       constraints=ds.AllocationConstraints(
           worker_count=config.total_workers,
           min_gpu_memory_gb=24,
       ),
   )

   try:
       trainer = Trainer(
           model=dist_model,
           optimizer=dist_optimizer,
           hub_endpoint=allocation.hub_endpoint,
           job_id=allocation.job_id,
           topology=allocation.topology,
           node_endpoints=allocation.worker_endpoints,
       )

       result = trainer.run(data_loader, epochs=10)
       print(f"Training complete! Loss: {result.final_loss:.4f}")

   finally:
       ds.release_allocation(allocation.allocation_id)

See Also
--------

- :doc:`worker-allocation` - Detailed allocation options
- :doc:`monitoring` - Monitoring runs and workers
- :doc:`/runbooks/training-lifecycle/training-loop` - Training loop integration
- :doc:`/architecture/control-plane/cloud` - Cloud architecture
