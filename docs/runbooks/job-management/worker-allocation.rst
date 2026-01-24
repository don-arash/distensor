Worker Allocation
=================

Request and manage worker leases for training jobs using the Python API.

API Reference
-------------

Key functions and classes used in this guide:

- :func:`distensor.request_allocation` - Request worker allocation
- :func:`distensor.release_allocation` - Release allocated workers
- :func:`distensor.extend_allocation` - Extend allocation lease
- :func:`distensor.analyze_config_feasibility` - Check config feasibility
- :func:`distensor.plan_and_allocate` - Auto-plan and allocate
- :class:`distensor.AllocationConstraints` - Allocation requirements
- :class:`distensor.AllocationResult` - Allocation response
- :class:`distensor.AllocatedWorker` - Worker details
- :class:`distensor.FeasibilityReport` - Feasibility analysis result

Allocation Constraints
----------------------

The :class:`distensor.AllocationConstraints` class defines requirements:

.. code-block:: python

   import distensor as ds

   ds.init(mode="production")

   constraints = ds.AllocationConstraints(
       # Required workers
       worker_count=16,

       # GPU requirements
       min_gpu_memory_gb=40,
       preferred_gpu_types=["H100", "A100"],

       # Cost limits
       max_cost_per_hour=50.0,

       # Geographic constraints
       region="us-west",
       locality="same_region",  # or "same_zone", "any"

       # Lease duration
       lease_duration_seconds=7200,  # 2 hours
   )

   allocation = ds.request_allocation(constraints=constraints)

Constraint Options
^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Parameter
     - Type
     - Description
   * - ``worker_count``
     - int
     - Number of workers to allocate
   * - ``min_gpu_memory_gb``
     - float
     - Minimum GPU memory per worker
   * - ``preferred_gpu_types``
     - list[str]
     - GPU types in preference order (e.g., ["H100", "A100"])
   * - ``max_cost_per_hour``
     - float
     - Maximum hourly cost for entire allocation
   * - ``region``
     - str
     - Geographic region (e.g., "us-west", "eu-central")
   * - ``locality``
     - str
     - Network locality: "same_zone", "same_region", or "any"
   * - ``lease_duration_seconds``
     - int
     - Initial lease duration (default: 3600)

Checking Feasibility
--------------------

Use :func:`distensor.analyze_config_feasibility` before allocating:

.. code-block:: python

   import distensor as ds
   from distensor.hub.planner import ModelSpecs

   ds.init(mode="production")

   config = ds.ParallelConfig(
       data_parallel=4,
       tensor_parallel=2,
       pipeline_parallel=2,
   )

   feasibility = ds.analyze_config_feasibility(
       model_specs=ModelSpecs(
           num_params=70_000_000_000,  # 70B parameters
           hidden_size=8192,
           num_layers=80,
           vocab_size=32000,
       ),
       parallel_config=config,
   )

   if feasibility.is_feasible:
       print("Configuration is feasible!")
       print(f"Memory per worker: {feasibility.memory_per_worker_gb:.1f} GB")
   else:
       print(f"Not feasible: {feasibility.reason}")
       print("Suggested alternatives:")
       for alt in feasibility.alternatives:
           print(f"  - {alt}")

Allocation Response
-------------------

The :class:`distensor.AllocationResult` provides everything needed for training:

.. code-block:: python

   allocation = ds.request_allocation(constraints=constraints)

   # Core identifiers
   print(f"Allocation ID: {allocation.allocation_id}")
   print(f"Job ID: {allocation.job_id}")
   print(f"Hub endpoint: {allocation.hub_endpoint}")

   # Pre-built topology for Trainer
   topology = allocation.topology
   endpoints = allocation.worker_endpoints

   # Individual worker details (AllocatedWorker objects)
   for worker in allocation.workers:
       print(f"\nWorker: {worker.node_id}")
       print(f"  Endpoint: {worker.endpoint}")
       print(f"  P2P Endpoint: {worker.p2p_endpoint}")
       print(f"  GPU: {worker.gpu_type} ({worker.gpu_memory_gb}GB)")
       print(f"  Position: DP={worker.dp_rank}, TP={worker.tp_rank}, PP={worker.pp_rank}")
       print(f"  Lease expires: {worker.lease_expires_at}")

Creating Trainer from Allocation
--------------------------------

Use :class:`distensor.training.Trainer` with the allocation:

.. code-block:: python

   from distensor.training import Trainer

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint=allocation.hub_endpoint,
       job_id=allocation.job_id,
       topology=allocation.topology,
       node_endpoints=allocation.worker_endpoints,
   )

Lease Management
----------------

Extending Leases
^^^^^^^^^^^^^^^^

Use :func:`distensor.extend_allocation` before expiry:

.. code-block:: python

   import distensor as ds

   # Check remaining time
   remaining = allocation.lease_remaining_seconds
   print(f"Lease expires in: {remaining}s")

   # Extend by 30 minutes
   ds.extend_allocation(
       allocation_id=allocation.allocation_id,
       additional_seconds=1800,
   )

   # Or extend to a specific duration
   ds.extend_allocation(
       allocation_id=allocation.allocation_id,
       total_seconds=7200,  # Extend to 2 hours total
   )

Releasing Workers
^^^^^^^^^^^^^^^^^

Use :func:`distensor.release_allocation` when done:

.. code-block:: python

   import distensor as ds

   # Explicit release
   ds.release_allocation(allocation.allocation_id)

Using Context Manager
^^^^^^^^^^^^^^^^^^^^^

For automatic cleanup, use the context manager:

.. code-block:: python

   import distensor as ds
   from distensor.training import Trainer

   ds.init(mode="production")

   constraints = ds.AllocationConstraints(
       worker_count=8,
       min_gpu_memory_gb=40,
   )

   # Allocation is automatically released on exit
   with ds.allocate(constraints=constraints) as allocation:
       trainer = Trainer(
           model=dist_model,
           optimizer=dist_optimizer,
           hub_endpoint=allocation.hub_endpoint,
           job_id=allocation.job_id,
           topology=allocation.topology,
           node_endpoints=allocation.worker_endpoints,
       )
       result = trainer.run(data_loader, epochs=10)

   # Workers released here, even on exception

Querying Allocations
--------------------

List and inspect existing allocations:

.. code-block:: python

   import distensor as ds

   ds.init(mode="production")

   # List active allocations
   allocations = ds.list_allocations(status="active")
   for alloc in allocations:
       print(f"{alloc.allocation_id}: {len(alloc.workers)} workers")

   # Get specific allocation
   allocation = ds.get_allocation(allocation_id="alloc_abc123")

Plan and Allocate
-----------------

Use :func:`distensor.plan_and_allocate` for automatic optimization:

.. code-block:: python

   import distensor as ds
   from distensor.hub.planner import ModelSpecs

   ds.init(mode="production")

   result = ds.plan_and_allocate(
       model_specs=ModelSpecs(
           num_params=7_000_000_000,
           hidden_size=4096,
           num_layers=32,
           vocab_size=32000,
       ),
       budget_per_hour=30.0,
       target_batch_size=256,
   )

   print(f"Recommended config: {result.recommended_config}")
   print(f"Estimated throughput: {result.estimated_tokens_per_second}")

   # Allocation is included
   allocation = result.allocation

See Also
--------

- :doc:`cloud-api` - Run lifecycle management
- :doc:`monitoring` - Monitoring allocations
- :doc:`/runbooks/fault-management/recovery` - Handling worker failures
- :doc:`/architecture/control-plane/cloud` - Cloud architecture
