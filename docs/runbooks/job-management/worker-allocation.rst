Worker Allocation
=================

Request and release worker leases for training runs using the Python SDK.
These calls go to the Hub via gRPC (``MeshService.RequestAllocation`` and
``MeshService.ReleaseAllocation``).

API Reference
-------------

- :func:`distensor.request_allocation` — Request workers for a run
- :func:`distensor.release_allocation` — Release workers
- :func:`distensor.plan_and_allocate` — Plan parallelism and allocate in one call
- :func:`distensor.plan_parallelism` — Derive parallelism from mesh and model
- :func:`distensor.analyze_config_feasibility` — Offline feasibility check
- :func:`distensor.query_mesh` — Inspect mesh state
- :func:`distensor.check_availability` — Real-time availability for a config
- :class:`distensor.AllocationConstraints` — Allocation request inputs
- :class:`distensor.AllocationResult` — Allocation response
- :class:`distensor.AllocatedWorker` — Per-worker details
- :class:`distensor.TrainingAllocation` — Combined planner + allocation result
- :class:`distensor.ModelSpecs` — Model spec for the planner

Initialize a Session
--------------------

.. code-block:: python

   import distensor as ds

   ds.init(mode="cloud")          # uses DISTENSOR_API_KEY or ~/.distensor/credentials
   # or
   ds.init(mode="sandbox")        # local sandbox hub

Allocation Constraints
----------------------

:class:`distensor.AllocationConstraints` expresses Hub-side matching
constraints. All fields are optional except ``worker_count``:

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Field
     - Type
     - Description
   * - ``worker_count``
     - ``int``
     - Number of workers to allocate (default 1)
   * - ``compute_backends``
     - ``list[str] | None``
     - Acceptable backends (e.g. ``["cuda", "mps"]``)
   * - ``regions``
     - ``list[str] | None``
     - Acceptable regions (e.g. ``["us-west-2"]``)
   * - ``min_gpu_memory_gb``
     - ``float | None``
     - Minimum GPU memory per worker
   * - ``min_trust_score``
     - ``float``
     - Minimum provider trust score (default 0.5)
   * - ``lease_duration_seconds``
     - ``int``
     - Initial lease TTL (default 3600)
   * - ``tp_degree``
     - ``int``
     - Tensor parallel degree hint for rank assignment (default 1)
   * - ``pp_degree``
     - ``int``
     - Pipeline parallel degree hint for rank assignment (default 1)

Request an Allocation
---------------------

Pass a ``run_id`` identifying the run and the constraints:

.. code-block:: python

   import distensor as ds

   ds.init(mode="cloud")

   config = ds.ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)
   constraints = ds.AllocationConstraints(
       worker_count=config.total_workers,
       compute_backends=["cuda"],
       min_gpu_memory_gb=40.0,
       tp_degree=config.tensor_parallel,
       pp_degree=config.pipeline_parallel,
       lease_duration_seconds=3600,
   )

   result = ds.request_allocation(run_id="run_abc123", constraints=constraints)

   if not result.success:
       raise RuntimeError(f"Allocation failed: {result.error}")

   print(f"Allocated {result.allocated_count}/{result.requested_count} workers")
   for w in result.workers:
       print(f"  {w.node_id} @ {w.endpoint}  "
             f"(DP={w.dp_rank}, TP={w.tp_rank}, PP={w.pp_rank})")

The returned :class:`distensor.AllocationResult` exposes:

- ``success`` (``bool``)
- ``run_id`` (``str``)
- ``workers`` (``list[AllocatedWorker]``)
- ``requested_count``, ``allocated_count`` (``int``)
- ``error`` (``str | None``)

Each :class:`distensor.AllocatedWorker` carries ``allocation_id``,
``node_id``, ``endpoint``, ``p2p_endpoint``, ``public_endpoint``,
``gpu_type``, ``gpu_memory_gb``, ``compute_backend``, ``region``,
``dp_rank``, ``tp_rank``, ``pp_rank``, and ``lease_expires_at``
(Unix timestamp, float).

Release Workers
---------------

Release all allocations for a run, or a specific subset:

.. code-block:: python

   # Release every allocation for the run
   ds.release_allocation(run_id="run_abc123")

   # Or release specific allocations
   ds.release_allocation(
       run_id="run_abc123",
       allocation_ids=[w.allocation_id for w in result.workers[:2]],
   )

Always release in a ``finally`` block to avoid paying for idle leases:

.. code-block:: python

   result = ds.request_allocation(run_id="run_abc123", constraints=constraints)
   try:
       # ... training ...
       pass
   finally:
       ds.release_allocation("run_abc123")

Lease extension is available on the HTTP API
(``POST /allocations/{allocation_id}/extend?duration_seconds=...``); there
is no Python SDK wrapper. See :doc:`cloud-api`.

Plan and Allocate
-----------------

:func:`distensor.plan_and_allocate` derives the parallelism config from a
:class:`distensor.ModelSpecs`, then requests matching workers in a single
call:

.. code-block:: python

   import distensor as ds

   ds.init(mode="cloud")

   model_specs = ds.ModelSpecs(
       num_params=7_000_000_000,
       dtype="bf16",
       optimizer_strategy="zero3",
       hidden_size=4096,
       num_layers=32,
   )

   alloc = ds.plan_and_allocate(
       run_id="run_abc123",
       model_specs=model_specs,
       target_global_batch=128,
       compute_backends=["cuda"],
       memory_headroom=1.2,
       lease_duration_seconds=3600,
   )

   print(f"Derived: DP={alloc.parallel_config.data_parallel} "
         f"TP={alloc.parallel_config.tensor_parallel} "
         f"PP={alloc.parallel_config.pipeline_parallel}")
   print(f"Workers: {len(alloc.workers)}")
   print(f"Micro-batch: {alloc.batch_recommendation.micro_batch_size}")
   print(f"Memory per rank: {alloc.memory_per_rank_gb:.1f} GB")
   print(f"Worker endpoints (rank order): {alloc.worker_endpoints()}")

:class:`distensor.TrainingAllocation` properties:

- ``parallel_config`` — derived :class:`distensor.ParallelConfig`
- ``workers`` — list of :class:`distensor.AllocatedWorker`
- ``batch_recommendation`` — :class:`distensor.BatchRecommendation`
- ``memory_per_rank_gb`` — ``float``
- ``worker_endpoints()`` — endpoints sorted by ``(dp_rank, pp_rank, tp_rank)``

Accepted kwargs: ``target_global_batch``, ``compute_backends``, ``regions``,
``min_tp_degree``, ``min_pp_degree``, ``max_tp_degree``, ``max_pp_degree``,
``memory_headroom``, ``lease_duration_seconds``. There are no budget or
target-batch-size shortcuts beyond these.

Inspecting the Mesh
-------------------

Use :func:`distensor.query_mesh` to see what's available before committing:

.. code-block:: python

   mesh = ds.query_mesh()
   print(f"Total workers: {mesh.total_workers}")
   print(f"Available: {mesh.available_workers}")
   print(f"GPU breakdown: {mesh.gpu_breakdown}")      # {"H100": 16, "A100": 32, ...}
   print(f"Region breakdown: {mesh.region_breakdown}")

:func:`distensor.check_availability` validates a specific config against
current mesh state (no caching):

.. code-block:: python

   avail = ds.check_availability(config)
   if not avail.feasible:
       print(f"Workers required: {avail.workers_required}, "
             f"available: {avail.workers_available}")
       for issue in avail.issues:
           print(f"  - {issue}")

Offline Feasibility
-------------------

:func:`distensor.analyze_config_feasibility` runs a static memory/feasibility
check from a model profile (no mesh query):

.. code-block:: python

   profile = ds.profile_model(model)
   report = ds.analyze_config_feasibility(
       model_profile=profile,
       parallel_config=config,
       available_gpu_memory_gb=80.0,
   )

   print(f"Feasible: {report.feasible}")
   print(f"Memory fits: {report.memory_fits}")
   print(f"Memory per stage (GB): {report.estimated_memory_per_stage}")
   for issue in report.issues:
       print(f"  issue: {issue}")

Creating a Trainer
------------------

Pass the allocation's workers and endpoints into the trainer setup. Field
names match the :class:`distensor.AllocatedWorker` dataclass — consult the
Trainer API for the exact constructor signature.

See Also
--------

- :doc:`cloud-api` — HTTP Cloud API (lease extension, run metadata)
- :doc:`monitoring` — Monitoring runs and workers
- :doc:`/runbooks/advanced/pick-your-parallelism` — choosing DP/TP/PP
  before requesting an allocation
- :doc:`/runbooks/fault-management/recovery` — Handling worker failures
- :doc:`/architecture/control-plane/cloud` — Cloud architecture
