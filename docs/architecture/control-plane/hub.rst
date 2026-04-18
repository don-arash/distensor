Hub Architecture
================

The Hub is the central gRPC control plane for distributed training in disTensor.

.. seealso::

   Full implementation guide: :doc:`/modules/hub`

Design Philosophy
-----------------

The Hub is designed as a **lightweight, centralized control plane**:

- **Centralized Orchestration**: Single source of truth for mesh state
- **Pluggable Storage**: In-memory (dev) or Redis + Postgres (production)
- **gRPC Communication**: Reliable, typed communication with workers
- **Service-Oriented**: Distinct services backed by isolated registries

Responsibilities
----------------

- **Node Management**: Track connected nodes, health, and capabilities
- **Job Management**: Handle job submission, status, and lifecycle
- **Topology Assignment**: Assign nodes to 4D parallelism positions
- **Node Communication**: Maintain gRPC connections to workers

gRPC Services
-------------

.. list-table::
   :header-rows: 1

   * - Service
     - Description
   * - ``MeshService``
     - Query mesh info, check availability, node heartbeat, allocation
       requests + releases. Owns a ``MeshLeaseStore`` (Redis-backed
       when a ``RedisClient`` is present, in-memory otherwise) that
       tracks active allocation leases; a background reaper sweeps
       past-due leases and returns orphaned ``"busy"`` workers to the
       idle pool.
   * - ``JobService``
     - Submit, cancel, and query jobs
   * - ``TrainingService``
     - ``GetDiagnostics`` (parallel fan-out to every assigned worker,
       reads real ``ComputeBackend.memory_stats()`` and aggregates;
       see :doc:`../../runbooks/advanced/gradient-correctness`) and
       ``StreamMetrics``. ``ForwardBackward`` and ``OptimizerStep``
       are proto-level surface only and raise
       ``NotImplementedError`` on the hub side — real
       forward/backward/step runs on workers via
       ``PipelineScheduler`` under ``Trainer.train_step()``.
   * - ``CheckpointService``
     - Proto surface only; all four RPCs raise
       ``NotImplementedError``. Real distributed checkpointing goes
       through ``DistributedCheckpointer.save_distributed()`` on the
       trainer side, which coordinates per-worker
       ``ComputeService.SaveCheckpointShard`` calls.
   * - ``SyncService``
     - Distribute topology and synchronize global events

Registries
----------

NodeRegistry
^^^^^^^^^^^^

Tracks compute nodes in the mesh:

.. code-block:: python

   from distensor.hub import Hub, HubConfig, NodeInfo

   hub = Hub(HubConfig(port=50051))
   hub.register_node(NodeInfo(
       node_id="worker-1",
       endpoint="192.168.1.10:50060",
       gpu_type="A100",
       gpu_memory_gb=80.0,
   ))

JobRegistry
^^^^^^^^^^^

Manages training job lifecycle:

.. code-block:: python

   job_id = hub.job_registry.create(
       user_id="user123",
       total_steps=10000,
       parallel_config={
           "data_parallel": 2,
           "tensor_parallel": 1,
           "pipeline_parallel": 2,
       },
   )

TopologyRegistry
^^^^^^^^^^^^^^^^

Assigns nodes to 4D parallelism positions. The decomposition formula
is the canonical row-major mapping defined in
:doc:`../decisions/0007-unified-rank-assignment` and implemented in
``distensor.core.topology.decompose_rank``; ``TopologyRegistry.assign``,
``WorkerTopology.from_worker_ids``, and
``AllocationService.request_allocation`` all delegate to the same
helper so cloud, hub, and worker paths cannot disagree on which
worker holds which ``(dp_rank, pp_rank, tp_rank)``. SP (``sp_degree``)
is accepted in the signature for forward-compatibility but
``ParallelConfig`` rejects ``sequence_parallel > 1`` until SP is
wired end-to-end.

.. code-block:: python

   assignment = hub.topology_registry.assign(
       job_id="job-123",
       node_ids=["n1", "n2", "n3", "n4"],
       dp_degree=2,
       tp_degree=1,
       pp_degree=2,
   )

Storage Modes
-------------

.. list-table::
   :header-rows: 1

   * - Mode
     - When
     - Use Case
   * - In-Memory
     - ``database_url=None``
     - Development, testing
   * - Hybrid
     - Both URLs set
     - Production (millions of workers)

Production deployment:

.. code-block:: bash

   export DATABASE_URL=postgresql://user:pass@localhost:5432/distensor
   export REDIS_URL=redis://localhost:6379/0
   python -m distensor.hub --port 50051

API Reference
-------------

.. automodule:: distensor.hub
   :members:
   :noindex:

.. automodule:: distensor.hub.config
   :members:

.. automodule:: distensor.hub.server
   :members:
