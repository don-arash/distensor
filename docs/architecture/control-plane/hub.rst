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
     - Query mesh info, check availability, node heartbeat
   * - ``JobService``
     - Submit, cancel, and query jobs
   * - ``TrainingService``
     - Orchestrate training steps (coordinator-driven)
   * - ``CheckpointService``
     - Coordinate distributed checkpoints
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

Assigns nodes to 4D parallelism positions:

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
