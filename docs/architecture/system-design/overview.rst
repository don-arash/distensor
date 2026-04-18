System Overview
===============

disTensor uses a hub-and-spoke architecture for decentralized distributed training
with explicit 4D parallelism control.

High-Level Architecture
-----------------------

.. mermaid::

   flowchart TB
       subgraph UI["UI Layer"]
           AD[Admin Dashboard]
           TD[Trainer Dashboard]
           PA[Provider App]
       end

       subgraph Cloud["HTTP API (FastAPI) - Cloud :8000"]
           API["/auth | /runs | /workers | /allocations<br/>/usage | /admin | /install | /ws"]
       end

       subgraph Hub["gRPC Control Plane - Hub :50051"]
           MS[MeshService]
           JS[JobService]
           TS[TrainingService]
           CS[CheckpointService]
           SS[SyncService]
       end

       subgraph Mesh["Worker Mesh"]
           N0["Node 0<br/>(PP=0)"]
           N1["Node 1<br/>(PP=0)"]
           N2["Node 2<br/>(PP=1)"]
           NN["Node N<br/>(PP=1)"]
       end

       UI --> Cloud
       Cloud --> Hub
       Hub --> Mesh

       style UI fill:#e3f2fd
       style Cloud fill:#fff3e0
       style Hub fill:#e8f5e9
       style Mesh fill:#fce4ec

Core Components
---------------

- **Hub**: Central gRPC control plane (default port ``50051``) for worker
  registration, job lifecycle, and topology assignment. Single source of truth
  for mesh state. Services: ``MeshService``, ``JobService``, ``TrainingService``,
  ``CheckpointService``, ``SyncService``.

- **Cloud**: HTTP API layer (default port ``8000``) for dashboards, SDK,
  allocations, and billing. Reads from Hub-backed Redis/Postgres state and
  never accepts worker registrations.

- **Nodes**: Compute workers that execute forward/backward passes. Register
  with the Hub (compute on ``50052``) and communicate P2P (``50053``) for
  tensor operations.

- **Trainer**: Driver process that coordinates training. Submits jobs,
  receives topology, orchestrates pipeline schedules.

Parallelism Modes
-----------------

disTensor exposes four parallelism dimensions through ``ParallelConfig``
(``data_parallel``, ``tensor_parallel``, ``pipeline_parallel``,
``sequence_parallel``):

- **Data Parallel (DP)**: Replicate model across workers, split data batches.
  Implemented end-to-end by ``DPSyncExecutor`` (ring AllReduce).

- **Tensor Parallel (TP)**: Shard layers across workers within a stage.
  Implemented by ``TPSyncExecutor`` (ring AllReduce, sub-millisecond critical
  path).

- **Pipeline Parallel (PP)**: Split the model into sequential stages.
  Implemented by ``PPTransferExecutor`` and ``PipelineScheduler`` (GPipe,
  1F1B, Interleaved).

- **Sequence Parallel (SP)**: Shard along the sequence dimension.
  **Not yet implemented end-to-end.** The ``sequence_parallel`` field
  exists on ``ParallelConfig`` and the proto for forward-compatibility,
  but ``WorkerTopology`` does not carry ``sp_rank``, ``distensor.sync``
  has no SP collectives, and no kernel partitions activations along the
  sequence dimension. ``ParallelConfig.__post_init__`` rejects
  ``sequence_parallel > 1`` with a ``ConfigurationError``. Use
  ``sequence_parallel=1`` (the default); the invariant
  ``total_workers = dp * tp * pp`` holds.

Data Flow
---------

.. mermaid::

   flowchart LR
       subgraph Workers
           W[Workers]
       end

       subgraph ControlPlane["Control Plane"]
           HUB[Hub gRPC]
           REDIS[Redis<br/>ephemeral]
           PG[Postgres<br/>durable]
       end

       subgraph Clients
           UI[UI/SDK]
           CLOUD[Cloud HTTP API]
       end

       W -->|Register/Heartbeat| HUB
       HUB --> REDIS
       HUB --> PG
       UI --> CLOUD
       CLOUD --> REDIS
       CLOUD --> PG

Separation Principles
---------------------

- Workers **register and heartbeat only** through Hub gRPC services
- Cloud services **never** accept worker registration or heartbeats
- Hub writes authoritative worker state into Redis/Postgres
- Cloud reads that state for dashboards and allocation decisions
- Training can continue if the Cloud API is unavailable; the Hub is critical

See :doc:`/architecture/control-plane/hub` and :doc:`/architecture/control-plane/cloud` for component details.
