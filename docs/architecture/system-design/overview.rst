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
       
       subgraph Cloud["HTTP API (FastAPI) - Cloud"]
           API["/runs | /workers | /allocations | /usage"]
       end
       
       subgraph Hub["gRPC Control Plane - Hub"]
           MS[MeshService]
           JS[JobService]
           TS[TrainingService]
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

- **Hub**: Central gRPC control plane for worker registration, job lifecycle,
  and topology assignment. Single source of truth for mesh state.

- **Cloud**: HTTP API layer for dashboards, SDK, allocations, and billing.
  Reads from Hub state, never accepts worker registrations.

- **Nodes**: Compute workers that execute forward/backward passes. Register
  with the Hub and communicate P2P for tensor operations.

- **Trainer**: Driver process that coordinates training. Submits jobs,
  receives topology, orchestrates pipeline schedules.

Parallelism Modes
-----------------

disTensor supports 4D parallelism:

- **Data Parallel (DP)**: Replicate model across workers, split data batches
- **Tensor Parallel (TP)**: Shard layers across workers within a stage
- **Pipeline Parallel (PP)**: Split model into sequential stages
- **Context Parallel (CP)**: Split sequence dimension (coming soon)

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

See :doc:`hub` and :doc:`cloud` for component details.
