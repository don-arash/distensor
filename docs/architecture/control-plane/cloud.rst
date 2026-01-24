Cloud Architecture
==================

The Cloud control plane provides HTTP APIs, dashboards, and billing on top of
Hub-backed state.

.. seealso::

   Full implementation guide: :doc:`/modules/cloud`

Hub ↔ Cloud Separation
----------------------

.. list-table::
   :header-rows: 1

   * - Component
     - Protocol
     - Role
     - Critical Path?
   * - **Hub**
     - gRPC :50051
     - Worker orchestration, version validation, training control
     - Yes
   * - **Cloud**
     - HTTP :8000
     - Dashboards, SDK, allocations, billing
     - No

**Key principle**: The Hub is the **single source of truth** for worker state.

Data Flow
---------

.. mermaid::

   flowchart TB
       subgraph Workers
           W[Workers]
       end
       
       subgraph Hub["Hub (gRPC :50051)"]
           REG["RegisterNode<br/>(version validation)"]
           HB["HeartbeatNode<br/>(HOT PATH)"]
       end
       
       subgraph Storage
           REDIS["REDIS<br/>worker:{id} → endpoint, status<br/>workers:active → Set of ids<br/>heartbeat:{id} → TTL expiry"]
           PG[Postgres<br/>Worker row]
       end
       
       subgraph Clients
           UI[UI/SDK]
           CLOUD["Cloud API<br/>(HTTP :8000)"]
       end
       
       W --> REG
       W --> HB
       REG --> REDIS
       REG --> PG
       HB --> REDIS
       UI --> CLOUD
       CLOUD -->|read| REDIS
       CLOUD -->|read| PG
       
       style Hub fill:#e8f5e9
       style Storage fill:#fff3e0
       style Clients fill:#e3f2fd

Separation Benefits
-------------------

- **Failure isolation**: HTTP API down → training continues
- **Independent scaling**: Different traffic patterns
- **Clean auth models**: Worker credentials vs user API keys
- **Performance**: Heartbeats hit Redis only (no database writes)

Services
--------

- **AuthService**: API key management and validation
- **RunService**: Run lifecycle (create, progress, cancel)
- **AllocationService**: Matchmaking and lease management
- **AccountingService**: Usage tracking and billing ledger
- **TelemetryService**: Metrics and logs ingestion

API Endpoints
-------------

Trainer Endpoints
^^^^^^^^^^^^^^^^^

- ``POST /runs`` - Create a run
- ``GET /runs`` - List runs
- ``GET /runs/{id}`` - Run details
- ``PATCH /runs/{id}/progress`` - Update progress
- ``POST /runs/{id}/cancel`` - Cancel run

Provider Endpoints (Read-Only)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- ``GET /workers`` - List workers for provider
- ``GET /workers/{id}`` - Worker details

.. note::

   Worker registration and heartbeats go through Hub gRPC, not Cloud HTTP.

Admin Endpoints
^^^^^^^^^^^^^^^

- ``GET /admin/providers`` - List providers
- ``POST /admin/workers/{id}/revoke`` - Revoke worker
- ``GET /admin/runs/{id}/audit`` - Export audit trail

API Reference
-------------

.. automodule:: distensor.cloud
   :members:
   :noindex:

.. automodule:: distensor.cloud.config
   :members:

.. automodule:: distensor.cloud.services
   :members:
