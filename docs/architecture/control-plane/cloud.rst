Cloud Architecture
==================

The Cloud control plane provides HTTP APIs, dashboards, and billing on top of
Hub-backed state.

.. seealso::

   Full implementation guide: :doc:`/modules/cloud`

Hub <-> Cloud Separation
------------------------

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
           REDIS["Redis<br/>worker:{id} -> endpoint, status<br/>workers:active -> Set of ids<br/>heartbeat:{id} -> TTL expiry"]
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

Training progress reporting
---------------------------

The trainer process reports per-step progress to the cloud API by PATCHing
the run progress endpoint (listed under the trainer endpoints in
:ref:`cloud-representative-endpoints`) on each ``on_step_end`` callback.
The endpoint advances the run's ``current_step``, appends a
``STEP_COMPLETED`` row to ``ledger_events`` (with ``loss`` and
``grad_norm`` in ``metadata`` and ``flops`` in its own column), and
publishes the same fields on the ``run_events:{run_id}`` Redis channel
that the run detail WebSocket consumes.

This path is driver-mediated: the hub is not involved. See
:doc:`../decisions/0009-trainer-to-cloud-progress-http` for rationale.

Enable the reporter on the trainer side with
:class:`distensor.training.CloudProgressCallback`:

.. code-block:: python

   import os
   import distensor as ds
   from distensor.training import (
       CloudProgressCallback,
       Trainer,
       flops_per_step,
   )

   ds.init(mode="cloud", api_key=os.environ["DISTENSOR_API_KEY"])
   trainer = Trainer(model=model, ...)
   trainer.register_callback(
       CloudProgressCallback(
           run_id=run.id,
           flops_per_step=flops_per_step(model, batch_size=BATCH),
       )
   )

Separation Benefits
-------------------

- **Failure isolation**: HTTP API down -> training continues
- **Independent scaling**: Different traffic patterns
- **Clean auth models**: Worker credentials vs user API keys
- **Performance**: Heartbeats hit Redis only (no database writes)

Services
--------

The ``distensor.cloud.services`` package contains the business-logic layer
consumed by the FastAPI routers:

- **AuthService** (``auth.py``): API key issuance and validation (``dt_u_``,
  ``dt_p_``, and legacy ``dst_*`` formats), role scoping.
- **OAuthService** (``oauth.py``): Google OAuth sign-in flow and account linking.
- **OnboardingService** (``onboarding.py``): First-run onboarding for trainers
  and providers.
- **RunService** (``run.py``): Run lifecycle (create, progress, cancel, query).
- **AllocationService** (``allocation.py``): Matchmaking, lease acquisition and
  renewal. Allocation requests with ``worker_count > 1`` must carry
  explicit ``data_parallel`` / ``tensor_parallel`` / ``pipeline_parallel``
  degrees whose product equals ``worker_count``; the service validates
  that and raises ``InvalidTopologyError`` otherwise. Rank assignment
  delegates to ``distensor.core.topology.decompose_rank`` — the same
  helper used by the hub and the worker-side ``WorkerTopology`` — so
  no silent divergence can re-emerge between the three callers (see
  :doc:`../decisions/0007-unified-rank-assignment`). Candidate workers
  are sorted deterministically by ``(region, gpu_type, node_id)``
  before decomposition, so re-allocating the same pool yields the
  same rank-for-worker mapping across hub restarts.
- **WorkerRegistryService** (``worker_registry.py``): Read-only views over the
  Hub-written worker state in Redis + Postgres.
- **AccountingService** (``accounting.py``): Usage tracking and the billing
  ledger.
- **TelemetryService** (``telemetry.py``): Metrics and log ingestion from
  workers.

API Routers
-----------

Routers are mounted by ``distensor.cloud.api.main.create_app`` and live in
``distensor/cloud/api/routers/``:

- ``auth`` (``/auth``) - API key management, login, whoami.
- ``oauth`` (``/auth``) - Google OAuth callback and session exchange.
- ``runs`` (``/runs``) - Trainer-facing run CRUD and progress updates.
- ``workers`` (``/workers``) - Provider-facing read-only worker views.
- ``allocations`` (``/allocations``) - Lease creation, renewal, release.
- ``usage`` (``/usage``) - Usage reports, invoices, credit balance.
- ``admin`` (``/admin``) - Operator endpoints (providers, revocation, audit).
- ``install`` (``/install``) - Rendered installer script and PEP 503 package
  index for the provider node app.
- WebSocket router (``/ws``) - Live updates for dashboards.

.. _cloud-representative-endpoints:

Representative endpoints
^^^^^^^^^^^^^^^^^^^^^^^^

Trainer:

- ``POST /runs`` - create a run
- ``GET /runs`` - list runs
- ``GET /runs/{id}`` - run details
- ``PATCH /runs/{id}/progress`` - update progress
- ``GET /runs/{id}/history`` - per-step training history (loss, grad_norm, cumulative flops)
- ``POST /runs/{id}/cancel`` - cancel run

Provider (read-only):

- ``GET /workers`` - list workers for provider
- ``GET /workers/{id}`` - worker details

.. note::

   Worker registration and heartbeats go through Hub gRPC, not Cloud HTTP.
   The ``workers`` router only serves views built from Hub-written state.

Admin:

- ``GET /admin/providers`` - list providers
- ``POST /admin/workers/{id}/revoke`` - revoke worker
- ``GET /admin/runs/{id}/audit`` - export audit trail

Install:

- ``GET /install/macos.sh`` - rendered installer for the provider node app
- ``GET /install/hub-ca.pem`` - hub TLS CA (when bundled)

Python packages (``distensor``, ``distensor-server``, ``distensor-tui``)
are published directly to PyPI.

API Reference
-------------

.. automodule:: distensor.cloud
   :members:
   :noindex:

.. automodule:: distensor.cloud.config
   :members:

.. automodule:: distensor.cloud.services
   :members:
