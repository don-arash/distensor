Cloud HTTP API
==============

Reference for the disTensor Cloud HTTP API served by ``distensor.cloud.api``.
The API exposes dashboards, SDK integrations, and billing endpoints. It is
deliberately *not* on the training critical path — worker orchestration goes
through the Hub gRPC service (``:50051``), while this HTTP API (``:8000``)
serves reads and write-back metadata on top of the shared Postgres/Redis
stores.

Base URL and Routers
--------------------

The default development base URL is ``http://localhost:8000``. Routers are
mounted under these prefixes (see ``distensor.cloud.api.main.create_app``):

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Prefix
     - Purpose
   * - ``/auth``
     - Account registration, API keys, ``/me`` profile, provider role
   * - ``/auth`` (OAuth)
     - Google OAuth sign-in flow
   * - ``/runs``
     - Training run lifecycle
   * - ``/workers``
     - Provider-scoped worker reads (registration is Hub gRPC only)
   * - ``/allocations``
     - Worker allocations for a run
   * - ``/usage``
     - Usage events and accounting summaries
   * - ``/admin``
     - Admin-only operations
   * - ``/install``
     - Installer script and PEP 503 package index
   * - ``/ws``
     - WebSocket streams

Authentication
--------------

All endpoints except OAuth callbacks, ``/install``, and the root/health
checks require an API key passed via the ``Authorization`` header:

.. code-block:: text

   Authorization: Bearer dt_u_your_api_key_here

Key prefixes encode the owner type: ``dt_u_`` for users (trainers),
``dt_p_`` for providers, ``dt_a_`` for admins.

For local development, seed dev accounts:

.. code-block:: bash

   make sandbox-cloud-up
   make sandbox-cloud-migrate
   make sandbox-cloud-seed      # prints dev user + provider keys

Auth and Account Endpoints
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 10 35 55

   * - Method
     - Path
     - Description
   * - GET
     - ``/auth/me``
     - Return the caller's profile, roles, and scopes
   * - GET
     - ``/auth/api-keys``
     - List API keys owned by the caller (and their linked provider)
   * - POST
     - ``/auth/api-keys``
     - Create a new API key (``owner_type`` is ``user`` or ``provider``)
   * - DELETE
     - ``/auth/api-keys/{key_id}``
     - Revoke an API key
   * - POST
     - ``/auth/register``
     - Register a trainer account. Open in ``dev``; admin-only in
       ``staging``/``prod``
   * - POST
     - ``/auth/providers``
     - Register a provider account (admin-only)
   * - POST
     - ``/auth/add-provider-role``
     - Attach the provider role to the current user

Run Lifecycle Endpoints
-----------------------

Runs are owned by the authenticated user. All endpoints require a user
API key.

.. list-table::
   :header-rows: 1
   :widths: 10 35 55

   * - Method
     - Path
     - Description
   * - POST
     - ``/runs``
     - Create a run (body: ``total_steps``, ``parallel_config``, ``storage``,
       ``metadata``)
   * - GET
     - ``/runs``
     - List runs; filter with ``?status=running`` (repeatable),
       ``limit``, ``offset``
   * - GET
     - ``/runs/{run_id}``
     - Get run details
   * - PATCH
     - ``/runs/{run_id}/progress``
     - Update ``step`` and optional ``checkpoint_uri``
   * - PATCH
     - ``/runs/{run_id}/status``
     - Update ``status`` and optional ``error_message``
   * - POST
     - ``/runs/{run_id}/cancel``
     - Cancel a run
   * - GET
     - ``/runs/{run_id}/metrics``
     - Latest telemetry metrics for a run
   * - GET
     - ``/runs/{run_id}/history``
     - Per-step training history (loss, grad_norm, cumulative flops); supports
       ``from``, ``to`` step bounds and ``max_points`` for server-side downsampling
   * - GET
     - ``/runs/{run_id}/artifacts``
     - Checkpoint and log URIs for the run

Create a run:

.. code-block:: bash

   curl -X POST http://localhost:8000/runs \
     -H "Authorization: Bearer dt_u_..." \
     -H "Content-Type: application/json" \
     -d '{
       "total_steps": 10000,
       "parallel_config": {
         "data_parallel": 2,
         "tensor_parallel": 2,
         "pipeline_parallel": 2
       },
       "metadata": {"project": "llama-7b"}
     }'

The response is a ``RunResponse`` with ``id``, ``status``, ``current_step``,
``progress``, ``parallel_config``, and timestamps.

Allocation Endpoints
--------------------

.. list-table::
   :header-rows: 1
   :widths: 10 40 50

   * - Method
     - Path
     - Description
   * - POST
     - ``/allocations``
     - Request workers for a run
   * - GET
     - ``/allocations/run/{run_id}``
     - List allocations for a run
   * - POST
     - ``/allocations/{allocation_id}/claim?worker_id=...``
     - Worker claims an allocation (internal use)
   * - POST
     - ``/allocations/{allocation_id}/activate``
     - Mark allocation active (internal use)
   * - POST
     - ``/allocations/{allocation_id}/release``
     - Release a single allocation
   * - POST
     - ``/allocations/{allocation_id}/extend?duration_seconds=...``
     - Extend the lease
   * - POST
     - ``/allocations/run/{run_id}/release-all``
     - Release every allocation for a run

Request body for ``POST /allocations``:

.. code-block:: json

   {
     "run_id": "run_abc123",
     "worker_count": 8,
     "compute_backends": ["cuda"],
     "min_gpu_memory_gb": 40.0,
     "regions": ["us-west-2"],
     "min_trust_score": 0.5,
     "lease_duration_seconds": 3600
   }

Each item in the response list contains ``id``, ``run_id``, ``worker_id``,
``node_id``, ``endpoint``, ``p2p_endpoint``, ``status``, ``lease_expires_at``,
``role``, and ``dp_rank``/``tp_rank``/``pp_rank``.

Worker Endpoints (Provider-Scoped)
----------------------------------

Worker *registration* and heartbeats are Hub gRPC only
(``MeshService.RegisterNode``, ``MeshService.HeartbeatNode``). The HTTP
router exposes only reads plus provider-initiated removal.

.. list-table::
   :header-rows: 1
   :widths: 10 35 55

   * - Method
     - Path
     - Description
   * - GET
     - ``/workers``
     - List workers owned by the authenticated provider
   * - GET
     - ``/workers/{node_id}``
     - Worker details (ownership-checked)
   * - GET
     - ``/workers/{node_id}/metrics``
     - Time-series metrics (``?since=<ts>&limit=<n>``, up to 360 points)
   * - GET
     - ``/workers/{node_id}/health``
     - Latest environment health snapshot (ownership-checked)
   * - DELETE
     - ``/workers/{node_id}``
     - Decommission a worker (mark inactive)

Usage and Accounting
--------------------

.. list-table::
   :header-rows: 1
   :widths: 10 35 55

   * - Method
     - Path
     - Description
   * - POST
     - ``/usage/events``
     - Record a usage event (internal, worker-signed)
   * - GET
     - ``/usage/run/{run_id}``
     - Usage summary for a run
   * - GET
     - ``/usage/run/{run_id}/events``
     - Raw events for a run (``?event_types=...&limit=...``)
   * - POST
     - ``/usage/events/{event_id}/acknowledge``
     - Trainer acknowledges a usage event
   * - GET
     - ``/usage/provider``
     - Provider usage summary (``?start=<iso>&end=<iso>``, default last 30
       days). Requires a provider API key.

WebSocket and Install
---------------------

- ``/ws`` exposes real-time channels used by the console.
- ``/install/macos.sh`` serves the rendered bash installer for the node
  app. Python packages (``distensor``, ``distensor-server``,
  ``distensor-tui``) are published directly to PyPI.

Python SDK Context
------------------

The Python SDK (:func:`distensor.request_allocation`,
:func:`distensor.release_allocation`, :func:`distensor.plan_and_allocate`)
talks to the **Hub gRPC** service, not this HTTP API. Use the HTTP API
for dashboard reads, billing, run metadata, and API key management. See
:doc:`worker-allocation` for the Python allocation surface.

See Also
--------

- :doc:`worker-allocation` — Python allocation API
- :doc:`monitoring` — Monitoring runs and workers
- :doc:`/architecture/control-plane/cloud` — Cloud architecture
