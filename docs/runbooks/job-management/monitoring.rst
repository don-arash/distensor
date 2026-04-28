Monitoring Runs
===============

Track training progress, worker health, and mesh usage using the real
disTensor Python API and the Cloud HTTP API.

API Reference
-------------

- :func:`distensor.init` — initialize a session
- :func:`distensor.query_mesh` — mesh status snapshot
- :func:`distensor.request_allocation` / :func:`distensor.release_allocation`
- :class:`distensor.TrainingAllocation` (``run_id``, ``workers``,
  ``parallel_config``, ``memory_per_rank_gb``, ``batch_recommendation``)
- :class:`distensor.training.Trainer`
- :class:`distensor.training.StepResult`
- :class:`distensor.training.LoggingCallback`
- :class:`distensor.MeshInfo`
- :func:`distensor.profiling.profile_training`

Training Progress via Callbacks
-------------------------------

The built-in :class:`distensor.training.LoggingCallback` emits step and
epoch summaries through Python logging. It is the supported zero-config
way to track training progress:

.. code-block:: python

   import distensor as ds
   from distensor.training import LoggingCallback, Trainer

   ds.init(mode="cloud")

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint=hub_endpoint,
       job_id=allocation.run_id,
       callbacks=[LoggingCallback(log_every_n_steps=10)],
   )
   trainer.run(loader, epochs=5)

For TensorBoard / Weights & Biases / custom metric sinks there is no
built-in callback — write a short
:class:`distensor.training.TrainingCallback` subclass. See
:doc:`/runbooks/advanced/custom-callbacks` for a ready-to-use W&B
template and the general hook surface.

Per-Step Monitoring via Callback
--------------------------------

For per-step metrics, attach :class:`distensor.training.LoggingCallback`
(or a custom :class:`distensor.training.TrainingCallback`) to
``trainer.run()``. Each callback receives a
:class:`distensor.training.StepResult` from ``on_step_end``:

.. code-block:: python

   from distensor.training import LoggingCallback, Trainer, TrainingCallback


   class StepMetrics(TrainingCallback):
       def on_step_end(self, trainer, state, result) -> None:
           print(
               f"step={result.step} loss={result.loss:.4f} "
               f"grad_norm={result.grad_norm:.4f} "
               f"fwd={result.forward_ms:.1f}ms bwd={result.backward_ms:.1f}ms "
               f"sync={result.sync_ms:.1f}ms step={result.step_ms:.1f}ms"
           )


   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
       callbacks=[LoggingCallback(log_every_n_steps=10), StepMetrics()],
   )
   trainer.run(loader, epochs=5)

StepResult Fields
^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Attribute
     - Description
   * - ``loss``
     - Aggregated loss value
   * - ``grad_norm``
     - Gradient norm (before clipping)
   * - ``forward_ms``
     - Forward pass time (ms)
   * - ``backward_ms``
     - Backward pass time (ms)
   * - ``sync_ms``
     - Gradient sync time (ms)
   * - ``step_ms``
     - Optimizer step time (ms)
   * - ``step``
     - Global step number
   * - ``micro_batch_losses``
     - Per micro-batch losses
   * - ``used_workers``
     - Worker IDs that participated

Use ``result.is_valid()`` to guard against NaN/Inf before continuing.

Mesh Snapshot
-------------

:func:`distensor.query_mesh` returns a :class:`distensor.MeshInfo`
summarizing the visible workers. Fields: ``total_workers``,
``available_workers``, ``gpu_breakdown``, ``region_breakdown``,
``availability_windows``, ``queried_at``.

.. code-block:: python

   import distensor as ds

   ds.init(mode="cloud")
   mesh = ds.query_mesh()

   print(f"workers: {mesh.available_workers}/{mesh.total_workers}")
   for gpu_type, count in mesh.gpu_breakdown.items():
       print(f"  {gpu_type}: {count}")
   for region, count in mesh.region_breakdown.items():
       print(f"  {region}: {count}")

Allocation Inspection
---------------------

:class:`distensor.TrainingAllocation` exposes only these attributes:
``run_id``, ``workers`` (list of :class:`distensor.AllocatedWorker`),
``parallel_config``, ``batch_recommendation``, ``memory_per_rank_gb``,
and ``worker_endpoints()``. There is no ``status``,
``cost_accrued``, ``lease_remaining_seconds``, or similar field on the
client object — query the Cloud HTTP API for those.

.. code-block:: python

   for w in allocation.workers:
       print(
           f"{w.node_id} @ {w.endpoint} "
           f"dp={w.dp_rank} tp={w.tp_rank} pp={w.pp_rank} "
           f"gpu={w.gpu_type} ({w.gpu_memory_gb:.0f}GB) "
           f"lease_expires={w.lease_expires_at:.0f}"
       )

Cloud HTTP API
--------------

The Cloud API (``:8000`` in dev, authenticated via API key) exposes the
dashboards and telemetry used by the console. All paths below are
relative to the API prefix noted in parentheses.

Runs (``/runs``)
^^^^^^^^^^^^^^^^

- ``POST /runs`` — create a run record
- ``GET /runs`` — list runs for the caller
- ``GET /runs/{run_id}`` — fetch a single run
- ``PATCH /runs/{run_id}/progress`` — update progress
- ``PATCH /runs/{run_id}/status`` — update status
- ``POST /runs/{run_id}/cancel`` — cancel a run
- ``GET /runs/{run_id}/metrics`` — fetch run metrics
- ``GET /runs/{run_id}/artifacts`` — list checkpoint/artifact handles

Allocations (``/allocations``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- ``POST /allocations`` — request allocations (mirrors
  :func:`distensor.request_allocation`)
- ``GET /allocations/run/{run_id}`` — list allocations for a run
- ``POST /allocations/{allocation_id}/claim`` / ``/activate`` /
  ``/release`` — state transitions
- ``POST /allocations/{allocation_id}/extend`` — extend a lease
- ``POST /allocations/run/{run_id}/release-all`` — release every
  allocation attached to a run

Workers (``/workers``, Provider scope)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- ``GET /workers`` — list registered workers
- ``GET /workers/{node_id}`` — worker detail
- ``GET /workers/{node_id}/metrics`` — live heartbeat / telemetry
- ``GET /workers/{node_id}/health`` — latest environment health snapshot
- ``DELETE /workers/{node_id}`` — deregister

Usage / Billing (``/usage``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- ``POST /usage/events`` — record a usage event
- ``GET /usage/run/{run_id}`` — trainer usage summary for a run
- ``GET /usage/run/{run_id}/events`` — paginated usage event stream
- ``GET /usage/provider`` — provider earnings summary
- ``POST /usage/events/{event_id}/acknowledge`` — ack an event

Example using the API client or plain HTTP:

.. code-block:: python

   import os, httpx

   api_key = os.environ["DISTENSOR_API_KEY"]
   base = os.environ.get("DISTENSOR_CLOUD_URL", "https://api.distensor.dev")
   headers = {"Authorization": f"Bearer {api_key}"}

   with httpx.Client(base_url=base, headers=headers, timeout=10.0) as http:
       run = http.get(f"/runs/{run_id}").json()
       metrics = http.get(f"/runs/{run_id}/metrics").json()
       allocs = http.get(f"/allocations/run/{run_id}").json()

Prometheus Metrics
------------------

The Cloud API exposes a standard ``/metrics`` endpoint (see
``distensor.cloud.observability.metrics``). Notable series:

HTTP and gRPC traffic:

- ``distensor_http_requests_total`` (counter)
- ``distensor_http_request_duration_seconds`` (histogram)
- ``distensor_grpc_requests_total`` (counter)
- ``distensor_grpc_request_duration_seconds`` (histogram)

Allocations:

- ``distensor_allocations_requested`` (counter)
- ``distensor_allocations_active`` (gauge)
- ``distensor_allocation_duration_seconds`` (histogram)

Workers:

- ``distensor_workers_total`` (gauge)
- ``distensor_workers_available`` (gauge)
- ``distensor_worker_heartbeat_failures`` (counter)
- ``distensor_workers_pruned`` (counter)

Runs:

- ``distensor_runs_total`` (counter)
- ``distensor_runs_active`` (gauge)
- ``distensor_run_duration_seconds`` (histogram)

Auth and billing:

- ``distensor_auth_attempts`` (counter)
- ``distensor_api_keys_active`` (gauge)
- ``distensor_ledger_events`` (counter)

Confirm the exact exposed names and labels with ``curl
http://<cloud-api>/metrics | grep distensor_`` against your deployment —
the Prometheus client uses the metric name as defined in
``metrics.py``.

Profiling
---------

For deeper performance analysis use
:func:`distensor.profiling.profile_training` and its
:class:`distensor.ProfileResult`. See
:doc:`/runbooks/advanced/profiling` for the complete API and field list.

See Also
--------

- :doc:`cloud-api` — Cloud API reference
- :doc:`worker-allocation` — Allocation lifecycle
- :doc:`/runbooks/advanced/profiling` — Performance profiling
- :doc:`/runbooks/advanced/custom-callbacks` — Custom metric sinks
- :doc:`/runbooks/fault-management/troubleshooting` — Troubleshooting
