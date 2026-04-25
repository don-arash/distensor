Cost and Billing
================

This page documents what a trainer sees on their bill for a completed
or in-progress run, where the numbers come from in code, and how to
fetch them.

Audience: a trainer reading a run's usage and reconciling a charge.

Reading a run's usage summary
-----------------------------

The cloud API exposes a per-run rollup at ``GET /usage/run/{run_id}``.
The handler is :func:`distensor.cloud.api.routers.usage.get_run_usage`
and the response model is
:class:`distensor.cloud.api.schemas.UsageSummaryResponse`.

The endpoint requires a user-scoped API key (``dt_u_...``) and verifies
that the caller owns the run; a foreign run yields ``404``.

Request::

    curl -fsS \
      -H "Authorization: Bearer dt_u_..." \
      https://<api-host>/usage/run/run_abc123

Response shape (``UsageSummaryResponse``):

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Field
     - Meaning
   * - ``run_id``
     - The run UUID, echoed back.
   * - ``total_duration_seconds``
     - Sum of ``LedgerEvent.duration_seconds`` for every event recorded
       against the run. With per-step events this approximates wall
       time spent on worker compute.
   * - ``total_steps``
     - Sum of ``steps_completed`` reported across events.
   * - ``total_bytes_transferred``
     - Sum of ``bytes_transferred`` across events (gradient and
       parameter sync traffic combined; this is informational, not a
       billed line item today).
   * - ``worker_count``
     - Distinct ``worker_id`` values that emitted events for this run.
   * - ``event_count``
     - Total number of ledger events recorded for the run.
   * - ``total_flops``
     - Sum of ``LedgerEvent.flops`` across events; ``0`` for events
       that did not report FLOPs.

These fields are computed by
:meth:`distensor.cloud.services.accounting.AccountingService.get_usage_summary`,
which is a single SQL aggregation over ``LedgerEvent`` rows scoped by
``run_id``.

If no events have been recorded yet, the endpoint returns a fully zeroed
response (the fields are present but zero) rather than a ``404``.

Per-event detail
----------------

For event-level inspection (timing of individual ``USAGE_START``,
``USAGE_HEARTBEAT``, ``USAGE_END`` markers, and trainer
acknowledgement state)::

    curl -fsS \
      -H "Authorization: Bearer dt_u_..." \
      "https://<api-host>/usage/run/run_abc123/events?limit=200"

Returns ``{"run_id", "events": [...], "total"}`` where each event
includes ``id``, ``event_type`` (``USAGE_START`` / ``USAGE_HEARTBEAT``
/ ``USAGE_END`` / etc., from
:class:`distensor.cloud.db.models.LedgerEventType`), ``timestamp``,
``duration_seconds``, ``steps_completed``, ``bytes_transferred``, and
``trainer_acknowledged``.

Optional filters: ``event_types=USAGE_HEARTBEAT,USAGE_END`` (CSV) and
``limit`` (1–1000, default 100).

How worker hours are billed
---------------------------

The accounting service records a ``LedgerEvent`` row each time a worker
reports progress. The per-event ``duration_seconds`` field is set by
the worker at emit time and accumulated by ``get_usage_summary``. There
is no separate "wall clock × allocated worker count" meter; billable
duration is the sum of what workers actually reported.

.. note::

   verify with project owner: the conversion from
   ``total_duration_seconds`` (and/or ``total_flops``) to a charged
   amount is policy-level and not in the codebase today. The metering
   side (event collection + summary aggregation) is implemented; the
   pricing rate and invoice generation are pending.

Budget caps
-----------

There is **no** budget-cap field on the run create / update API
surface today. A trainer cannot today set "stop the run after $N" or
"stop after T worker-hours" through the cloud API; cancellation is
manual via ``POST /runs/{run_id}/cancel``.

Roadmap: an explicit ``budget_seconds`` (or ``budget_flops``) field on
the run, enforced by the allocator at extension time, is tracked in
the umbrella billing work — verify with project owner before
documenting an implementation date. Until then, monitor usage with the
recipe below and cancel when it crosses your threshold.

Worked example: post-run report
-------------------------------

Pull the summary, derive worker-hours and TFLOPs, and surface the ten
most recent events::

    RUN=run_abc123

    curl -fsS \
      -H "Authorization: Bearer dt_u_..." \
      https://<api-host>/usage/run/$RUN \
      | jq '{
          run_id,
          worker_hours: (.total_duration_seconds / 3600),
          tflops: (.total_flops / 1e12),
          worker_count,
          steps: .total_steps
        }'

    curl -fsS \
      -H "Authorization: Bearer dt_u_..." \
      "https://<api-host>/usage/run/$RUN/events?limit=10" \
      | jq '.events[] | {timestamp, event_type, duration_seconds, steps_completed}'

Sum line items (e.g. duration grouped by event type)::

    curl -fsS \
      -H "Authorization: Bearer dt_u_..." \
      "https://<api-host>/usage/run/$RUN/events?limit=1000" \
      | jq '.events
            | group_by(.event_type)
            | map({
                event_type: .[0].event_type,
                count: length,
                total_seconds: (map(.duration_seconds) | add),
                total_steps:  (map(.steps_completed)  | add)
              })'
