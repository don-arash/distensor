Earnings and Trust
==================

This page documents how a provider's contribution is recorded and
surfaced through the cloud API, how uptime is measured, and how the
trust score evolves.

Audience: a provider asking "how do I get paid, and how is my standing
on the network determined."

Reading your usage summary
--------------------------

The cloud API exposes a per-provider rollup at ``GET /usage/provider``.
The handler is :func:`distensor.cloud.api.routers.usage.get_provider_usage`
and the response model is
:class:`distensor.cloud.api.schemas.ProviderUsageResponse`.

Request::

    curl -fsS \
      -H "Authorization: Bearer dt_p_..." \
      "https://<api-host>/usage/provider?start=2026-04-01T00:00:00Z&end=2026-04-30T23:59:59Z"

If ``start`` / ``end`` are omitted, the handler defaults to the last
30 days (``end = now (UTC)``, ``start = end - 30d``).

Response shape (``ProviderUsageResponse``):

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Field
     - Meaning
   * - ``provider_id``
     - Your provider UUID. Matches ``provider_id`` from ``/auth/me``.
   * - ``total_duration_seconds``
     - Sum of ``duration_seconds`` across every recorded ledger event
       for runs you served in the period.
   * - ``total_steps``
     - Sum of ``steps_completed`` reported in those events.
   * - ``total_bytes_transferred``
     - Sum of ``bytes_transferred`` (gradient, parameter, and
       activation traffic combined).
   * - ``run_count``
     - Number of distinct runs that drew on workers from your
       provider account.
   * - ``worker_count``
     - Number of distinct workers (``node_id``) that produced events.
   * - ``total_flops``
     - Sum of FLOPs reported (``LedgerEvent.flops``); ``0`` for events
       that did not report FLOPs.

The fields above are produced by
:meth:`distensor.cloud.services.accounting.AccountingService.get_provider_usage`,
which aggregates ``LedgerEvent`` rows scoped by
``Worker.provider_id`` over the requested ``DateRange``.

Payment cadence
---------------

.. note::

   verify with project owner: payouts are not yet automated. The
   accounting service records ledger events and produces summaries,
   but no payout pipeline is wired into it. Current implementation
   tracks per-event duration / steps / bytes / FLOPs on the
   ``LedgerEvent`` table, so historical totals are durable. The
   conversion to a fiat or crypto payout (rate, cadence, settlement
   currency) is policy-level and is set out-of-band by the project
   owner.

Uptime and "contributing"
-------------------------

A worker is considered live when its heartbeat is fresh in Redis. The
relevant constants live in code:

- ``distensor.node.config.NodeConfig.heartbeat_interval_seconds`` —
  default ``10.0`` (the node sends a heartbeat to the hub every ten
  seconds).
- ``distensor.cloud.services.worker_registry.WorkerRegistryService`` —
  constructed with ``heartbeat_ttl=30`` (the Redis key expires 30
  seconds after the most recent heartbeat).

A worker counts as "contributing" toward your earnings rollup only
while it is producing ``LedgerEvent`` rows for an active run. A worker
that is registered and heartbeating but not allocated to a run records
no ``USAGE_*`` events, and its time does not appear in
``ProviderUsageResponse``.

Trust score
-----------

Each worker carries a ``trust_score`` on the ``Worker`` row, clamped to
``[0.0, 1.0]``. The score is consumed by the allocation service at
selection time:
:class:`distensor.cloud.services.allocation` filters candidate workers
by ``Worker.trust_score >= constraints.min_trust_score`` (default
``0.5``), so a worker below that threshold simply will not be picked
up for new runs.

The score changes via
:meth:`distensor.cloud.services.worker_registry.WorkerRegistryService.update_trust_score`,
which applies a delta and clamps the result. The signal sources that
drive the delta are not yet codified as a single algorithm:

- The admin endpoint ``POST /admin/workers/{node_id}/trust-score``
  applies an explicit delta (used by operators).
- Beyond that, automated trust adjustments tied to allocation outcomes
  (failed steps, dropped heartbeats, completed runs) are intentionally
  thin in the current code path.

.. note::

   verify with project owner: the trust-score *inputs* — what
   automated signals contribute deltas — are an implementation detail
   in flux. What is stable: (a) the field is durable on the ``Worker``
   row, (b) it is the gate the allocator applies via ``min_trust_score``,
   and (c) it is bounded ``[0.0, 1.0]``. To improve standing today, run
   well-behaved workers (steady heartbeats, completed allocations,
   honest capability advertisement) and flag any operator-applied
   reductions in a support ticket.

You can read your own workers' current trust scores from
``GET /workers``::

    curl -fsS \
      -H "Authorization: Bearer dt_p_..." \
      https://<api-host>/workers

Each item in the ``WorkerListResponse`` includes ``trust_score`` along
with ``status``, ``last_heartbeat``, and ``capabilities``.

Per-run and per-event detail
----------------------------

If you want event-level granularity for a specific run you served on,
trainers (run owners) can fetch ``GET /usage/run/{run_id}/events``;
that endpoint requires the trainer's API key (``RequireUser``), not
the provider's. Providers see only the per-provider rollup and the
worker-level detail attached to their own workers.

Provider-side TUI
-----------------

The ``distensor-tui`` dashboard surfaces live worker state (status,
last heartbeat, capability, log tail) but does not currently include
an earnings panel — there is no ``earnings`` command in the TUI today.
Use the ``curl`` recipe above against ``/usage/provider`` for earnings
totals; this is on the roadmap to be folded into the dashboard.

Worked example: monthly rollup
------------------------------

Sum FLOPs and worker-hours for a calendar month::

    curl -fsS \
      -H "Authorization: Bearer dt_p_..." \
      "https://<api-host>/usage/provider?start=2026-04-01T00:00:00Z&end=2026-05-01T00:00:00Z" \
      | jq '{
          provider_id,
          worker_hours: (.total_duration_seconds / 3600),
          tflops: (.total_flops / 1e12),
          run_count,
          worker_count
        }'
