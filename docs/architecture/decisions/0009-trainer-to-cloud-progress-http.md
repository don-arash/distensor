# ADR 0009: Trainer reports step progress to Cloud API over HTTP

- **Status:** Accepted
- **Date:** 2026-04-21
- **Deciders:** don-arash

## Context

Prior to this change, no code path advanced `Run.current_step` in the cloud
database. `RunService.update_progress`, `JobRegistry.update_progress`, and
`PostgresRunRegistry.update_progress` were all defined but never called. As a
result, per-step ledger events (`STEP_COMPLETED`) and per-step training
metrics (loss, grad norm) existed only as a schema aspiration; the web
console's live loss curve was fed by a pub/sub channel that nothing actually
published to.

We need step data in Postgres to support:

- Historical loss curves on the run detail page (issue #58).
- FLOPs accounting per run and per provider (issue #57).
- Daily usage rollups (issue #60).

## Decision

The trainer (driver process) reports per-step progress directly to the cloud
HTTP API, reusing the existing `PATCH /runs/{run_id}/progress` endpoint. The
endpoint's payload is extended with optional `loss`, `grad_norm`, `flops`,
and `worker_id` fields. `RunService.update_progress` writes a
`STEP_COMPLETED` row to `ledger_events` on each advancing call.

The reporter is implemented as a `TrainingCallback` registered on the
`Trainer`, firing from the existing `on_step_end` hook. Transport errors are
logged and swallowed — a flaky cloud connection must not abort a training
run.

## Consequences

### Positive

- Per-step progress, loss, grad norm, and FLOPs land in Postgres on the
  existing HTTP path, unblocking the run detail loss curve, FLOPs
  accounting, and daily usage rollups without new wire protocols.
- The HTTP endpoint is already auth'd and versioned; no proto changes, no
  hub handler work, no new credential path for the trainer.

### Negative

- The trainer now requires the cloud API URL and a user API key to report
  progress. The reporter degrades gracefully (warning log, no error) when
  either is missing — progress simply isn't reported.
- Step events bypass the hub, so the hub does not observe per-step
  progress. Operators reading only hub state will not see step counters
  advance.

### Neutral

- `LedgerEvent.worker_id` is relaxed to nullable. Driver-mediated step
  events are not attributable to a specific worker; DP aggregation happens
  on the driver side.
- Future migration to a hub-mediated channel remains possible and would
  not invalidate the ledger schema or the UI work downstream of this
  decision.

## Alternatives considered

- **Trainer → Hub gRPC, hub writes to Postgres.** Matches the documented
  "Workers → Hub → Redis/Postgres ← Cloud API" flow more literally.
  Rejected for now because the hub has no existing step-progress RPC, no
  step-progress registry call site, and adding one requires proto changes,
  hub handler work, and a second credential path for the trainer. The
  HTTP endpoint is already shipped and auth'd; the only missing piece is
  a caller.
- **Trainer → Hub gRPC → Hub HTTPs cloud API.** Same architectural shape
  as option 1 with an extra hop and no extra benefit. Rejected.

## References

- Issues / PRs: GitHub issue #56 (STEP_COMPLETED ledger wire).
- Related ADRs: `0001-driver-mediated-execution` — this decision extends
  that principle to step progress reporting.
- Architecture: :doc:`../control-plane/cloud` ("Training progress
  reporting" section).
