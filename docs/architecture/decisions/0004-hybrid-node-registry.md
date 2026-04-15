# ADR 0004: Hybrid Redis + Postgres node registry

- **Status:** Accepted
- **Date:** 2025-04-05
- **Deciders:** core team

## Context

The hub has two access patterns for worker state that pull in opposite
directions:

- **Hot path:** "is worker X alive right now?" — called per-heartbeat, per
  allocation attempt, per health check. Must be O(1) and sub-millisecond.
- **Durable path:** "what did this provider earn last week?" — needs
  transactions, joins, history, and survives restarts.

Redis is fast but forgetful. Postgres is durable but slower and harder to
query at heartbeat rate.

## Decision

`HybridNodeRegistry` writes to both:

- **Redis** holds ephemeral state: heartbeats, leases, indexed worker sets
  by region / GPU type / trust score. TTL'd; a crash loses nothing
  irreplaceable.
- **Postgres** holds durable records: provider accounts, worker identity,
  ledger events, allocation history.

Read paths choose their backing store:

- Allocation scoring → Redis (indexed sets).
- Billing, admin queries, audit → Postgres.
- "Is this worker online?" → Redis TTL check.

Write paths dual-write when the fact is both ephemeral and durable (e.g. a
new worker registration writes identity to Postgres and sets the live TTL
key in Redis).

## Consequences

### Positive

- Hot-path allocation and heartbeat scale with Redis (O(1) set ops).
- Durable data survives Redis loss; Redis loss degrades liveness but does
  not corrupt history.
- Clean separation makes backup/restore policy obvious (Postgres is the
  source of record).

### Negative

- Dual-write correctness is a real concern. Every write path that touches
  both stores needs explicit ordering (Postgres first, then Redis, is the
  current invariant).
- Schema evolution is doubled — Redis key naming conventions plus Postgres
  migrations.

### Neutral

- Observability must cover both stores; dashboards that only tail Postgres
  miss liveness and vice versa.

## Alternatives considered

- **Postgres only** — rejected: heartbeat rate would saturate the WAL.
- **Redis only** — rejected: no durability; billing and audit demand a real
  database.
- **Postgres with `UNLOGGED` tables for hot state** — considered; rejected
  because Redis indexed sets and pub/sub are needed regardless.

## References

- Code: `distensor/cloud/registry/hybrid.py`, `distensor/cloud/cache/`,
  `distensor/cloud/db/models.py`
- Architecture: [Cloud](../control-plane/cloud.rst)
