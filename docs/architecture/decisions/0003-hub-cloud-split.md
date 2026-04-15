# ADR 0003: Hub and Cloud are separate services

- **Status:** Accepted
- **Date:** 2025-04-01
- **Deciders:** core team

## Context

A production control plane needs three distinct things:

1. A low-latency, high-fanout gRPC surface for workers (register, heartbeat,
   stream commands).
2. An HTTP/JSON surface for dashboards, SDKs, OAuth, billing, and signed
   installers.
3. Durable storage, metering, and admin tooling.

Stuffing all three into one process couples their failure domains, release
cadences, and security postures.

## Decision

Two independent services, one shared substrate:

- **Hub** (`distensor.hub`, gRPC `:50051`) — authoritative for mesh state.
  Workers register and heartbeat here only. Writes into Redis (hot) and
  Postgres (durable).
- **Cloud** (`distensor.cloud`, HTTP `:8000`) — FastAPI app for UI/SDK/OAuth/
  billing. **Reads** from Redis/Postgres, never accepts worker writes.
- Training can continue if Cloud is down; Hub is the critical dependency.

## Consequences

### Positive

- Each plane scales, deploys, and fails independently.
- Security: Cloud holds the API-key issuing surface; Hub sees only
  already-issued credentials via its auth interceptor.
- The Hub's wire protocol is purely proto/gRPC — no HTTP framing, JSON
  serialization, or FastAPI machinery on the worker critical path.

### Negative

- Two services to operate, observe, and upgrade in lockstep when the shared
  schema changes.
- Tight coupling through Redis/Postgres schemas — an ADR should precede any
  schema change.
- Cost: duplicated auth logic (gRPC interceptor + FastAPI dependency).

### Neutral

- Redis is ephemeral (TTL'd worker sets); Postgres is durable (allocations,
  runs, ledger). Splitting responsibility here is load-bearing — see
  [ADR 0004](0004-hybrid-node-registry.md).

## Alternatives considered

- **Single monolith** — rejected: couples release cadence and failure
  domains; puts FastAPI on the worker critical path.
- **Hub as an HTTP service too** — rejected: worker-side streaming RPCs are
  gRPC-native; dual-protocoling the hub buys nothing.

## References

- Code: `distensor/hub/`, `distensor/cloud/`
- Architecture: [Hub](../control-plane/hub.rst),
  [Cloud](../control-plane/cloud.rst)
