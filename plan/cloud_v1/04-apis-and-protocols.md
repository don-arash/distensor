# Production Plan 04: APIs and Protocols

## Goal
Define a clean contract so:
- trainers can coordinate runs
- workers can register/claim allocations
- dashboards can observe everything
- upgrades do not break compatibility

This plan is intentionally split into:
- **gRPC**: training control plane and execution-adjacent operations
- **HTTP**: dashboards and integrations (UI-friendly)

## Design Choice: Keep gRPC for Trainer/Worker Control Plane
Rationale:
- existing implementation is already gRPC-first (`distensor.proto`, `services_pb2_grpc`)
- gRPC is good for strongly typed RPC and streaming where needed

Constraints:
- browsers do not naturally speak gRPC (gRPC-web exists but complicates infra)
- dashboards should not need direct access to internal worker endpoints

## Design Choice: Add an HTTP API for UI, Not for the Training Critical Path
Dashboards need:
- list/filter/sort queries
- pagination
- auth cookies / standard JWT flows
- websockets/SSE for live updates

So: build HTTP APIs that project control-plane state stored in Postgres/Redis.

## Required API Surfaces (by actor)

### Trainer (SDK/CLI)
Trainer needs to:
- authenticate
- create a run
- request worker allocation
- fetch allocated worker endpoints and credentials
- report run progress summaries and optional metering summaries

### Worker (daemon)
Worker needs to:
- enroll / authenticate (provider identity)
- register and heartbeat (capabilities + status)
- claim an allocation (lease)
- send signed usage events (metering)
- receive revoke/drain signals (optional)

### Admin dashboard
Needs:
- list providers/workers/runs
- view incidents, fraud flags, disputes
- manage pricing rules and payout batches

### Trainer dashboard
Needs:
- list runs/jobs
- live status/progress
- cost burn + estimates vs actual
- artifacts index (checkpoint pointers, logs)

## Compatibility Contract (Non-Negotiable)
Introduce three pieces of compatibility metadata:
- **distensor_version**: semantic version of installed distribution
- **protocol_version**: integer for orchestration protocol changes
- **capabilities**: explicit feature flags and hardware profile

Enforcement rules:
- Cloud stores `required_protocol_version` + `required_distensor_version_range` on each run/allocation.
- Worker and trainer refuse to join if incompatible.

## Suggested Message/Schema Patterns
Even before final schema work, standardize patterns:
- Every control-plane response includes:
  - `version` header (already used via `make_version_header()` in comm/messages)
  - `request_id` for tracing
  - typed error (`code`, `message`, `details`)

## Authentication Approach (Practical)
Use a layered approach:
- Trainer ↔ Cloud:
  - API keys for early stage, migrate to OAuth later
- Worker ↔ Cloud:
  - provisioned machine identity + rotating short-lived tokens
- Trainer ↔ Worker:
  - run-scoped credentials (mTLS or signed tokens)

Constraint:
- paid marketplace requires revocation/rotation without redeploying everything.

## Where This Lives in the Repo
Today:
- gRPC surfaces are in `distensor/proto` and `distensor.hub.services.*`.
- Worker registration uses `MeshService.RegisterNode` / `HeartbeatNode`.

Production additions (still within this repo’s backend):
- multi-tenant auth interceptors (hub) + HTTP auth middleware (dashboard API)
- allocation/lease RPCs or extensions to existing services
- metering usage events schema

