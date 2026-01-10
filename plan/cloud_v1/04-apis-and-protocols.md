# Production Plan 04: APIs and Protocols

## Context: Where This Fits in disTensor

This document defines the **external contracts** that make disTensor a viable platform for third-party trainers and providers. While previous plans focused on internal architecture, this plan addresses the public-facing APIs that developers and operators will build against.

### The Integration Surface

disTensor exposes functionality to multiple audiences with different needs:

| Audience | Primary Interface | Concerns |
|----------|------------------|----------|
| **ML Practitioners** | Python SDK (`distensor` package) | Familiar PyTorch semantics, minimal complexity |
| **Automation/CI** | CLI + programmatic SDK | Scriptable, machine-readable output |
| **Dashboards** | HTTP API | Browser-friendly, real-time updates, pagination |
| **Compute Providers** | Daemon + HTTP API | Easy onboarding, earnings visibility |
| **Internal Services** | gRPC | Strong typing, streaming, performance |

### The Protocol Hierarchy

disTensor uses a layered protocol strategy that balances performance with usability:

```
┌─────────────────────────────────────────────────────────────┐
│                    HTTP/REST (Dashboards)                    │
│        Browser-friendly, JSON, WebSocket for live updates   │
├─────────────────────────────────────────────────────────────┤
│              gRPC (Control Plane: Trainer↔Hub↔Worker)        │
│         Strongly typed, streaming, protocol buffers          │
├─────────────────────────────────────────────────────────────┤
│                   P2P (Data Plane: Worker↔Worker)            │
│         Direct tensor transfers, ring collectives            │
└─────────────────────────────────────────────────────────────┘
```

Each layer exists for a reason:
- **P2P**: Maximum bandwidth for tensor operations (GB/s throughput requirement)
- **gRPC**: Reliable RPC for orchestration (existing `distensor.proto` definitions)
- **HTTP**: Universal accessibility for web UIs and integrations

### Relationship to Existing Architecture

The current codebase is already gRPC-first with well-defined services:

| Proto File | Services | Purpose |
|------------|----------|---------|
| `services.proto` | MeshService, JobService, TrainingService | Hub control plane |
| `worker.proto` | WorkerService | Trainer→Worker execution commands |
| `sync.proto` | SyncService | Coordination primitives |
| `checkpoint.proto` | CheckpointService | Distributed checkpoint operations |

This plan extends (not replaces) these definitions with:
- **Version enforcement fields** for compatibility checking
- **Authentication metadata** for multi-tenant access control
- **Metering events** for usage tracking and billing

The HTTP API is a **new addition** specifically for dashboards and integrations that cannot speak gRPC.

### Why Compatibility Is Non-Negotiable

In a marketplace with independently deployed components:

```
Trainer (v1.2.3) ─────┐
                      ├───→ Cloud Hub (v1.2.5) ───→ Worker A (v1.2.3)
Trainer (v1.1.0) ─────┘                          └→ Worker B (v1.2.0)
```

Version mismatches cause subtle bugs:
- Protobuf field changes may silently drop data
- Algorithm changes may produce incorrect gradients
- Capability assumptions may cause runtime failures

This plan establishes **explicit version contracts** enforced at connection time, not discovered during training.

### The Authentication Challenge

Unlike datacenter training where all components share a trust boundary, disTensor must authenticate:

1. **Trainers to Cloud**: "I am a paying customer with permission to use compute"
2. **Workers to Cloud**: "I am a legitimate provider registered to earn revenue"
3. **Trainers to Workers**: "I have a valid allocation for this run"
4. **Workers to each other**: "We are part of the same authorized run"

Each relationship has different security properties (long-lived vs. ephemeral, revocable vs. cached). This plan specifies the credential types and flows for each.

---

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

