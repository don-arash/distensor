# Production Plan 03: Cloud Services and Storage

## Context: Where This Fits in disTensor

This document transforms disTensor from an open-source training framework into a **production cloud service for a compute marketplace**. The existing hub (`distensor.hub`) provides the right abstractions; this plan replaces ephemeral in-memory state with durable, multi-tenant infrastructure.

### The Marketplace Vision

disTensor's long-term goal is democratized access to large-scale ML training:

- **For trainers**: Submit a training job, pay for compute, get results—without managing infrastructure
- **For providers**: Contribute idle GPU/CPU cycles, earn revenue, no expertise required
- **For the ecosystem**: Lower the barrier to training large models, reduce compute monopolization

This requires a cloud layer that goes far beyond the current hub:

| Current Hub | Production Cloud |
|-------------|------------------|
| Single-tenant | Multi-tenant with isolation |
| In-memory registries | Postgres + Redis persistence |
| No authentication | API keys, OAuth, machine identity |
| No billing | Usage metering, pricing, payouts |
| No history | Audit logs, run history, analytics |

### Why "Evolve, Don't Rebuild"

A key architectural decision: **we evolve `distensor.hub` rather than building a separate cloud system**. Benefits:

1. **One codebase**: The same gRPC services handle both local sandbox and production cloud
2. **Tested patterns**: The hub's service decomposition (Mesh, Job, Training, Checkpoint, Sync) is already validated
3. **Faster iteration**: Changes to orchestration logic ship with the Python package, not cloud deployments
4. **Consistency**: Trainer SDK, cloud, and workers all use identical message types and protocols

The production work is primarily about **replacing backing stores** (in-memory → Postgres/Redis) and **adding multi-tenant authorization**, not reimplementing business logic.

### Relationship to Existing Architecture

The current hub services map directly to production services:

| Current Hub Service | Production Service | Added Responsibilities |
|--------------------|-------------------|----------------------|
| `MeshServiceImpl` | Worker Registry | Durable records, heartbeat TTLs, trust scores |
| `JobServiceImpl` | Run Service | Multi-tenant, progress tracking, artifact pointers |
| `TrainingServiceImpl` | (merged into Run) | Status lifecycle, checkpoint coordination |
| (new) | Allocation Service | Matchmaking, leasing, drain/evict policies |
| (new) | Identity/Auth Service | API keys, OAuth, machine identity, run credentials |
| (new) | Accounting/Ledger | Usage events, pricing rules, invoices, payouts |

### Why This Matters for Trust

A paid marketplace requires trust infrastructure that doesn't exist in the current codebase:

- **Identity**: Who is this trainer? Who owns this worker?
- **Authorization**: Can this trainer access this worker? Can this worker claim this allocation?
- **Accountability**: How much compute was used? Was the provider honest? Did the trainer pay?
- **Auditability**: What happened during a disputed run?

This plan establishes the data model and service boundaries to support these requirements while preserving the training execution performance achieved through the control/data plane separation.

---

## Goal
Turn the existing hub concept (`distensor.hub`) into a real cloud control plane that supports:
- multi-tenancy (many trainers and providers)
- persistent state and history
- allocation/leasing, billing, payouts
- autoscaling and operational safety

## Design Choice: Evolve `distensor.hub` into the Cloud Control Plane Core
Rather than building a new cloud from scratch, we treat `distensor.hub` as the nucleus:
- keep the gRPC control-plane semantics
- replace in-memory registries with persistent and scalable backing services

### Why
- It matches the current architecture and sandbox.
- It preserves “one codebase” across trainer/cloud/worker.

### Constraint
The current hub registries are in-process (`distensor.hub.registry.*`). Production requires external persistence and concurrency control.

## Service Decomposition (Minimal Production Set)
This is the smallest set that can support a paid marketplace with dashboards.

### 1) Identity and Auth Service
Responsibilities:
- issue API keys / OAuth tokens for trainers (user accounts)
- enroll provider machines (worker identity)
- mint run-scoped credentials (short-lived)

Constraint:
- Must support revocation and rotation without breaking running jobs.

### 2) Worker Registry Service
Responsibilities:
- store durable provider records (owner, payout settings, trust score)
- store worker hardware profiles (CUDA/MPS/CPU, memory, region)
- track ephemeral liveness (heartbeats)

Backing:
- Postgres for durable records
- Redis (or similar) for heartbeats/leases to avoid DB hot writes

### 3) Allocation (Matchmaking) Service
Responsibilities:
- choose a set of workers that satisfy constraints:
  - required backend types (cuda/mps/cpu)
  - min memory / capability labels
  - region / latency / pricing constraints
- create a lease with expiry and renewal rules
- handle drain/evict policies

Autoscaling:
- queue-based worker matching can be scaled independently from API serving

### 4) Run Service
Responsibilities:
- create/update run metadata:
  - required versions
  - requested topology shape
  - status lifecycle (queued/running/failed/completed)
- store progress summaries (epoch/step markers, last checkpoint pointer)
- store trainer association and audit history

### 5) Accounting / Ledger Service
Responsibilities:
- ingest usage events from workers and trainer summaries
- compute charges and provider payouts according to pricing rules
- produce invoices and payout batches

Design choice:
- ledger is append-only and immutable (event sourcing style), even if you also maintain rollups.

Constraint:
- A paid marketplace needs strong anti-fraud properties; reconcile worker-signed usage with trainer-reported usage.

### 6) Telemetry Ingest + Query
Responsibilities:
- logs (run-level and worker-level)
- metrics (throughput, failure rates, p2p transfer stats)
- traces (optional)

Constraint:
- dashboards must remain responsive under load; do not query production databases for high-cardinality telemetry directly.

## Storage Choices
### Postgres (authoritative state)
Tables/entities (conceptual):
- `users` (trainers)
- `providers` (owners)
- `workers` (machines)
- `runs`
- `allocations` (run↔worker leases)
- `pricing_rules`
- `ledger_events`
- `invoices`, `payouts`

### Redis (ephemeral coordination)
Used for:
- heartbeats (worker liveness)
- allocation lease TTLs
- short-lived join tokens

### Object Storage (artifacts)
Used for:
- distributed checkpoints (manifests + shard files)
- run logs bundles (optional)
- profiling outputs

Constraint:
- the cloud stores *pointers* and access controls, not heavy blobs in Postgres.

## Autoscaling Model
Stateless services (scale horizontally):
- HTTP API server (for dashboards)
- gRPC control plane gateway (hub endpoints)
- matchmaking workers

Stateful backing services (managed where possible):
- Postgres
- Redis
- object storage

## Security and Compliance Constraints
Minimum viable requirements:
- per-tenant access control (trainer can only see their runs; provider sees their workers/payouts)
- audit log for admin actions and financial events
- secure secret storage for keys and tokens

## How This Maps to Existing Repo Modules
- Node registration and heartbeats already exist in:
  - `distensor.node.server.Node._register_with_hub()`
  - `distensor.hub.services.mesh.MeshServiceImpl.RegisterNode/HeartbeatNode`
- Job lifecycle exists but is currently in-memory:
  - `distensor.hub.services.job.JobServiceImpl` + `distensor.hub.registry.jobs.JobRegistry`
- Production work is to keep the RPC surfaces but move storage out-of-process and add multi-tenant authorization.

