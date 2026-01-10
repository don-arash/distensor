# Production Plan 06: Deployment and Operations

## Context: Where This Fits in disTensor

This document addresses the operational realities of running a **production cloud service that handles money**. While previous plans focused on architecture and APIs, this plan covers the deployment patterns, observability, and operational procedures required for a reliable, trustworthy marketplace.

### The Operational Challenge

disTensor's cloud layer is not a typical web application—it's a **financial system with real-time coordination requirements**:

| Concern | Typical SaaS | disTensor Cloud |
|---------|--------------|-----------------|
| **Downtime impact** | Users wait | Active training jobs may fail |
| **Data integrity** | Business logic errors | Financial disputes, incorrect payouts |
| **Upgrade frequency** | Weekly/monthly | Must support multiple client versions |
| **Observability depth** | Request tracing | Per-microbatch attribution for billing |

A bug that causes 1% of training steps to be misbilled could result in thousands of dollars in disputes. This raises the bar for testing, monitoring, and incident response.

### The Deployment Topology

Unlike the training data plane (which is inherently distributed), the cloud control plane follows a conventional architecture:

```
┌─────────────────────────────────────────────────────────────────┐
│                        Load Balancer                             │
│                    (TLS termination, routing)                    │
└───────────────────────────┬─────────────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  HTTP API    │    │  gRPC Hub    │    │  Background  │
│  (stateless) │    │  (stateless) │    │   Workers    │
└──────┬───────┘    └──────┬───────┘    └──────┬───────┘
       │                   │                   │
       └───────────────────┼───────────────────┘
                           │
           ┌───────────────┼───────────────┐
           ▼               ▼               ▼
    ┌────────────┐  ┌────────────┐  ┌────────────┐
    │  Postgres  │  │   Redis    │  │  Object    │
    │ (durable)  │  │(ephemeral) │  │  Storage   │
    └────────────┘  └────────────┘  └────────────┘
```

Key properties:
- **HTTP API and gRPC Hub are stateless**: Scale horizontally, rolling deploys
- **Background workers handle async tasks**: Billing aggregation, cleanup jobs
- **Backing stores are managed services**: Postgres (RDS), Redis (ElastiCache), S3

### Relationship to Existing Architecture

The current sandbox (`sandbox/docker-compose.yml`) provides a local approximation:

| Sandbox | Production |
|---------|------------|
| Single coordinator container | Multiple hub replicas behind LB |
| In-memory registries | Postgres + Redis |
| No persistence | Durable state, backups, replication |
| No auth | mTLS, API keys, OAuth |
| Docker Compose | Kubernetes / managed VMs |

The transition is primarily **infrastructure**, not code. The hub services (`distensor.hub.services.*`) run the same logic; only the backing stores change.

### Why Independent Deployment Matters

In the disTensor model, three components are deployed independently:

1. **Cloud** (we control): Runs in managed infrastructure, versioned releases
2. **Trainers** (users control): Updated when users choose to upgrade their SDK
3. **Workers** (providers control): Updated when providers choose to upgrade daemons

This means:
- The cloud must handle **multiple simultaneous client versions**
- Version enforcement (Plan 01) must reject incompatible clients **before** they cause problems
- Rolling deploys must maintain **N-1 compatibility** during transitions

### The Trust and Safety Dimension

A paid marketplace is a target for fraud:

| Attack Vector | Impact | Mitigation |
|---------------|--------|------------|
| **Fake compute** | Provider claims work not done | Signed usage events, trainer cross-validation |
| **Sybil providers** | Flood marketplace with bad actors | Identity verification, trust scores |
| **Allocation gaming** | Claim allocations, never execute | Lease expiry, reputation penalties |
| **Payment fraud** | Chargebacks after payout | Payout delays, fraud detection |

Operational procedures must include the ability to:
- Revoke identities immediately
- Freeze payouts pending investigation
- Export complete audit trails for disputes

These are **day-one requirements** for a marketplace, not future features.

---

## Goal
Deploy a production control plane that is:
- secure enough for a paid marketplace
- scalable and observable
- safe to upgrade while runs are active

## Design Choice: Separate “Cloud Control Plane” Deployments from “Training Data Plane”
Even though all code is in one Python distribution, we deploy separately:
- Cloud control plane (hub + HTTP API) runs in managed infra (Kubernetes/VMs)
- Trainers run where users run them (initially: user machines)
- Workers run on provider machines

Constraint:
- each deployment updates on its own schedule; thus compatibility enforcement is required (see API plan).

## Environments
Minimum:
- **dev**: local sandbox (`sandbox/`) + local UI
- **staging**: cloud-like deployment, limited worker pool, real persistence
- **prod**: full marketplace

## Observability Requirements
### Metrics
Collect at least:
- request rates/latency/error rates (gRPC and HTTP)
- allocation success/failure, time-to-allocate
- worker churn, heartbeat failures, stale pruning rates
- run lifecycle durations
- billing pipeline lag

### Logs
Structured logs with:
- `request_id`, `run_id`, `worker_id`, `user_id`
- security-relevant events (auth failures, revocations)

### Tracing
Optional early, but valuable once multi-service:
- propagate trace IDs from HTTP gateway to gRPC services

## Operational Safety Constraints
### Database migrations
- migrations must be forward-compatible with N-1 cloud version for rolling deploys

### Secrets and keys
- keep API keys, signing keys, and TLS private keys in a secret manager
- rotate keys without downtime

### Rate limiting and abuse prevention
- per-tenant rate limits for HTTP APIs
- per-worker limits for registration/heartbeat frequency

## Upgrade Strategy
### Hub/cloud upgrades
- rolling deploy with compatibility window:
  - accept `protocol_version` N and (optionally) N-1
- enforce run-level constraints on join

### Worker upgrades
- allow providers to update independently
- worker reports:
  - `distensor_version`
  - `protocol_version`
- cloud can:
  - mark workers “deprecated” and stop allocating
  - enforce minimum version after a grace period

### Trainer upgrades
- trainers are user-controlled; enforce compatibility at run creation and worker join.

## Incident Response Basics
Must be possible to:
- revoke a worker identity (suspected fraud/malware)
- revoke allocations in flight (drain/evict)
- freeze payouts while investigating disputes
- export an audit trail for a run (allocations, usage events, price rules)

## Backups and Data Retention
Define retention policies:
- control-plane DB: long retention for billing/audit
- telemetry: shorter retention, aggregated rollups longer
- artifacts/checkpoints: user-configurable retention with explicit costs

