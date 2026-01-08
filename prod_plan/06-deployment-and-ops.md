# Production Plan 06: Deployment and Operations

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

