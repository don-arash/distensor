# Production Plan 02: Control Plane vs Data Plane

## Goal
Design a cloud layer such that:
- Training execution stays on the **fast path** (low latency, high bandwidth).
- The cloud provides **persistent state**, **auth**, **discovery**, **allocation**, and **billing**.
- The same `distensor` backend code is used everywhere.

## Ground Truth in This Repo
The code already embodies the split:
- **Control plane (hub)**: `distensor.hub` (gRPC services; node registration, job lifecycle, topology assignment)
- **Data plane (workers)**: `distensor.node.services.p2p.P2PServiceImpl` (direct tensor transfers, bypassing hub)
- **Coordinator (trainer)**: `distensor.training.Trainer` queries hub, then orchestrates work across nodes

Your sandbox (`sandbox/`) is effectively a local “production shape”:
- coordinator container runs the hub
- workers containers run nodes
- runner container runs trainer scenarios

## Design Choice: Trainer-Authoritative Coordination
During a run, the **trainer process is the real-time coordinator**:
- It assigns/shapes the training schedule (PP/TP/DP orchestration).
- It issues the control RPCs that drive step execution.

The cloud **does not** sit on the per-step critical path.

### Why This Choice
- **Lower cloud complexity and cost**: cloud isn’t executing scheduling loops for every microbatch.
- **Faster iteration**: orchestration changes ship with `distensor` releases and immediately affect trainers.
- **Matches existing design**: current code already works like this.

### Constraints Introduced
- Connectivity: workers must be reachable by trainer (you indicated this is acceptable: providers can open ports/public IP).
- Reliability: trainer failure pauses a run (cloud must preserve enough state to resume/retry).
- Metering trust: cloud must defend against under-reporting or falsified usage (requires signed events and cross-checks).

## Control Plane Responsibilities (Cloud)
The cloud (production hub) is responsible for:
- **Identity and auth**
  - trainer identity
  - provider identity
  - run-scoped credentials
- **Worker registry and health**
  - durable provider records
  - ephemeral heartbeats
  - capability snapshots (CUDA/MPS/CPU, memory, region)
- **Allocation and leasing**
  - select workers for a run based on constraints
  - issue time-bound leases; revoke on policy violations
- **Run state**
  - run metadata, configuration, required versions
  - progress tracking (high-level; not every micro-step)
- **Accounting**
  - usage ledger (append-only)
  - pricing rules, payouts, invoices
- **Artifacts index**
  - pointers to checkpoints/logs stored in object storage
- **Observability**
  - event ingestion (job events, worker health)
  - dashboards query this

## Data Plane Responsibilities (Trainer + Workers)
Trainer↔Worker:
- shard load, forward/backward commands, optimizer steps (existing WorkerService patterns)

Worker↔Worker:
- P2P tensor transfers, collectives (TP/DP/PP sync) (existing P2PService patterns)

## What Stays in gRPC vs What Moves to HTTP
### gRPC (Execution Control)
- Trainer↔Hub (mesh queries, topology assignment, run lifecycle coordination)
- Worker↔Hub (register/heartbeat, allocation claim, usage heartbeats)
- Trainer↔Worker (execution commands)
- Worker↔Worker (P2P)

### HTTP (Dashboards + Integrations)
- Admin and trainer dashboards
- listing runs, workers, allocations
- cost and usage reports
- audit log views

Constraint: dashboards must never require direct access to worker gRPC endpoints.

## Failure and Recovery Model (Minimum Required)
- Hub stores durable:
  - run config and assigned worker set
  - checkpoint pointers
  - last known progress markers (step/epoch)
- If trainer dies:
  - workers lease eventually expires or is explicitly revoked
  - a new trainer process can resume from last checkpoint if it can re-claim the allocation

## Security Constraints (Non-Negotiable for a Paid Marketplace)
- Providers and trainers authenticate strongly.
- Run-scoped credentials are short-lived and least-privilege.
- Usage/metering events must be **signed** by worker identity and cross-validated by trainer summaries.
- Cloud is the source of truth for allocations and payouts.

