# Production Plan 01: Packaging and Roles

## Goal
Ship **one Python codebase** where:
- Trainers (user-facing SDK/CLI), the cloud control plane, and worker daemons all use the **same `distensor` training backend**.
- Changes in `distensor` propagate across all roles via normal release/versioning, without forked logic.

## Current Reality in This Repo (Ground Truth)
- **Worker daemon**: `distensor.node` (`distensor/node/server.py`, `distensor/node/daemon.py`)
- **Control-plane hub**: `distensor.hub` (`distensor/hub/server.py`, `distensor/hub/services/*`)
- **Trainer coordinator**: `distensor.training.Trainer` (`distensor/training/trainer.py`)
- Sandbox demonstrates the intended shape: `sandbox/README.md`, `sandbox/orchestrator.py`, `sandbox/docker-compose.yml`

## Design Choice: One Distribution, Multiple Roles
We publish a single Python distribution: **`distensor`**.

Roles are implemented as modules within the same package:
- **Trainer SDK**: `distensor` + `distensor.training`
- **Worker daemon**: `distensor.node` (already exists)
- **Cloud control plane**: evolve `distensor.hub` into a production cloud service (multi-tenant + persistent)

This keeps the “python backend for training” identical across deployments.

## Constraint: Role-Specific Dependencies Must Not Leak
The cloud will need deps like an HTTP server, DB driver, migrations tooling, etc. The worker may need machine telemetry tooling. The trainer should remain as light as possible.

### Packaging Mechanism
Use optional extras in `pyproject.toml`:
- `distensor[trainer]`: minimal dependencies for end users and trainers
- `distensor[worker]`: dependencies for the node daemon (telemetry, service mgmt helpers, etc.)
- `distensor[cloud]`: dependencies for production hub/cloud services (DB, HTTP API, metrics, tracing)
- `distensor[dev]`: local dev/testing/linting

### Entry Points (Console Scripts)
Expose clear role entrypoints (names indicative; final names should match current CLI conventions in the repo):
- `distensor-node` → `distensor.node.server:main` (already has `main()`)
- `distensor-node-daemon` → `distensor.node.daemon:main` (already has `main()`)
- `distensor-hub` → `distensor.hub.server:main` (already has `main()`)
- `distensor` → trainer/admin CLI wrapper (to be introduced)

## Constraint: Version Drift Must Be Enforced, Not “Best Effort”
Because trainer, hub, and workers are separately installed and updated, we need a contract that prevents subtle mismatches.

### Required Compatibility Artifacts
- **Distribution version**: `distensor.__version__` (semantic versioning)
- **Protocol version**: integer for gRPC/HTTP orchestration contracts
- **Capabilities document**: exchanged at join time (backend type, memory, supported features)

### Enforcement Rules
- Hub (cloud) stores for each run:
  - `required_protocol_version`
  - `required_distensor_version_range`
  - `required_capabilities` (e.g., CUDA required, min VRAM, region constraints)
- Trainer and workers must refuse to join if incompatible.

## Design Choice: Keep One Canonical Protocol Definition
This repo already uses protobufs under `distensor/proto/` and `*.proto`.

Rules:
- **gRPC remains the trainer↔hub and hub↔worker control plane** (already true)
- **P2P remains worker↔worker data plane** (already true via `distensor.node.services.p2p`)
- Add a separate **HTTP API** for dashboards (see UI plan), but treat it as a projection of control-plane state, not the source of truth for training execution.

## Operational Constraint: “Worker installs as Python package”
Given the choice to distribute workers via pip/uv:
- Workers run `python -m distensor.node.daemon ...` or installed console script.
- Worker updates can be:
  - manual (provider chooses when to upgrade)
  - assisted (worker checks allowed version range and prompts/auto-upgrades if configured)

This implies we must build:
- strict compatibility checks
- good rollout discipline (support N-1 minor versions)

## Deliverables from This Plan (Implementation-Oriented)
- `pyproject.toml` extras and console scripts
- centralized version/protocol constants (single source)
- join handshake that verifies protocol + distensor version range

