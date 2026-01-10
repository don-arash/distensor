# Production Plan 01: Packaging and Roles

## Context: Where This Fits in disTensor

**disTensor** is a decentralized distributed training platform that enables large-scale ML training on heterogeneous consumer compute. Unlike traditional distributed training frameworks (DeepSpeed, FSDP) that assume homogeneous datacenter infrastructure, disTensor is designed for a marketplace model where compute providers contribute diverse hardware (consumer GPUs, M-series Macs, cloud instances) and trainers pay for usage.

This cloud_v1 plan series transforms the existing open-source training backend into a production cloud service. The packaging strategy in this document is foundational because it determines how the same codebase serves three distinct deployment contexts:

1. **Trainers**: ML practitioners who submit training jobs and pay for compute. They interact via Python SDK/CLI and need a minimal, fast-installing package.
2. **Workers**: Compute providers running node daemons on their machines. They earn revenue by contributing GPU/CPU cycles.
3. **Cloud**: The central hub that orchestrates the marketplace—handling discovery, allocation, billing, and trust.

The key architectural principle: **one Python codebase, multiple roles**. This ensures the "training backend" (the actual distributed training logic in `distensor.training`, `distensor.sync`, `distensor.node`) is identical across all deployments. Bug fixes and optimizations automatically flow to everyone.

### Relationship to Existing Architecture

The current codebase already embodies this separation:
- `distensor.hub` → becomes the cloud control plane (multi-tenant, persistent)
- `distensor.node` → the worker daemon (already production-ready)
- `distensor.training.Trainer` → the trainer SDK (orchestrates runs)

The sandbox environment (`sandbox/`) demonstrates the intended production shape in Docker. This plan formalizes the packaging and versioning discipline required when these components are deployed independently across the internet.

### Why This Matters for the Marketplace Vision

A compute marketplace only works if:
- Trainers can trust that their code runs correctly on diverse hardware
- Providers can update their daemons without breaking ongoing jobs
- The cloud can enforce compatibility and mediate disputes

This document establishes the technical foundation for that trust through strict versioning, capability negotiation, and a clean dependency hierarchy.

---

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

Important: **extras do not remove base dependencies**. Today, `pyproject.toml` has heavyweight deps (notably `torch`) in the base `project.dependencies`, so `distensor[cloud]` will still install them. This plan assumes we either:
- (Phase 1) accept that leakage while the cloud is still internal/early, or
- (Phase 2) refactor base deps into role-specific extras so the hub/cloud install can be truly minimal.

### Entry Points (Console Scripts)
Expose clear role entrypoints (names indicative; final names should match current CLI conventions in the repo):
- `distensor-node` → `distensor.node:main` (already exists; delegates to the node server `main()`)
- `distensor-hub` → `distensor.hub:main` (already exists; delegates to the hub server `main()`)
- `distensor-node-daemon` → `distensor.node.daemon:main` (to be added; daemon mode entry point already exists)
- `distensor` → trainer/admin CLI wrapper (optional; to be introduced later, once CLI scope is defined)

## Constraint: Version Drift Must Be Enforced, Not “Best Effort”
Because trainer, hub, and workers are separately installed and updated, we need a contract that prevents subtle mismatches.

### Required Compatibility Artifacts
- **Distribution version**: `distensor.__version__` (semantic versioning)
- **Protocol version**: `VersionHeader.protocol_version` (already exists in protobufs; used on all control-plane RPCs)
- **Capabilities document**: exchanged at join time (backend type, memory, supported features). Today this is partially covered by `NodeRegistration` fields + `NodeRegistration.capabilities`.

### Enforcement Rules
- Hub (cloud) stores for each run:
  - `required_protocol_version`
  - `required_distensor_version` (exact match policy)
  - `required_capabilities` (e.g., CUDA required, min VRAM, region constraints)
- Trainer and workers must refuse to join if incompatible.

Exact-match policy (default for this cloud_v1 track):
- **Protocol**: the hub rejects clients with an incompatible protocol major/minor.
- **distensor version**: the hub rejects joins if the client’s `distensor.__version__` does not exactly match the hub’s.

Implementation note: protobuf messages already carry `VersionHeader` everywhere; to enforce exact `distensor` version we need the client to transmit it in the join handshake (for example by extending `VersionHeader` with a `distensor_version` field, or by adding a dedicated field to the relevant join/registration RPCs).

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
- `pyproject.toml` extras and console scripts (including daemon entry point)
- centralized version/protocol constants (single source; protocol already exists)
- join/registration handshake that verifies:
  - protocol compatibility
  - **exact** `distensor` version match
  - required capabilities (where applicable)

