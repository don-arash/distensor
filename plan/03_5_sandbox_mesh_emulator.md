# Plan 03.5: Sandbox Mesh Emulator (Docker) - Compose → Swarm

## Overview

Build a local, repeatable “sandbox mesh” using containers to emulate a coordinator + N workers, with controllable network conditions and fault injection. This environment is used continuously from Plan 04 onward, and becomes the backbone of Plan 15 integration + chaos testing.

This plan is intentionally incremental:
- **Start with Docker Compose** for fast iteration and CI friendliness
- **Add Docker Swarm** once compose scenarios are stable and you want scheduling/scale realism

---

## Objectives

1. Provide a one-command way to start a coordinator + multiple workers
2. Exercise the **real gRPC transport path** end-to-end (no in-process mocks)
3. Enable fault injection (kill workers, add latency/packet loss, restart coordinator)
4. Provide a harness interface so Plans 04+ can plug in realistic integration tests

---

## Deliverables

### D3.5.1: Roles & Container Topology

- **Coordinator container**
  - Exposes gRPC API ports needed by the Python client
  - Maintains a registry of connected workers
- **Worker container(s)**
  - Connect to coordinator and register capabilities (may be *declared* initially; real detection later)
  - Expose a worker RPC endpoint for P2P / data streaming / collectives (as those plans land)

Minimum supported topologies:
- 1 coordinator + 2 workers
- 1 coordinator + 4 workers (enough to test DP×PP or small TP groups)

### D3.5.2: Networking & Determinism

- Containers share a dedicated docker network
- Stable service discovery (service names, predictable ports)
- A network shaping mode:
  - latency, bandwidth limits, packet loss

### D3.5.3: Fault Injection Hooks

Provide scripted scenarios:
- kill/restart a worker container during an operation
- kill/restart coordinator (basic reconnection behavior)
- partition the network between subsets of workers
- inject high latency to simulate “cross-region” links

### D3.5.4: Developer Workflow (Slow + Safe)

Milestone A: **Compose smoke test**
- Start coordinator + 2 workers
- Python client can connect and list workers

Milestone B: **Scale out**
- Start coordinator + 4–8 workers
- Run repeated connect/disconnect cycles; verify stability

Milestone C: **Network shaping**
- Add latency/bandwidth controls
- Confirm topology-aware logic sees the effects

Milestone D: **Swarm mode**
- Convert compose to swarm stack
- Validate identical behaviors under swarm scheduling
- Keep compose as the default harness; swarm as the “scale/chaos realism” harness

---

## Integration Points (Contracts for Later Plans)

- Coordinator publishes: worker registry + mesh state
- Workers publish: capability info + health status

The harness should expose:
- bring up mesh
- tear down mesh
- inject failure
- shape network

---

## Testing Strategy

- Smoke: container bring-up + client connects
- Stability: repeated join/leave loops
- Fault injection: worker kill mid-request
- Network: latency changes impact topology/heuristics

---

## Success Criteria

1. Docker Compose yields a usable multi-worker mesh for local development
2. The Python client exercises real gRPC calls against the sandbox
3. Fault injection scenarios are reproducible
4. Swarm mode runs the same scenarios as compose
