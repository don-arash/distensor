# disTensor Build Plan
## Executive Summary

disTensor is a decentralized distributed training platform that leverages heterogeneous consumer compute (smartphones, laptops, gaming rigs, workstations) for large-scale machine learning training jobs. The system provides explicit control over 4D parallelism (Data, Tensor, Pipeline, Sequence) while keeping the user's training loop structure intact.

### Core Value Propositions

- **For ML Engineers:** Explicit control over distributed training with familiar PyTorch training loop semantics
- **For Compute Providers:** Monetize idle compute through a worker daemon
- **For the Ecosystem:** Open-source primitives enabling community-driven innovation in distributed systems

### Key Technical Differentiators

- **4D Parallelism First-Class:** DP, TP, PP, SP all explicitly configurable
- **Mesh-Aware Configuration:** Query what's possible before committing
- **Layered Control:** From full auto to manual tensor specs
- **Loss Attribution:** Every result traces back to workers, stages, and data
- **User Owns Training Loop:** System handles distribution, user writes standard PyTorch code

This directory contains the multi-step plan for building the `distensor` Python package and associated protocols. Each plan is designed to be implementable independently while respecting dependencies.

## Overview

disTensor is a decentralized distributed training platform. This plan focuses on the **Python library** and **protocols** - the open-source components that enable distributed training with explicit 4D parallelism control.

## Design Philosophy (Key Principles)

These principles from the PRD should guide all implementation decisions:

| Principle | Description |
|-----------|-------------|
| **Technical User Assumption** | Users understand distributed training. Provide control, not magic. |
| **Pre-processed Data** | Data is ready to consume. No transform serialization. |
| **User-Side Data Pipeline** | Data loading runs on user's process, streams to workers. |
| **Global Batch = Optimization Unit** | Clear semantics for batch sizes. |
| **4D Parallelism First-Class** | DP, TP, PP, SP all supported explicitly. |
| **Loss Attribution** | Every result traces to workers, stages, data. |
| **User-Defined Sharding** | User provides model sharding; system manages parallelism budget. |
| **Traceable Models Required** | Models must be fully FX-traceable; user's responsibility. |
| **Mesh-Aware Configuration** | Query what's possible before committing. |
| **User Owns Training Loop** | System handles distribution; user writes PyTorch code. |

### Key Simplification: User-Defined Sharding

**The user is responsible for:**
- Ensuring the model is fully traceable (`torch.fx.symbolic_trace`)
- Defining pipeline stage boundaries (`StageMapping`)
- Defining tensor parallel sharding (`TensorParallelSpec` when TP > 1)

**The system manages:**
- Validating the user's sharding configuration
- Allocating workers to stages (parallelism budget)
- Executing the pipeline schedule
- Scaling with data parallelism
- All communication (all-reduce, P2P activation transfer)

---

## Plan Index

| # | Plan | Description | Dependencies |
|---|------|-------------|--------------|
| 01 | [Foundation](01_foundation.md) | Core module, session, config, modes, exceptions | None |
| 02 | [Protocols](02_protocols.md) | Protobuf messages, gRPC service definitions | 01 |
| 03 | [Communication](03_communication.md) | gRPC client, P2P foundation, transport abstraction | 01, 02 |
| 03.5 | [Sandbox Mesh Emulator (Docker)](03_5_sandbox_mesh_emulator.md) | Docker-based mesh emulator (compose → swarm), fault injection, test harness | 03 |
| 04 | [Mesh Discovery](04_mesh_discovery.md) | Query mesh, model profiling, feasibility, cost | 01, 03 |
| 05 | [Graph Analysis](05_graph_analysis.md) | PyTorch FX tracing (strict), sharding validation | 01, 02 |
| 06 | [Distributed Model](06_distributed_model.md) | DistributedModel wrapper, user-defined sharding | 01, 03, 05 |
| 07 | [Collective Primitives](07_collective_primitives.md) | AllReduce, AllGather, Scatter, registry | 02, 03 |
| 07b | [Sync Model](07b_sync_model.md) | Where/when/how sync happens in 4D parallelism | 07 |
| 08 | [Optimizer](08_optimizer.md) | DistributedOptimizer, gradient sync | 06, 07 |
| 09 | [Data Pipeline](09_data_pipeline.md) | DataLoader, sources, prefetching, streaming | 03, 06 |
| 10 | [Results & Attribution](10_results_attribution.md) | LossResult, Attribution, Diagnostics | 02, 03 |
| 11 | [Weight Distribution](11_weights_distribution.md) | WeightsSource, sharding, cache | 02, 06 |
| 12 | [Checkpoint](12_checkpoint.md) | Distributed save/load, storage backends | 06, 08, 09 |
| 13 | [Profiling](13_profiling.md) | Training profiler, bottleneck analysis | 06, 09, 10 |
| 14 | [Extensions](14_extensions.md) | Custom collective algorithms | 07 |
| 15 | [Integration Testing](15_integration_testing.md) | Test infrastructure, CI/CD, examples | All |
| 16 | [Documentation](16_documentation.md) | API docs, guides, tutorials | All |
| 17 | [Fault Tolerance](17_fault_tolerance.md) | Worker failure detection & recovery | 03, 11, 12 |

---

## Dependency Graph

```
                                    ┌─────────────────────────────────────┐
                                    │                                     │
                                    ▼                                     │
┌──────────────┐              ┌──────────────┐                           │
│     01       │              │      02      │                           │
│  Foundation  │◄─────────────│   Protocols  │                           │
└──────┬───────┘              └──────┬───────┘                           │
       │                             │                                    │
       │         ┌───────────────────┼───────────────────┐               │
       │         │                   │                   │               │
       ▼         ▼                   ▼                   ▼               │
┌──────────────────────┐    ┌──────────────┐    ┌──────────────┐        │
│         03           │    │      05      │    │      07      │        │
│   Communication      │    │    Graph     │    │  Primitives  │        │
└──────────┬───────────┘    └──────┬───────┘    └──────┬───────┘        │
           │                       │                   │                 │
     ┌─────┴─────┬─────────────────┤                   │                 │
     │           │                 │                   │                 │
     ▼           ▼                 ▼                   │                 │
┌─────────┐  ┌─────────┐    ┌──────────────┐          │                 │
│   04    │  │   10    │    │      06      │◄─────────┘                 │
│  Mesh   │  │ Results │    │   Dist Model │                            │
└─────────┘  └─────────┘    └──────┬───────┘                            │
                                   │                                     │
              ┌────────────────────┼────────────────────┐               │
              │                    │                    │               │
              ▼                    ▼                    ▼               │
       ┌──────────────┐    ┌──────────────┐    ┌──────────────┐        │
       │      08      │    │      09      │    │      11      │        │
       │  Optimizer   │    │    Data      │    │   Weights    │        │
       └──────┬───────┘    └──────┬───────┘    └──────────────┘        │
              │                   │                                     │
              └─────────┬─────────┘                                     │
                        │                                               │
                        ▼                                               │
                 ┌──────────────┐                                       │
                 │      12      │                                       │
                 │  Checkpoint  │                                       │
                 └──────────────┘                                       │
                                                                        │
       ┌──────────────┐    ┌──────────────┐                            │
       │      13      │    │      14      │                            │
       │   Profiling  │    │  Extensions  │                            │
       └──────────────┘    └──────────────┘                            │
                                                                        │
                        ┌───────────────────────────────────────────────┘
                        │
                        ▼
       ┌──────────────┐    ┌──────────────┐
       │      15      │    │      16      │
       │   Testing    │    │    Docs      │
       └──────────────┘    └──────────────┘
```

**Note:** Plan **03.5 (Sandbox Mesh Emulator)** is a *testing harness*, not a strict code dependency. It is intentionally built early (right after Plan 03) and then used by Plans 04+ for realistic integration and fault/network scenarios.

---

## Suggested Build Order

### Phase 1: Core Infrastructure (Plans 01-03)
**Goal:** Establish foundation that all other modules depend on

1. **Plan 01: Foundation** - Start here. Create project structure, core types.
2. **Plan 02: Protocols** - Define the contract. All messages and services.
3. **Plan 03: Communication** - Enable talking to servers and peers.

### Phase 1.5: Sandbox Harness (Plan 03.5)
**Goal:** Create a repeatable multi-node environment early (before core training) to validate real gRPC behavior and enable fault/network scenarios.

4. **Plan 03.5: Sandbox Mesh Emulator (Docker)** - Compose first, then Swarm; provides deterministic multi-worker sandbox and fault injection.

### Phase 2: Analysis & Discovery (Plans 04-05)
**Goal:** Understand models and available compute

5. **Plan 05: Graph Analysis** - Analyze PyTorch models for partitioning.
6. **Plan 04: Mesh Discovery** - Query what's available.

### Phase 3: Core Training (Plans 06-10)
**Goal:** Enable the training loop

7. **Plan 06: Distributed Model** - The central abstraction.
8. **Plan 07: Collective Primitives** - Communication for training.
9. **Plan 08: Optimizer** - Gradient synchronization.
10. **Plan 09: Data Pipeline** - Feed data to training.
11. **Plan 10: Results & Attribution** - Training outputs.

### Phase 4: Advanced Features (Plans 11-14)
**Goal:** Support large models, checkpointing, optimization

12. **Plan 11: Weight Distribution** - Large model support.
13. **Plan 12: Checkpoint** - Save and resume.
14. **Plan 13: Profiling** - Performance optimization.
15. **Plan 14: Extensions** - Extensibility.

### Phase 5: Polish (Plans 15-16)
**Goal:** Production-ready open source project

16. **Plan 15: Integration Testing** - Comprehensive validation.
17. **Plan 16: Documentation** - API docs and guides.

---

## Implementation Notes

### Iterative Development

Each plan can be implemented incrementally:

1. **Local mode first** - Get APIs working with simulated distribution
2. **Local distributed mode** - Test real communication locally
3. **Sandbox mesh emulator (Docker)** - Validate real gRPC behavior and chaos scenarios in a controlled multi-node environment
4. **Production mode** - Full cloud integration

### Testing During Development

- Unit tests as you build each module
- Integration tests when connecting modules
- E2E tests with real models periodically

### Public API Stability

The following are user-facing APIs that should be stable:

- `ds.init()`
- `ds.ParallelConfig`
- `ds.nn.DistributedModel`
- `ds.optim.DistributedOptimizer`
- `ds.data.DataLoader`
- `ds.save_checkpoint()` / `ds.load_checkpoint()`
- `ds.query_mesh()` / `ds.check_availability()`

Internal APIs (in submodules like `graph`, `primitives`, `comm`) can evolve more freely.

---

## Open Source Checklist

Before public release, ensure:

- [ ] Apache 2.0 LICENSE file
- [ ] CONTRIBUTING.md with guidelines
- [ ] CODE_OF_CONDUCT.md
- [ ] README.md with quick start
- [ ] CHANGELOG.md with Keep a Changelog format
- [ ] GitHub issue templates
- [ ] GitHub PR template
- [ ] CI/CD pipeline (GitHub Actions)
- [ ] Documentation website live
- [ ] PyPI package published
- [ ] Examples runnable out of the box

---

## Questions to Resolve During Implementation

These design questions should be resolved as you implement:

1. **Exact error message format** - Decide on consistent error messaging style
2. **Logging framework** - Choose logging approach (structlog? standard logging?)
3. **Async vs sync APIs** - Decide which operations should be async
4. **Proto field numbering** - Establish convention for proto field IDs
5. **Version numbering** - Decide on semantic versioning policy
6. **Minimum Python version** - Python 3.10+ recommended for match statements

---

## Getting Started

To begin implementation:

1. Start with Plan 01: Foundation
2. Set up the project structure and tooling
3. Implement the core types
4. Add basic tests
5. Move to Plan 02 once foundation is solid

Each plan contains:
- **Objectives** - What we're trying to achieve
- **Deliverables** - Specific outputs
- **Design Considerations** - Important decisions
- **Dependencies** - What must come first
- **Testing Strategy** - How to validate
- **Success Criteria** - Definition of done

