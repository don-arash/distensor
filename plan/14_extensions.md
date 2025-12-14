# Plan 14: Extensions - Custom Collective Algorithms

## Overview

Implement the extension system that allows users and the community to contribute custom collective algorithms. This enables innovation in distributed communication patterns while maintaining system stability.

**Note:** Since users provide their own sharding configuration (see Plan 06), custom partitioners are not needed. This plan focuses solely on custom collective operations.

---

## Objectives

1. Create registration decorators for custom collectives
2. Define clear extension interfaces
3. Handle extension deployment to workers
4. Enable community contributions

---

## Deliverables

### D14.1: Extensions Module Structure

```
distensor/
└── extensions/
    ├── __init__.py           # Public exports: register_collective
    ├── collective.py         # Custom collective base and registration
    └── packaging.py          # Extension packaging for workers
```

### D14.2: Custom Collectives

**Registration:**
```
@ds.register_collective("my_allreduce")
class MyAllReduce(ds.primitives.AllReduceOp):
    def execute(self, tensor, participants, topology):
        ...
    
    def estimate_time(self, tensor_size, participants, topology):
        ...
```

**Usage:**
```
parallel = ds.ParallelConfig(
    ...,
    allreduce_op="my_allreduce",
)
```

### D14.3: Extension Interface Requirements

**Collective Requirements:**
- Extend `CollectiveOp` base class
- Implement `execute()` and `estimate_time()`
- Handle all dtypes and shapes
- Be deterministic for reproducibility

**Built-in Collectives (for reference):**
- `ring` - Ring AllReduce (default)
- `tree` - Tree AllReduce
- `hierarchical` - Hierarchical AllReduce

### D14.4: Deployment to Workers

**Packaging:**
- Extensions packaged as Python wheels
- Specified in `JobConfig.packages`
- Workers install before job execution

```
job_config = ds.JobConfig(
    packages=["my-collective-package==1.0.0"],
)
```

**Security:**
- Extensions run in worker sandbox
- Only registered collective interfaces callable
- No arbitrary code execution

---

## Design Philosophy Alignment

| Principle | How This Plan Addresses It |
|-----------|---------------------------|
| **Open Source** | Enable community innovation in collectives |
| **Technical User Assumption** | Custom algorithms for network experts |

---

## Dependencies

- **Internal:**
  - Plan 07 (primitives base classes)

---

## Use Cases for Custom Collectives

1. **Novel Algorithms:** Research into new all-reduce variants
2. **Hardware-Specific:** Optimized for specific network hardware
3. **Compression:** Custom gradient compression schemes
4. **Topology-Aware:** Algorithms for specific network topologies

---

## Testing Strategy

1. **Unit Tests:**
   - Registration mechanism
   - Interface validation

2. **Integration Tests:**
   - Custom collective execution
   - Deployment to workers

---

## Sandbox Mesh Emulator Integration (Plan 03.5)

Add integration coverage that runs against the Docker sandbox (compose by default; swarm optional):

1. Package a tiny example extension as a wheel and validate it can be installed into sandbox workers as part of a job setup flow.
2. Execute the custom collective in the sandbox and validate it is selected and runs end-to-end over real gRPC/P2P.

---

## Success Criteria

1. Custom collectives can be registered and used
2. Extensions deploy correctly to workers
3. Clear documentation for contributors
4. Built-in collectives serve as reference implementations
