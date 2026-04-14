Design Principles
=================

Core design decisions and trade-offs in disTensor.

Guiding Principles
------------------

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - Principle
     - Implementation
     - Benefit
   * - **Explicit 4D Parallelism**
     - ``ParallelConfig(data_parallel=4, tensor_parallel=2, pipeline_parallel=4, sequence_parallel=1)``
     - User controls all distribution axes
   * - **Driver-Mediated**
     - Data loading and orchestration in user process
     - Standard PyTorch workflow preserved
   * - **P2P Synchronization**
     - Workers sync directly for TP/DP/PP
     - Hub not on critical path
   * - **Immutable Plans**
     - ``ExecutionPlan`` compiled once, executed repeatedly
     - Predictable, debuggable execution
   * - **Fail-Fast Validation**
     - Pre-flight checks at startup
     - Catch errors before training
   * - **Testable Architecture**
     - Multiple execution modes (local → production)
     - CI/CD friendly development

Key Trade-offs
--------------

Driver-Mediated Pipeline Parallelism
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Decision**: The driver (Trainer) coordinates PP transfers rather than
workers communicating directly.

**Rationale**:

- Simplifies worker logic (workers are stateless executors)
- Easier debugging (driver sees all communication)
- Natural fit for step-by-step training control

**Trade-off**:

- Driver is latency-sensitive (must be close to workers)
- Additional round-trip for PP activation routing

**Mitigation**: Use co-located driver for latency-critical workloads.

P2P for TP/DP Sync
^^^^^^^^^^^^^^^^^^

**Decision**: Workers sync directly via P2P (port 50053) rather than
through the Hub.

**Rationale**:

- Removes Hub from critical path
- Lower latency for TP AllReduce (<1ms target)
- Bandwidth scales with worker count

**Trade-off**:

- Complex connection management
- Requires NAT traversal for heterogeneous networks

**Mitigation**: Robust connection pool with health checks.

Deferred DP Gradient Sync
^^^^^^^^^^^^^^^^^^^^^^^^^

**Decision**: Gradient sync only at ``optimizer.step()``, not per-layer.

**Rationale**:

- Fewer AllReduce operations
- Can bucket gradients for efficiency
- Matches PyTorch's gradient accumulation model

**Trade-off**:

- Higher memory (all gradients stored until sync)
- Can't overlap sync with backward for first implementation

**Mitigation**: Gradient bucketing, optional overlap mode.

Hub as Single Source of Truth
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Decision**: Hub owns worker state; Cloud reads from Hub.

**Rationale**:

- Clear ownership prevents state conflicts
- Training continues if Cloud API is down
- Simpler consistency model

**Trade-off**:

- Hub is a single point of failure
- Cloud has slightly stale data (read cache)

**Mitigation**: Hub HA with Redis replication, short cache TTL.

Serializable Loss Configuration
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Decision**: Loss configuration sent to workers via proto, not closures.

**Rationale**:

- Workers execute loss computation locally (efficient)
- No need to send labels back to driver
- Clean proto-based RPC interface

**Trade-off**:

- Custom losses must be registered with ``@register_loss``
- Can't use arbitrary closures

**Mitigation**: Rich built-in losses, simple registration API.

Architectural Invariants
------------------------

These invariants must be maintained for correctness:

1. **Loss at Last Stage**: Loss is always computed at the last PP stage,
   replicated across TP ranks.

2. **Gradient Scaling**: Gradients are always scaled by ``1/dp_degree``
   after AllReduce, before optimizer step.

3. **TP Shape Matching**: All TP ranks must have identical tensor shapes
   at sync points.

4. **Topology Immutability**: Once a job starts, topology assignment is
   fixed until completion or failure.

5. **Checkpoint Atomicity**: Checkpoints are all-or-nothing; no partial
   checkpoints exist.

See Also
--------

- :doc:`overview` - System architecture
- :doc:`/architecture/optimization/opportunities` - Future optimizations
