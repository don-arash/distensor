# Plan 04: Mesh Discovery - Querying Available Compute

## Overview

Implement the mesh discovery module that allows users to query available compute resources, check if their parallelism budget is achievable, and estimate costs before committing to a training job. This is the user's window into what workers are available for their chosen parallelism configuration.

**Note:** Users provide their own sharding configuration (StageMapping, TensorParallelSpec). This module helps them understand if enough workers are available for their chosen DP/TP/PP configuration, not what configuration to choose.

---

## Objectives

1. Implement mesh querying APIs
2. Build model profiling for resource estimation
3. Create feasibility analysis for parallel configurations
4. Implement cost estimation
5. Cache mesh info appropriately

---

## Deliverables

### D4.1: Mesh Module Structure

```
distensor/
└── mesh/
    ├── __init__.py           # Public exports: query_mesh, check_availability, etc.
    ├── discovery.py          # Mesh querying
    ├── profiling.py          # Model profiling
    ├── feasibility.py        # Feasibility analysis
    ├── cost.py               # Cost estimation
    └── cache.py              # Mesh info caching
```

### D4.2: Mesh Discovery (`discovery.py`)

**Public API:**

```
ds.query_mesh(requirements: Optional[Requirements] = None) -> MeshInfo
```

**MeshInfo Dataclass:**
- `total_workers: int` - Total available workers
- `gpu_breakdown: Dict[str, int]` - GPU type → count
- `memory_breakdown: Dict[str, int]` - Memory tier → count
- `region_breakdown: Dict[str, int]` - Region → count
- `availability_windows: List[AvailabilityWindow]` - Predicted availability
- `queried_at: datetime` - When info was fetched

**AvailabilityWindow:**
- `start_time: datetime`
- `end_time: datetime`
- `expected_workers: int`
- `confidence: float` - 0-1 confidence in prediction

**Design Choice:**
- Non-blocking query that doesn't reserve resources
- Reflects current mesh state (may change by job submission)
- Filterable by requirements

**Caching Strategy:**
- Cache mesh info with configurable TTL (default 30s)
- Force refresh option: `query_mesh(force_refresh=True)`
- Cache invalidation on mode change

### D4.3: Model Profiling (`profiling.py`)

**Public API:**

```
ds.profile_model(model: nn.Module) -> ModelProfile
```

**ModelProfile Dataclass:**
- `total_params: int` - Total parameter count
- `trainable_params: int` - Trainable parameter count
- `param_memory_bytes: int` - Memory for parameters
- `estimated_activation_memory_bytes: int` - Per-sample activation memory
- `estimated_flops_per_sample: int` - FLOPs per forward pass
- `layer_breakdown: Dict[str, LayerProfile]` - Per-layer analysis
- `recommendations: List[str]` - Profiling recommendations

**LayerProfile:**
- `name: str`
- `type: str` (attention, mlp, embedding, etc.)
- `params: int`
- `memory_bytes: int`
- `estimated_flops: int`

**Profiling Methods:**
1. **Static Analysis:** Parameter counting, memory calculation
2. **FX Tracing:** For compute estimation (model must be traceable)

**Design Choice:**
- Profile works on CPU with meta tensors (no GPU required)
- Large models profiled from meta device structure
- Profile is deterministic for same model architecture
- Provides information for user to design sharding, not suggestions

### D4.4: Feasibility Analysis (`feasibility.py`)

**Purpose:** Check if user's chosen ParallelConfig can be satisfied by the mesh

**Public API:**

```
ds.analyze_config_feasibility(
    model_profile: ModelProfile,
    parallel_config: ParallelConfig,           # User's chosen config
    stage_mapping: StageMapping,               # User's sharding
) -> FeasibilityReport
```

**FeasibilityReport Dataclass:**
- `feasible: bool` - Can this config run with current mesh?
- `workers_required: int` - Total workers needed (DP × TP × PP)
- `workers_available: int` - Workers available in mesh
- `estimated_memory_per_stage: Dict[int, float]` - GB per PP stage
- `memory_fits: bool` - All stages fit in available GPU memory
- `estimated_throughput: float` - Samples/second estimate
- `estimated_cost_per_hour: float`
- `issues: List[str]` - Problems with config
- `warnings: List[str]` - Potential concerns

**Feasibility Checks:**
1. **Worker Availability:**
   - Required workers (DP × TP × PP) vs available workers
   - GPU type requirements met

2. **Memory Feasibility:**
   - Per-stage memory (from user's sharding) vs available GPU memory
   - Account for activations, gradients, optimizer state

3. **Network Feasibility:**
   - Enough low-latency connections for TP groups
   - Bandwidth estimation for DP all-reduce

**Design Choice:**
- User provides sharding; system checks if it's achievable
- Reports issues with specific stages/configs
- Doesn't suggest alternative configs (user decides)

### D4.5: Availability Check (`discovery.py`)

**Public API:**

```
ds.check_availability(parallel_config: ParallelConfig) -> Availability
```

**Availability Dataclass:**
- `feasible: bool` - Can this config run?
- `workers_available: int` - Current available workers
- `workers_required: int` - Workers needed for config
- `estimated_start_time: Optional[datetime]` - When job could start
- `estimated_wait_minutes: Optional[int]` - Queue wait time
- `issues: List[str]` - Why not feasible, or warnings

**Design Choice:**
- Real-time check (not cached)
- Provides actionable feedback on issues
- Doesn't reserve resources (that happens at job submission)

### D4.6: Cost Estimation (`cost.py`)

**Public API:**

```
ds.estimate_cost(
    model: Union[nn.Module, ModelProfile],
    parallel_config: ParallelConfig,
    num_steps: int,
    global_batch_size: Optional[int] = None,
) -> CostEstimate
```

**CostEstimate Dataclass:**
- `total_cost: float` - Total estimated cost
- `currency: str` - "USD"
- `duration: timedelta` - Estimated total duration
- `breakdown: CostBreakdown` - Detailed breakdown
- `confidence: float` - 0-1 confidence in estimate
- `assumptions: List[str]` - What assumptions were made

**CostBreakdown:**
- `compute_cost: float` - GPU-hours cost
- `network_cost: float` - Data transfer cost
- `storage_cost: float` - Checkpoint storage cost
- `overhead_cost: float` - Platform overhead

**Estimation Method:**
1. Calculate estimated time per step from model profile and config
2. Multiply by num_steps for total time
3. Apply per-GPU-hour pricing based on mesh
4. Add network and storage estimates
5. Include confidence interval based on estimation uncertainty

---

## Design Philosophy Alignment

| Principle | How This Plan Addresses It |
|-----------|---------------------------|
| **Mesh-Aware Configuration** | Query mesh before configuring - never blind configuration |
| **Technical User Assumption** | Detailed breakdown exposes all factors for expert users |
| **4D Parallelism First-Class** | Feasibility analysis considers all parallelism dimensions |

---

## Dependencies

- **External:** None (pure computation + gRPC calls)
- **Internal:**
  - Plan 01 (core/config for dataclasses)
  - Plan 03 (comm for gRPC client)

---

## Local Mode Behavior

**local / local_distributed:**
- Return simulated mesh info
- Profile model locally
- Feasibility always returns "feasible" (it's simulated)
- Cost returns $0

**local_workers:**
- Query actual local workers
- Real feasibility based on local resources
- Cost returns $0

**sandbox / production:**
- Full mesh queries to server
- Real cost estimates

---

## Error Handling

- `MeshError` for server communication failures
- Graceful degradation: if mesh unavailable, return cached info with warning
- Validation errors for invalid requirements

---

## Testing Strategy

1. **Unit Tests:**
   - Model profiling accuracy
   - Feasibility scoring logic
   - Cost calculation formulas

2. **Integration Tests:**
   - Mesh query with mock server
   - Cache behavior (TTL, invalidation)

3. **Accuracy Tests:**
   - Compare profile estimates to actual training metrics
   - Cost estimate accuracy tracking

---

## Sandbox Mesh Emulator Integration (Plan 03.5)

Add integration coverage that runs against the Docker sandbox (compose by default; swarm optional):

1. Bring up a sandbox with N workers and validate `query_mesh()` returns expected counts/breakdowns.
2. Validate caching behavior (TTL + invalidation) against a real endpoint.
3. Fault scenario: stop one worker container and verify the next mesh query reflects the membership change (or returns a clear warning + degraded result, depending on design).

---

## Open Source Considerations

- Document profiling heuristics for transparency
- Cost formula is open (users can verify)
- Mesh info structure is documented for custom dashboards
- Local mode provides useful development experience

---

## Success Criteria

1. `query_mesh()` returns accurate worker counts
2. `profile_model()` works on any PyTorch model
3. `query_feasible_configs()` returns valid, runnable configs
4. Cost estimates within 20% of actual (tracked over time)
5. Cache reduces server load appropriately

