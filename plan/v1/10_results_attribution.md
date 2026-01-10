# Plan 10: Results & Attribution - Training Step Outputs

## Overview

Implement the result types that encapsulate training step outputs, including loss values, gradient norms, timing, and attribution information. Attribution is critical for debugging distributed training - every result traces back to which workers, stages, and data produced it.

---

## Objectives

1. Implement LossResult with aggregated training metrics
2. Build Attribution for provenance tracking
3. Create Diagnostics for deep debugging
4. Support fail-fast on bad values (NaN/Inf)

---

## Deliverables

### D10.1: Results Module Structure

```
distensor/
└── results/
    ├── __init__.py           # Public exports
    ├── loss_result.py        # LossResult class
    ├── attribution.py        # Attribution tracking
    ├── timing.py             # Timing breakdown
    └── diagnostics.py        # Deep debugging utilities
```

### D10.2: LossResult (`loss_result.py`)

**LossResult Dataclass:**

```
LossResult:
    loss: float                        # Aggregated scalar loss
    gradient_norm: float               # Global gradient norm (pre-clip)
    micro_batch_losses: List[float]    # Per micro-batch losses
    attribution: Attribution           # Provenance information
    timing: Timing                     # Execution timing
    step: int                          # Training step number
    
    # Methods
    raise_if_bad() -> None             # Raise on NaN/Inf
    is_valid() -> bool                 # Check for bad values
    to_dict() -> Dict                  # Dictionary representation
```

**Aggregation:**
- `loss` is mean of micro-batch losses across all DP replicas
- `gradient_norm` computed across all parameters, all workers
- `micro_batch_losses` preserved for debugging

**Fail-Fast:**
```
result.raise_if_bad()
# Raises TrainingError if:
# - loss is NaN or Inf
# - gradient_norm is NaN or Inf
# - any micro_batch_loss is NaN or Inf
```

### D10.3: Attribution (`attribution.py`)

**Attribution Dataclass:**

```
Attribution:
    dp_replicas_used: List[int]                    # Which DP replicas
    workers_by_stage: Dict[int, List[str]]         # Stage → worker IDs
    stage_forward_times_ms: Dict[int, float]       # Forward time per stage
    stage_backward_times_ms: Dict[int, float]      # Backward time per stage
    micro_batch_workers: List[Dict[int, str]]      # Per micro-batch attribution
    
    # Methods
    get_bottleneck_stage() -> int                  # Slowest stage
    get_all_workers() -> Set[str]                  # All participating workers
    get_stage_balance() -> float                   # Balance score 0-1
    get_slowest_worker() -> str                    # Single slowest worker
    get_worker_times() -> Dict[str, float]         # Time per worker
```

**Purpose:**
- Debug slow training steps
- Identify problematic workers
- Track data provenance for reproducibility

**Design Choice:**
- Attribution is always collected (lightweight)
- Essential for debugging distributed issues
- Enables "blame" analysis for bad results

### D10.4: Timing (`timing.py`)

**Timing Dataclass:**

```
Timing:
    total_ms: float                    # Total step time
    forward_ms: float                  # Forward pass total
    backward_ms: float                 # Backward pass total
    communication_ms: float            # AllReduce + P2P
    data_loading_ms: float             # Batch streaming
    pipeline_bubble_ms: float          # PP bubble overhead
    
    # Per-stage breakdown
    stage_times: Dict[int, StageTiming]
    
    # Methods
    get_utilization() -> float         # Compute / total ratio
    get_breakdown() -> Dict[str, float] # Percentage breakdown
```

**StageTiming:**
```
StageTiming:
    forward_ms: float
    backward_ms: float
    waiting_ms: float                  # Time waiting for other stages
```

### D10.5: Diagnostics (`diagnostics.py`)

**Purpose:** Deep debugging information (expensive, opt-in)

**Request Diagnostics:**
```
result = model.forward_backward(batch)
diag = result.get_diagnostics(
    include_gradient_histograms=True,
    include_activation_stats=True,
    include_weight_stats=True,
)
```

**Diagnostics Dataclass:**

```
Diagnostics:
    gradient_histograms: Dict[str, Histogram]      # Per-layer gradients
    activation_stats: Dict[str, TensorStats]       # Per-layer activations
    weight_stats: Dict[str, TensorStats]           # Per-layer weights
    memory_snapshot: MemorySnapshot                # GPU memory state
    
    # Methods
    save(path: str) -> None            # Save to disk
    load(path: str) -> Diagnostics     # Load from disk
    summary() -> str                   # Text summary
```

**TensorStats:**
```
TensorStats:
    mean: float
    std: float
    min: float
    max: float
    num_zeros: int
    num_nan: int
    num_inf: int
```

**Design Choice:**
- Diagnostics are expensive (require worker communication)
- Only requested when debugging
- Can be saved for offline analysis

---

## Design Philosophy Alignment

| Principle | How This Plan Addresses It |
|-----------|---------------------------|
| **Loss Attribution** | Every result traces to workers, stages, data |
| **Technical User Assumption** | Detailed breakdown for expert debugging |
| **User Owns Training Loop** | Results fit standard logging patterns |

---

## Dependencies

- **External:** None (pure Python)
- **Internal:**
  - Plan 02 (proto for wire format)
  - Plan 03 (comm for diagnostics requests)

---

## Testing Strategy

1. **Unit Tests:**
   - LossResult aggregation
   - Attribution bottleneck detection
   - Timing calculations

2. **Integration Tests:**
   - Diagnostics collection from workers
   - Save/load round-trip

---

## Sandbox Mesh Emulator Integration (Plan 03.5)

Add integration coverage that runs against the Docker sandbox (compose by default; swarm optional):

1. Execute a minimal distributed step (or simulated worker response path) and validate attribution contains real worker IDs/stage mappings.
2. Request diagnostics over real gRPC from sandbox workers and validate response size/timeouts under network shaping.

---

## Success Criteria

1. LossResult contains all needed training metrics
2. Attribution identifies bottlenecks correctly
3. raise_if_bad() catches all problematic values
4. Diagnostics provides actionable debugging info

