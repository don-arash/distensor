# Plan 13: Training Profiling - Performance Analysis

## Overview

Implement training profiling that measures actual performance before full training runs. This allows users to identify bottlenecks, validate configurations, and receive actionable recommendations for optimization.

---

## Objectives

1. Run short profiling passes on real infrastructure
2. Measure throughput, memory, and timing accurately
3. Identify bottlenecks (compute, memory, network)
4. Generate actionable recommendations
5. Enable applying recommendations automatically

---

## Deliverables

### D13.1: Profiling Module Structure

```
distensor/
└── profiling/
    ├── __init__.py           # Public exports: profile_training
    ├── runner.py             # Profiling run execution
    ├── results.py            # ProfileResult dataclass
    ├── bottleneck.py         # Bottleneck analysis
    └── recommendations.py    # Recommendation generation
```

### D13.2: Public API

**Profile Training:**
```
profile = ds.profile_training(
    model: DistributedModel,
    parallel_config: ParallelConfig,
    data_loader: DataLoader,
    num_steps: int = 10,
) -> ProfileResult
```

### D13.3: ProfileResult

```
ProfileResult:
    actual_throughput: float           # Samples/sec or tokens/sec
    actual_memory_per_worker: Dict[str, float]  # GB per worker
    actual_time_per_step_ms: float
    
    bottleneck: str                    # "compute", "memory", "network", "pipeline"
    bottleneck_details: str            # Specific explanation
    
    stage_utilization: Dict[int, float]  # Compute utilization per stage
    communication_overhead: float        # Fraction spent communicating
    pipeline_bubble: float               # Fraction in bubble
    
    warnings: List[str]
    recommendations: List[Recommendation]
    
    # Methods
    apply_recommendations(model) -> DistributedModel
    summary() -> str
```

### D13.4: Bottleneck Analysis

**Detection:**
- **Compute bound:** High GPU utilization, low comm time
- **Memory bound:** Near capacity, potential OOM
- **Network bound:** High comm time relative to compute
- **Pipeline bound:** Large bubble fraction

### D13.5: Recommendations

```
Recommendation:
    type: str                          # "rebalance", "config_change", "sharding"
    description: str
    expected_improvement: str
    automatic: bool                    # Can be auto-applied
    
    apply(model, config) -> Tuple[Model, Config]
```

**Example Recommendations:**
- "Move lm_head to separate stage (reduce Stage 3 memory by 2GB)"
- "Increase TP to 4 for better memory distribution"
- "Reduce micro_batch_size to avoid OOM"

---

## Dependencies

- **Internal:**
  - Plan 06 (model)
  - Plan 09 (data loader)
  - Plan 10 (results/timing)

---

## Success Criteria

1. Profile completes in reasonable time (< 5 min)
2. Measurements are accurate (within 10%)
3. Bottleneck detection is correct
4. Recommendations are actionable

---

## Sandbox Mesh Emulator Integration (Plan 03.5)

Profiling should run on real infrastructure characteristics; add sandbox-backed coverage (compose by default; swarm optional):

1. Run short profiling passes with network shaping enabled and validate the profiler classifies bottlenecks (“network” vs “compute”) appropriately.
2. Validate reported timing breakdowns correlate with induced latency/bandwidth limits (sanity checks, not perfect equality).

