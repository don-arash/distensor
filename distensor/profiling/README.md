# Profiling Module

The `distensor.profiling` module provides training profiling that measures actual performance before full training runs. This allows users to identify bottlenecks, validate configurations, and receive actionable recommendations for optimization.

## Design Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                       PROFILING FLOW                                     │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌──────────────────┐     ┌────────────────────┐                        │
│  │ profile_training │────▶│  _ProfileRunner    │                        │
│  │   (entry point)  │     │   (execution)      │                        │
│  └──────────────────┘     └─────────┬──────────┘                        │
│                                     │                                    │
│          ┌──────────────────────────┼──────────────────────────┐        │
│          ▼                          ▼                          ▼        │
│   Run Warmup Steps          Collect Metrics            Sample Memory    │
│   (excluded)                (timing, throughput)       (per step)       │
│                                     │                                    │
│                                     ▼                                    │
│                           ┌─────────────────────┐                       │
│                           │ analyze_bottleneck  │                       │
│                           └─────────┬───────────┘                       │
│                                     │                                    │
│                                     ▼                                    │
│                           ┌─────────────────────┐                       │
│                           │generate_recommend.  │                       │
│                           └─────────┬───────────┘                       │
│                                     │                                    │
│                                     ▼                                    │
│                           ┌─────────────────────┐                       │
│                           │   ProfileResult     │                       │
│                           │  (final output)     │                       │
│                           └─────────────────────┘                       │
└─────────────────────────────────────────────────────────────────────────┘
```

## Quick Start

```python
from distensor.profiling import profile_training

# Run profiling
result = profile_training(
    model=dist_model,
    parallel_config=config,
    data_loader=loader,
    num_steps=10,
)

# View summary
print(result.summary())

# Check bottleneck
print(f"Bottleneck: {result.bottleneck}")
print(f"Details: {result.bottleneck_details}")

# Apply automatic recommendations
optimized_model = result.apply_recommendations(dist_model)
```

## Core Components

### 1. profile_training

Main entry point for profiling:

```python
from distensor.profiling import profile_training

result = profile_training(
    model=dist_model,              # DistributedModel to profile
    parallel_config=config,        # ParallelConfig (optional, uses model's)
    data_loader=loader,            # DataLoader (optional, generates synthetic)
    num_steps=10,                  # Number of profiling steps
    warmup_steps=2,                # Steps to exclude from metrics
    gpu_memory_capacity_gb=80.0,   # GPU memory for analysis
)
```

### 2. ProfileResult

Contains all profiling output:

```python
@dataclass
class ProfileResult:
    # Performance metrics
    actual_throughput: float              # Samples/sec
    actual_memory_per_worker: dict[str, float]  # GB per worker
    actual_time_per_step_ms: float
    
    # Bottleneck analysis
    bottleneck: str                       # "compute", "memory", "network", "pipeline"
    bottleneck_details: str               # Explanation
    
    # Utilization breakdown
    stage_utilization: dict[int, float]   # Per-stage compute utilization
    communication_overhead: float          # Fraction in communication
    pipeline_bubble: float                 # Fraction in bubble
    
    # Issues and fixes
    warnings: list[str]
    recommendations: list[Recommendation]
    
    # Methods
    def apply_recommendations(self, model) -> DistributedModel: ...
    def summary(self) -> str: ...
    def to_dict(self) -> dict: ...
```

### 3. Bottleneck Types

| Type | Detection | Typical Cause |
|------|-----------|---------------|
| `compute` | High GPU utilization, low comm time | Model complexity |
| `memory` | Near capacity (>85%) | Large model/batch |
| `network` | High comm fraction (>30%) | DP/TP overhead |
| `pipeline` | Large bubble (>20%) | Stage imbalance |

### 4. Recommendations

```python
@dataclass
class Recommendation:
    type: RecommendationType         # rebalance, config_change, sharding, etc.
    description: str                 # Human-readable action
    expected_improvement: str        # Expected benefit
    automatic: bool                  # Can be auto-applied
    priority: int                    # 1=highest, 5=lowest
    
    def apply(self, model) -> DistributedModel: ...
```

**Example Recommendations:**

- "Critical: Memory near capacity. Reduce micro_batch_size immediately."
- "Increase tensor_parallel from 2 to 4. (Reduce per-worker memory by ~50%)"
- "Enable activation checkpointing to reduce memory footprint."
- "Stage 2 is overloaded. Consider moving layers to adjacent stages."

## Usage Examples

### Basic Profiling

```python
from distensor.profiling import profile_training

result = profile_training(model, num_steps=10)
print(result.summary())
```

### Detailed Analysis

```python
# Access raw metrics
print(f"Throughput: {result.actual_throughput:.2f} samples/sec")
print(f"Step time: {result.actual_time_per_step_ms:.2f} ms")

# Memory per worker
for worker, mem in result.actual_memory_per_worker.items():
    print(f"  {worker}: {mem:.2f} GB")

# Stage utilization
for stage, util in result.stage_utilization.items():
    print(f"Stage {stage}: {util:.1%}")

# Overhead breakdown
print(f"Communication: {result.communication_overhead:.1%}")
print(f"Pipeline bubble: {result.pipeline_bubble:.1%}")
```

### Apply Recommendations

```python
# View recommendations
for rec in result.recommendations:
    tag = "[auto]" if rec.automatic else "[manual]"
    print(f"{tag} {rec.description}")
    print(f"  Expected: {rec.expected_improvement}")

# Apply automatic recommendations
optimized = result.apply_recommendations(model)

# Or apply individually
for rec in result.recommendations:
    if rec.automatic and rec.priority <= 2:
        model = rec.apply(model)
```

### With Custom Data

```python
from distensor.data import DataLoader, FileSource

source = FileSource("/path/to/data")
loader = DataLoader(
    source=source,
    global_batch_size=256,
    micro_batch_size=32,
)

result = profile_training(
    model=dist_model,
    data_loader=loader,
    num_steps=20,
    warmup_steps=5,
)
```

## Bottleneck Detection

The profiler uses multiple signals to classify bottlenecks:

```
┌────────────────────────────────────────────────────────────────────┐
│                    BOTTLENECK DECISION TREE                         │
├────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Memory > 85% capacity?                                             │
│    ├─ YES → MEMORY bound                                            │
│    └─ NO ↓                                                          │
│                                                                     │
│  Communication > 30% of time?                                       │
│    ├─ YES → NETWORK bound                                           │
│    └─ NO ↓                                                          │
│                                                                     │
│  Pipeline bubble > 20%?                                             │
│    ├─ YES → PIPELINE bound                                          │
│    └─ NO ↓                                                          │
│                                                                     │
│  GPU utilization > 70%?                                             │
│    ├─ YES → COMPUTE bound                                           │
│    └─ NO → UNKNOWN (may be data loading)                            │
│                                                                     │
└────────────────────────────────────────────────────────────────────┘
```

## Testing

```bash
# Unit tests
uv run python -m pytest tests/profiling/ -v

# With actual model
uv run python -c "
from distensor.profiling import profile_training
from distensor.nn import DistributedModel
# ... setup model ...
result = profile_training(model, num_steps=5)
print(result.summary())
"
```

## File Reference

| Component | File | Key Exports |
|-----------|------|-------------|
| Public API | `__init__.py` | `profile_training` |
| Runner | `runner.py` | `profile_training`, `_ProfileRunner` |
| Results | `results.py` | `ProfileResult`, `StepTiming` |
| Bottleneck | `bottleneck.py` | `analyze_bottleneck`, `BottleneckType` |
| Recommendations | `recommendations.py` | `Recommendation`, `generate_recommendations` |

