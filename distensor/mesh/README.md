# Mesh Discovery Module

Query available compute resources, profile models, check feasibility, and estimate costs before committing to a training job.

## Quick Start

```python
import distensor as ds

ds.init(mode="sandbox", api_key="...")

# Query mesh state
mesh = ds.query_mesh()
print(f"Available workers: {mesh.available_workers}")
print(f"GPU breakdown: {mesh.gpu_breakdown}")

# Profile a model
profile = ds.profile_model(model)
print(f"Total params: {profile.total_params:,}")
print(f"Memory: {profile.param_memory_bytes / 1e9:.2f} GB")

# Check if a config is achievable
config = ds.ParallelConfig(data_parallel=4, pipeline_parallel=2)
avail = ds.check_availability(config)
print(f"Feasible: {avail.feasible}")

# Analyze feasibility with model profile
report = ds.analyze_config_feasibility(profile, config)
print(f"Workers required: {report.workers_required}")
print(f"Issues: {report.issues}")

# Estimate cost
estimate = ds.estimate_cost(profile, config, num_steps=10000)
print(f"Estimated cost: ${estimate.total_cost:.2f}")
```

## API Reference

### Discovery Functions

| Function | Description |
|----------|-------------|
| `query_mesh(requirements=None, force_refresh=False)` | Query current mesh state |
| `check_availability(parallel_config, requirements=None)` | Real-time availability check |

### Profiling Functions

| Function | Description |
|----------|-------------|
| `profile_model(model)` | Profile a PyTorch model |
| `estimate_training_memory(profile, batch_size, optimizer)` | Estimate training memory |

### Analysis Functions

| Function | Description |
|----------|-------------|
| `analyze_config_feasibility(profile, config, stage_mapping=None)` | Check if config is feasible |
| `estimate_cost(model, config, num_steps, global_batch_size=None)` | Estimate training cost |

## Types

All types include `to_dict()` for JSON serialization (UI forwarding):

```python
mesh = ds.query_mesh()
json_data = mesh.to_dict()  # Ready for API response
```

| Type | Description |
|------|-------------|
| `MeshInfo` | Mesh state (workers, GPU breakdown, regions) |
| `ModelProfile` | Model analysis (params, memory, FLOPs) |
| `LayerProfile` | Per-layer analysis |
| `Availability` | Availability check result |
| `FeasibilityReport` | Detailed feasibility analysis |
| `CostEstimate` | Cost estimate with breakdown |
| `CostBreakdown` | Compute/network/storage costs |
| `AvailabilityWindow` | Predicted availability window |

## Mode Behavior

| Mode | Behavior |
|------|----------|
| `LOCAL`, `LOCAL_DISTRIBUTED` | Simulated mesh (8 workers), $0 cost |
| `LOCAL_WORKERS` | Queries actual local workers |
| `SANDBOX` | Queries sandbox coordinator at `localhost:50051` |
| `PRODUCTION` | Queries production API |

## Design Choices

### Client-Side Profiling vs. Server-Side Discovery
The module splits responsibilities between the client and server:
- **Model Profiling**: Performed locally on the client. This avoids sending large model definitions over the wire. It uses static analysis of `torch.nn.Module` to estimate parameters and FLOPs without executing the model.
- **Resource Discovery**: Queries the central coordinator. The client is stateless regarding the physical infrastructure.

### Shared Estimation Logic
Low-level estimation helpers (dtype bytes, linear FLOPs, attention FLOPs) are defined in `distensor.graph.estimator` and imported here. This ensures consistency between:
- **Mesh profiling**: Quick static analysis for feasibility checks
- **Graph analysis**: Precise node-by-node analysis for execution planning

When adding support for new layer types, update `distensor.graph.estimator` only.

### Heuristic Estimation
Resource estimation relies on fast heuristics rather than simulation:
- **Memory**: Estimates parameters + gradients + optimizer state + activations (rough 2x multiplier).
- **FLOPs**: Counts based on layer types (Linear, Conv, Attention) with standard formulas from `graph.estimator`.
- **Cost**: Uses a lookup table for GPU hourly rates combined with estimated throughput.

### Immutable Data Structures
All core types (`MeshInfo`, `ModelProfile`, etc.) are frozen dataclasses. This ensures that once a snapshot of the mesh or model is taken, it remains consistent during the analysis phase.

### Caching Strategy
To prevent overwhelming the coordinator with discovery requests, `MeshInfo` is cached locally with a short TTL (default 30s). Critical checks like `check_availability` bypass the cache to ensure real-time accuracy for job scheduling.

## Implications in Production

### Network Dependency
In `SANDBOX` and `PRODUCTION` modes, this module introduces a dependency on the `coordinator` service. Network latency or failures will impact the CLI's ability to plan jobs, though it won't stop a running job.

### Estimation Accuracy
The heuristic nature of profiling means estimates are approximations:
- **Memory Fragmentation**: Actual GPU memory usage may be higher due to fragmentation, which heuristics miss.
- **Throughput**: FLOP-based throughput estimates do not account for hardware utilization efficiency (MFU), memory bandwidth bottlenecks, or communication overhead accurately.
- **Production Usage**: Always treat `analyze_config_feasibility` as a "soft" check. A "feasible" result does not guarantee execution success if estimates are tight against hardware limits.

### Cost vs. Reality
Cost estimates are projections based on ideal runtimes. Failures, restarts, and stragglers can increase actual costs significantly.

## Downstream Usage

This module serves as the "Sensing" and "Planning" layer for the rest of the system:

1.  **User Interface / CLI**:
    - Consumes `to_dict()` outputs to display dashboards, cost calculators, and resource graphs.
2.  **Auto-Planner (Future)**:
    - Will use `FeasibilityReport` to automatically search for the optimal `ParallelConfig` (DP/TP/PP values) that fits within the available mesh and minimizes cost/time.
3.  **Graph Analyzer (`distensor.graph`)**:
    - The `distensor.graph` module uses memory estimates to validate if specific graph partitions can fit on assigned devices.
4.  **Protobuf Conversion**:
    - `distensor.comm.converters` relies heavily on `distensor.mesh.types` to marshal data between the Python SDK and the gRPC backend.
