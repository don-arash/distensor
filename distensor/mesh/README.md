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

## Caching

Mesh info is cached with 30-second TTL:

```python
mesh1 = ds.query_mesh()       # Queries server
mesh2 = ds.query_mesh()       # Returns cached
mesh3 = ds.query_mesh(force_refresh=True)  # Queries server again
```

## Module Structure

```
distensor/mesh/
├── __init__.py      # Public exports
├── types.py         # Domain dataclasses
├── discovery.py     # query_mesh, check_availability
├── profiling.py     # profile_model
├── feasibility.py   # analyze_config_feasibility
├── cost.py          # estimate_cost
└── cache.py         # TTL-based caching
```

## Integration with Sandbox

When running with the Docker sandbox, mesh discovery queries the real coordinator:

```bash
# Start sandbox
make sandbox-up

# Run integration tests
SANDBOX_RUNNING=1 make sandbox-test
```

See `tests/sandbox/test_mesh_integration.py` for integration test examples.

