# disTensor Hub

The Hub is the central orchestration layer for distributed training in disTensor. It serves as the control plane, managing node registration, job lifecycle, topology assignment, and coordinating communication with compute nodes.

## Design Philosophy

The Hub is designed as a **lightweight, centralized control plane**.

*   **Centralized Orchestration:** A single source of truth for the state of the mesh (nodes, jobs, topology). This simplifies consistency and coordination logic compared to fully peer-to-peer discovery for control operations.
*   **Pluggable Storage:** The Hub supports two storage modes:
    - **In-Memory** (default): Fast, ephemeral state for development/testing
    - **Hybrid Redis + Postgres**: Production-grade persistence for millions of workers
*   **gRPC Communication:** Uses gRPC for reliable, typed communication with workers.
*   **Service-Oriented:** Functionality is split into distinct gRPC services (`MeshService`, `JobService`, `TrainingService`, `SyncService`) backed by isolated internal registries.

## Overview

The Hub provides:
- **Node Management**: Tracks connected compute nodes, their health (via heartbeats), and capabilities (GPU type, memory).
- **Job Management**: Handles job submission, status tracking, and lifecycle updates.
- **Topology Assignment**: Intelligently assigns nodes to 4D parallelism positions (DP/TP/PP/SP) based on job requirements and node availability.
- **Node Communication**: Maintains persistent gRPC connections to worker nodes via `ClientManager` for control instructions.

## Quick Start

```python
from distensor.hub import Hub, HubConfig

# Create and start the hub
hub = Hub(HubConfig(port=50051, auth_required=False))
hub.start()
hub.wait_for_termination()
```

## Configuration

### HubConfig

```python
from distensor.hub import HubConfig, TLSConfig
from pathlib import Path

config = HubConfig(
    port=50051,                      # gRPC port
    host="0.0.0.0",                  # Bind address
    max_workers=10,                  # Thread pool size
    auth_required=True,              # Require API key auth
    node_timeout_seconds=30.0,       # Stale node timeout
    heartbeat_interval_seconds=10.0, # Expected heartbeat frequency
    tls_config=None,                 # TLS configuration (see below)
    # Production storage (enables HybridNodeRegistry)
    database_url=None,               # PostgreSQL URL (or set DATABASE_URL env)
    redis_url=None,                  # Redis URL (or set REDIS_URL env)
)
```

### Storage Modes

The Hub automatically selects the appropriate node registry based on configuration:

| Mode | When | Registry | Use Case |
|------|------|----------|----------|
| **In-Memory** | `database_url=None` | `NodeRegistry` | Development, testing |
| **Hybrid** | Both URLs set | `HybridNodeRegistry` | Production (millions of workers) |

**Hybrid Mode** splits data across Redis and Postgres:

```
┌─────────────────────────────────────────────────────────────────┐
│                   HYBRID NODE REGISTRY                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   REDIS (O(1) lookups for millions of workers)                  │
│   ────────────────────────────────────────────                  │
│   worker:{node_id}       → Hash: endpoint, status, heartbeat    │
│   workers:active         → Set: all active node_ids             │
│   workers:by_region:{r}  → Set: node_ids in region              │
│   workers:by_status:{s}  → Set: node_ids by status              │
│   heartbeat:{node_id}    → Key with TTL (auto-expiry)           │
│                                                                  │
│   POSTGRES (durable records)                                    │
│   ──────────────────────                                        │
│   workers table → provider_id, capabilities, trust_score        │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

```python
# Production configuration
config = HubConfig(
    port=50051,
    database_url="postgresql://user:pass@localhost:5432/distensor",
    redis_url="redis://localhost:6379/0",
)
```

### TLS Configuration

```python
from distensor.hub import HubConfig, TLSConfig
from pathlib import Path

tls = TLSConfig(
    private_key_path=Path("/path/to/key.pem"),
    certificate_chain_path=Path("/path/to/cert.pem"),
    root_certs_path=Path("/path/to/ca.pem"),  # For mutual TLS
)

hub = Hub(HubConfig(port=50051, tls_config=tls))
```

## Registries

### NodeRegistry

Tracks compute nodes in the mesh. Used by `MeshService` and for scheduling.

```python
from distensor.hub import Hub, HubConfig, NodeInfo

hub = Hub(HubConfig(port=50051, auth_required=False))

# Register a node
hub.register_node(NodeInfo(
    node_id="worker-1",
    endpoint="192.168.1.10:50060",
    gpu_type="A100",
    gpu_memory_gb=80.0,
    compute_backend="cuda",
    region="us-east",
    status="idle"
))

# Query nodes
all_nodes = hub.node_registry.get_all()
available = hub.node_registry.get_available()
```

### JobRegistry

Manages training job lifecycle. Used by `JobService` and `TrainingService`.

```python
from distensor.hub.registry.jobs import JobState

# Create a job
job_id = hub.job_registry.create(
    user_id="user123",
    total_steps=10000,
    parallel_config={"dp": 2, "tp": 1, "pp": 2},
)

# Update job state
hub.job_registry.update_state(job_id, JobState.RUNNING)
hub.job_registry.update_progress(job_id, current_step=500)
```

### TopologyRegistry

Assigns nodes to 4D parallelism positions. Critical for establishing the distributed communication ring.

```python
# Assign 4 nodes to a 2x1x2 topology (DP=2, TP=1, PP=2)
assignment = hub.topology_registry.assign(
    job_id="job-123",
    node_ids=["n1", "n2", "n3", "n4"],
    dp_degree=2,
    tp_degree=1,
    pp_degree=2,
)

# Query topology
# Used by Trainers to know their peers
tp_group = assignment.get_tp_group(dp_rank=0, pp_stage=0)
position = hub.topology_registry.get_node_position("job-123", "n1")
```

## Production Deployment

### Using HybridNodeRegistry (Recommended)

For production deployments with millions of workers, use the hybrid storage mode:

```bash
# Via environment variables
export DATABASE_URL=postgresql://user:pass@localhost:5432/distensor
export REDIS_URL=redis://localhost:6379/0
python -m distensor.hub

# Or via CLI arguments
python -m distensor.hub \
    --database-url postgresql://user:pass@localhost:5432/distensor \
    --redis-url redis://localhost:6379/0
```

This provides:
- **O(1) worker lookups** via Redis for real-time operations
- **Durable state** via Postgres for provider relationships and trust scores
- **Automatic TTL-based cleanup** for stale workers
- **Index sets** for fast filtering by region/backend/status

### Production Considerations

1.  **Persistence & State Recovery**:
    *   **In-Memory Mode:** All state is ephemeral. Hub restart loses all worker registrations.
    *   **Hybrid Mode:** Worker state persists across Hub restarts. Workers auto-reconnect and state is recovered from Redis/Postgres.

2.  **Single Point of Failure (SPOF)**:
    *   The Hub is a singleton in the current architecture. If it goes down, new jobs cannot be scheduled.
    *   **Mitigation:** Run the Hub in a high-availability environment with auto-restart capabilities. Redis provides fast recovery of worker state.

3.  **Security**:
    *   Use `TLSConfig` for all production deployments to encrypt control plane traffic.
    *   Enable `auth_required=True` to prevent unauthorized nodes from joining the mesh.
    *   Use `enforce_version_match=True` to ensure all workers run compatible versions.

4.  **Scalability**:
    *   The Hub handles control plane traffic (heartbeats, metadata), not heavy tensor data.
    *   **In-Memory Mode:** Suitable for hundreds of nodes.
    *   **Hybrid Mode:** Scales to millions of workers with O(1) Redis lookups.

## Downstream Usage

The Hub is consumed by various parts of the `distensor` ecosystem:

*   **`distensor.training.Trainer`**:
    *   Queries the Hub to discover its assigned `NodePosition` (rank) within the topology.
    *   Retrieves the list of peers for its communication groups (TP, PP, DP) from the `TopologyAssignment`.
    *   Reports progress and metrics back to the Hub.
*   **`distensor.training.compiler` / `distensor.training.scheduler`**:
    *   Relies on `TopologyAssignment` to partition graphs and schedule operations across the mesh.
*   **`distensor.comm`**:
    *   `ClientManager` (used by the Hub) is the reciprocal of the server-side logic in nodes.
*   **Sandbox & Orchestration** (`sandbox/orchestrator.py`):
    *   Used for **Pre-flight Mesh Analysis** and **Cost Estimation**.
    *   Used to fetch aggregated **Sync Events** for observability traces.
*   **`distensor-cli` / SDK**:
    *   Users interact with the Hub via the SDK to submit jobs and check status.

## gRPC Services

| Service | Description |
|---------|-------------|
| `MeshService` | Query mesh info, check availability, node heartbeat. |
| `JobService` | Submit, cancel, and query jobs. |
| `TrainingService` | Orchestrate training steps (mostly used by Coordinator-driven training). |
| `CheckpointService` | Coordinate saving/loading distributed checkpoints. |
| `SyncService` | Distribute topology assignments and synchronize global events. |

## CLI Usage

Run the hub from command line:

```bash
# Development (in-memory mode)
python -m distensor.hub --port 50051 --no-auth

# Production (hybrid mode with Redis + Postgres)
python -m distensor.hub \
    --port 50051 \
    --host 0.0.0.0 \
    --max-workers 20 \
    --node-timeout 60 \
    --database-url postgresql://user:pass@localhost:5432/distensor \
    --redis-url redis://localhost:6379/0

# Or use environment variables
export DATABASE_URL=postgresql://user:pass@localhost:5432/distensor
export REDIS_URL=redis://localhost:6379/0
python -m distensor.hub --port 50051
```

### CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--port` | 50051 | gRPC port to listen on |
| `--host` | 0.0.0.0 | Host address to bind to |
| `--no-auth` | (auth enabled) | Disable API key authentication |
| `--max-workers` | 10 | gRPC thread pool size |
| `--node-timeout` | 30.0 | Seconds before marking node as stale |
| `--database-url` | None | PostgreSQL URL (or `DATABASE_URL` env) |
| `--redis-url` | None | Redis URL (or `REDIS_URL` env) |
