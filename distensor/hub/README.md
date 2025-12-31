# disTensor Hub

The Hub is the central orchestration layer for distributed training in disTensor. It serves as the control plane, managing node registration, job lifecycle, topology assignment, and coordinating communication with compute nodes.

## Design Philosophy

The Hub is designed as a **lightweight, centralized control plane**.

*   **Centralized Orchestration:** A single source of truth for the state of the mesh (nodes, jobs, topology). This simplifies consistency and coordination logic compared to fully peer-to-peer discovery for control operations.
*   **In-Memory State:** Currently, all registries (Nodes, Jobs, Topologies) are held in memory. This provides low-latency access for high-frequency control loops but implies that state is ephemeral (see [Production Implications](#production-implications)).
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

## Production Implications

When deploying the Hub in a production environment, consider the following:

1.  **Persistence & State Recovery**:
    *   **Current State:** All registries (`NodeRegistry`, `JobRegistry`, `TopologyRegistry`) are **in-memory only**.
    *   **Implication:** If the Hub process restarts or crashes, **all state is lost**. Running jobs will likely fail or become orphaned, and nodes will need to re-register.
    *   **Mitigation:** For critical deployments, a persistence layer (e.g., Redis, etcd, or a database) should be implemented to back the registries.

2.  **Single Point of Failure (SPOF)**:
    *   The Hub is a singleton in the current architecture. If it goes down, new jobs cannot be scheduled, and existing jobs may fail to checkpoint or synchronize.
    *   **Mitigation:** Run the Hub in a high-availability environment with auto-restart capabilities. Future versions may support HA/Raft consensus.

3.  **Security**:
    *   Use `TLSConfig` for all production deployments to encrypt control plane traffic.
    *   Enable `auth_required=True` to prevent unauthorized nodes from joining the mesh or submitting jobs.

4.  **Scalability**:
    *   The Hub handles control plane traffic (heartbeats, metadata), not heavy tensor data. A single instance can handle hundreds of nodes.
    *   For very large clusters (thousands of nodes), the thread pool size (`max_workers`) and server resources need to be tuned.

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
# Basic usage
python -m distensor.hub.server --port 50051

# With options
python -m distensor.hub.server \
    --port 50051 \
    --host 0.0.0.0 \
    --no-auth \
    --max-workers 20 \
    --node-timeout 60
```
