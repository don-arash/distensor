# disTensor Hub

The Hub is the central orchestration layer for distributed training in disTensor. It manages node registration, job lifecycle, topology assignment, and coordinates communication with compute nodes.

## Overview

The Hub serves as the control plane:
- **Node Management**: Tracks connected compute nodes and their health
- **Job Management**: Handles job submission, status tracking, and lifecycle
- **Topology Assignment**: Assigns nodes to 4D parallelism positions (DP/TP/PP/SP)
- **Node Communication**: Maintains gRPC connections to worker nodes via `ClientManager`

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

Tracks compute nodes in the mesh:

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
))

# Query nodes
all_nodes = hub.node_registry.get_all()
available = hub.node_registry.get_available()
cuda_nodes = hub.node_registry.get_by_backend("cuda")
```

### JobRegistry

Manages training job lifecycle:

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

# Query jobs
job = hub.job_registry.get(job_id)
running_jobs = hub.job_registry.list_all(states=[JobState.RUNNING])
user_jobs = hub.job_registry.list_by_user("user123")
```

### TopologyRegistry

Assigns nodes to 4D parallelism positions:

```python
# Assign 4 nodes to a 2x1x2 topology (DP=2, TP=1, PP=2)
assignment = hub.topology_registry.assign(
    job_id="job-123",
    node_ids=["n1", "n2", "n3", "n4"],
    dp_degree=2,
    tp_degree=1,
    pp_degree=2,
)

# Query groups
tp_group = assignment.get_tp_group(dp_rank=0, pp_stage=0)
dp_group = assignment.get_dp_group(tp_rank=0, pp_stage=0)
pp_group = assignment.get_pp_group(dp_rank=0, tp_rank=0)

# Get node position
position = hub.topology_registry.get_node_position("job-123", "n1")
print(f"Node n1: DP={position.dp_rank}, TP={position.tp_rank}, PP={position.pp_stage}")
```

## Node Communication

The Hub uses `ClientManager` from `distensor.comm` to communicate with worker nodes:

```python
from distensor.hub import Hub, HubConfig, NodeInfo
from distensor.proto import HeartbeatRequest, LoadShardRequest

hub = Hub(HubConfig(port=50051, auth_required=False))

# Register a worker node
hub.register_node(NodeInfo(
    node_id="worker-1",
    endpoint="192.168.1.10:50060",
))

# Get a ClientManager for the node
client = hub.get_node_client("worker-1")

if client:
    # Send heartbeat
    response = client.worker.heartbeat(HeartbeatRequest())
    
    # Load model shard
    result = client.worker.load_model_shard(LoadShardRequest(
        job_id=job_id,
        stage_id=0,
    ))
    
    # Access other services
    # client.worker.*     - Worker operations
    # client.p2p.*        - P2P tensor transfers
    # client.checkpoint.* - Checkpoint operations
```

### NodeConnectionPool

For advanced use cases, access the connection pool directly:

```python
pool = hub.connection_pool

# Get all connected clients
clients = pool.get_all_clients()

# Close specific connection
pool.close_client("worker-1")

# Close all connections
pool.close()
```

## gRPC Services

The Hub exposes the following gRPC services:

| Service | Description |
|---------|-------------|
| `MeshService` | Query mesh info, check availability, estimate costs |
| `JobService` | Submit, cancel, and query jobs |
| `TrainingService` | Forward/backward pass, optimizer step, diagnostics |
| `CheckpointService` | Save/load distributed checkpoints |
| `SyncService` | Topology assignment and sync events |

### Service Implementations

Service implementations are in `distensor.hub.services`:

```python
from distensor.hub.services import (
    MeshServiceImpl,
    JobServiceImpl,
    TrainingServiceImpl,
    CheckpointServiceImpl,
    SyncServiceImpl,
)
```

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

Or use the `main()` entry point:

```python
from distensor.hub import main
main()
```

## Package Structure

```
distensor/hub/
├── __init__.py           # Public API exports
├── config.py             # HubConfig, NodeInfo
├── connections.py        # NodeConnectionPool
├── server.py             # Hub class, main()
├── registry/
│   ├── nodes.py          # NodeRegistry
│   ├── jobs.py           # JobRegistry, JobState, JobRecord
│   └── topology.py       # TopologyRegistry, TopologyAssignment
└── services/
    ├── mesh.py           # MeshServiceImpl
    ├── job.py            # JobServiceImpl
    ├── training.py       # TrainingServiceImpl
    ├── checkpoint.py     # CheckpointServiceImpl
    └── sync.py           # SyncServiceImpl
```

## Public API

```python
from distensor.hub import (
    # Main components
    Hub,
    HubConfig,
    
    # Node management
    NodeInfo,
    NodeRegistry,
    NodeConnectionPool,
    
    # Job management
    JobRegistry,
    JobRecord,
    JobState,
    
    # Topology
    TopologyRegistry,
    TopologyAssignment,
    NodePosition,
    
    # Communication (re-exported from distensor.comm)
    ClientManager,
    ClientConfig,
    TLSConfig,
    
    # CLI
    main,
)
```

## Dependencies

The Hub module depends on:
- `distensor.auth` - API key authentication (`HubAuthInterceptor`)
- `distensor.comm` - gRPC clients and TLS (`ClientManager`, `TLSConfig`)
- `distensor.proto` - Protocol buffer definitions

