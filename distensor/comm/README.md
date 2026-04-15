# Communication Package (`distensor.comm`)

Transport abstractions, gRPC clients, P2P networking, and security for disTensor.

## Overview

The `distensor.comm` package provides a unified communication layer for distributed operations. It handles:

1.  **Transport Abstraction**: Support for gRPC (production), In-Process (single-process testing), and Local Socket (local distributed) modes.
2.  **Service Clients**: Strongly-typed Python wrappers around generated gRPC stubs.
3.  **Resilience**: Automatic retries with exponential backoff for transient failures.
4.  **Security**: TLS configuration and credential management.
5.  **P2P Networking**: Direct worker-to-worker communication for high-performance tensor transfers (TP/DP/PP).

## Modules

| Module | Purpose |
|--------|---------|
| `transport.py` | Abstract transport layer with `GrpcTransport`, `InProcessTransport`, `LocalSocketTransport`. |
| `grpc_client.py` | `ClientManager` and service clients (`MeshClient`, `JobClient`, `WorkerClient`, etc.). |
| `p2p.py` | Peer-to-peer connections with NAT traversal (STUN/TURN) and tensor streaming. |
| `security.py` | TLS configuration, credential management (`Credentials`), and auth metadata. |
| `retry.py` | Retry policies (`RetryConfig`, `retry_call`) for handling network instability. |
| `messages.py` | Protocol version handling and compatibility headers. |
| `converters.py` | Utilities to convert between Protobuf messages and Python dataclasses. |

## Design Choices

### 1. Centralized Client Management
The `ClientManager` is the single entry point for all communication. It manages the underlying gRPC channel lifecycle, authentication headers, and provides access to all service clients (`.mesh`, `.job`, `.worker`, etc.) as properties. This ensures consistent configuration and resource management.

### 2. Transport Abstraction
While gRPC is the default for production, `distensor` supports pluggable transports:
*   **`GrpcTransport`**: Uses `grpcio` for network communication. Used in `sandbox` and `production` modes.
*   **`InProcessTransport`**: Uses thread-safe queues for communication within a single process. Used in `local` mode for fast unit testing and debugging without network overhead.
*   **`LocalSocketTransport`**: Uses Unix sockets or local TCP for multi-process local simulations (`local_distributed`).

### 3. Explicit Protocol Versioning
Every request includes a version header (`x-protocol-version`) to ensure compatibility between coordinator and workers. `messages.py` handles version creation and validation.

## Production Implications

### Reliability & Retries
All client methods use the `retry_call` decorator/wrapper.
*   **Retryable Codes**: `UNAVAILABLE`, `RESOURCE_EXHAUSTED`, `DEADLINE_EXCEEDED`.
*   **Non-Retryable**: `INVALID_ARGUMENT`, `NOT_FOUND`, `PERMISSION_DENIED`, `UNAUTHENTICATED`.
*   **Backoff**: Exponential backoff with jitter is applied to prevent thundering herd problems.

### Timeouts
Default timeouts are set to 30 seconds but can be configured via `ClientConfig`. Long-running operations like `save_checkpoint` or `load_model_shard` automatically use extended timeouts (e.g., 10x base timeout) to accommodate large data transfers.

### Concurrency
`ClientManager` is thread-safe. Multiple threads can share a single manager instance to make concurrent requests (e.g., streaming heartbeats while executing pipeline commands).

## Downstream Usage

This package is a foundational building block used across the system:

### 1. Training Orchestration (`distensor.training.trainer`)
The `Trainer` uses `ClientManager` to:
*   Connect to the Hub/Coordinator to assign topology and query mesh info.
*   Manage connections to all assigned worker nodes.
*   Coordinate distributed execution by sending pipeline commands and monitoring status.

### 2. Worker Services (`distensor.node.services`)
Worker nodes use `distensor.comm` in two ways:
*   **As a Server**: Implements the service interfaces (e.g., `WorkerServiceServicer`).
*   **As a Client**: Uses `ClientManager` to establish P2P connections with other workers for:
    *   **Data Parallelism (DP)**: Ring AllReduce for gradient synchronization.
    *   **Tensor Parallelism (TP)**: Direct tensor transfers for layer splitting.
    *   **Pipeline Parallelism (PP)**: Forward/backward activation/gradient passing between stages.

### 3. Orchestrator (`sandbox/orchestrator.py`)
The sandbox environment uses `ClientManager` to drive the simulation, mirroring how a real production coordinator drives the cluster.

## Usage Examples

### Hub services

Connect to a hub (coordinator) for mesh, job, training, checkpoint, and sync operations.

**Always build the `ClientConfig` for a hub through `client_config_for_hub`** rather than instantiating it by hand. The helper reads `DISTENSOR_HUB_TLS` and `DISTENSOR_HUB_TLS_CA` from the environment so the same code transparently speaks plain gRPC against an in-network sandbox hub and TLS gRPC against a TLS-fronted production hub. Hand-rolled `ClientConfig(endpoint=..., insecure=True)` will silently fail against any TLS-terminating hub and is the bug we keep almost reintroducing.

```python
from distensor.comm import ClientManager, Credentials, client_config_for_hub
from distensor.proto import QueryMeshRequest, SubmitJobRequest, AssignTopologyRequest

# Reads DISTENSOR_HUB_TLS / DISTENSOR_HUB_TLS_CA from env if set;
# otherwise builds an insecure channel (sandbox-friendly default).
config = client_config_for_hub("api.distensor.dev:443")
creds = Credentials(api_key="...")
manager = ClientManager(config=config, credentials=creds)

# Query mesh
info = manager.mesh.query_mesh(QueryMeshRequest())

# Submit job
response = manager.job.submit_job(SubmitJobRequest(...))

# Assign topology
topology = manager.sync.assign_topology(AssignTopologyRequest(...))

manager.close()
```

To enable TLS at runtime without changing code, set the env vars before launching the trainer or worker:

```bash
export DISTENSOR_HUB_TLS=1                                # system roots
export DISTENSOR_HUB_TLS_CA=/etc/distensor/hub-ca.pem     # custom CA
```

### Worker Services

Connect to individual workers for model loading, command execution, and checkpointing:

```python
from distensor.comm import ClientManager, ClientConfig
from distensor.proto import LoadShardRequest, HeartbeatRequest

# Create a manager for each worker
worker_config = ClientConfig(endpoint="localhost:50060", insecure=True)
worker_manager = ClientManager(config=worker_config)

# Load model shard
response = worker_manager.worker.load_model_shard(LoadShardRequest(
    job_id=job_id,
    stage_id=0,
    model_state=model_bytes,
))

# Execute pipeline commands (streaming)
for result in worker_manager.worker.execute_command(iter([forward_cmd, backward_cmd])):
    print(f"Success: {result.success}")

worker_manager.close()
```

### P2P Communication

Direct worker-to-worker tensor transfers:

```python
from distensor.comm import ClientManager, ClientConfig
from distensor.proto import P2PTensorTransfer

# Connect to peer worker's P2P port
peer_config = ClientConfig(endpoint="localhost:50070", insecure=True)
peer_manager = ClientManager(config=peer_config)

# Transfer tensor
ack = peer_manager.p2p.transfer_tensor(P2PTensorTransfer(
    tensor_data=tensor_bytes,
    metadata=tensor_metadata,
))

peer_manager.close()
```

## Service Clients Reference

| Property | Client | Service | Description |
|----------|--------|---------|-------------|
| `.mesh` | `MeshClient` | MeshService | Query mesh info, check availability, estimate costs |
| `.job` | `JobClient` | JobService | Submit, cancel, list jobs |
| `.training` | `TrainingClient` | TrainingService | Forward/backward, optimizer step, diagnostics |
| `.checkpoint` | `CheckpointClient` | CheckpointService | Save/load/list/delete checkpoints |
| `.sync` | `SyncClient` | SyncService | Topology assignment, sync events |
| `.worker` | `WorkerClient` | WorkerService | Load model shards, execute commands, checkpoint shards |
| `.p2p` | `P2PClient` | P2PService | Tensor transfers, AllReduce streams |
