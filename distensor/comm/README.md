# Communication Package (`distensor.comm`)

Transport abstractions, gRPC clients, P2P networking, and security for disTensor.

## Modules

| Module | Purpose |
|--------|---------|
| `transport.py` | Abstract transport layer with `GrpcTransport`, `InProcessTransport`, `LocalSocketTransport` |
| `grpc_client.py` | `ClientManager` and service clients for all gRPC APIs |
| `p2p.py` | Peer-to-peer connections with NAT traversal (STUN/TURN) |
| `security.py` | TLS configuration and credential management |
| `retry.py` | Exponential backoff retry policies for gRPC calls |
| `messages.py` | Protocol version handling and compatibility checks |
| `converters.py` | Protobuf ↔ Python dataclass converters |

## Service Clients

`ClientManager` provides access to all service clients through properties:

| Property | Client | Service | Description |
|----------|--------|---------|-------------|
| `.mesh` | `MeshClient` | MeshService | Query mesh info, check availability, estimate costs |
| `.job` | `JobClient` | JobService | Submit, cancel, list jobs |
| `.training` | `TrainingClient` | TrainingService | Forward/backward, optimizer step, diagnostics |
| `.checkpoint` | `CheckpointClient` | CheckpointService | Save/load/list/delete checkpoints |
| `.sync` | `SyncClient` | SyncService | Topology assignment, sync events |
| `.worker` | `WorkerClient` | WorkerService | Load model shards, execute commands, checkpoint shards |
| `.p2p` | `P2PClient` | P2PService | Tensor transfers, AllReduce streams |

## Mode Behavior

| Mode | Transport | P2P |
|------|-----------|-----|
| `local` | InProcessTransport | None |
| `local_distributed` | LocalSocketTransport | Local TCP |
| `local_workers` | GrpcTransport (localhost) | Local TCP |
| `sandbox` / `production` | GrpcTransport | NAT traversal |

## Usage

### Coordinator Services

Connect to a coordinator for mesh, job, training, checkpoint, and sync operations:

```python
from distensor.comm import ClientManager, ClientConfig, Credentials

config = ClientConfig(endpoint="api.distensor.dev:443")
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

### Worker Services

Connect to individual workers for model loading, command execution, and checkpointing:

```python
from distensor.comm import ClientManager, ClientConfig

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

# Heartbeat
response = worker_manager.worker.heartbeat(HeartbeatRequest())

worker_manager.close()
```

### P2P Communication

Direct worker-to-worker tensor transfers:

```python
from distensor.comm import ClientManager, ClientConfig

# Connect to peer worker's P2P port
peer_config = ClientConfig(endpoint="localhost:50070", insecure=True)
peer_manager = ClientManager(config=peer_config)

# Transfer tensor
ack = peer_manager.p2p.transfer_tensor(P2PTensorTransfer(
    tensor_data=tensor_bytes,
    metadata=tensor_metadata,
))

# Streaming AllReduce
for reduced_chunk in peer_manager.p2p.allreduce_stream(chunks_iterator):
    process(reduced_chunk)

peer_manager.close()
```

## Automatic Retry

All client methods automatically apply retry logic for transient failures:

```python
from distensor.comm import ClientConfig, RetryConfig

# Configure retries
config = ClientConfig(
    endpoint="localhost:50051",
    max_retries=5,        # Number of retry attempts
    timeout_seconds=30.0, # Timeout per attempt
)
```

Retryable gRPC codes: `UNAVAILABLE`, `DEADLINE_EXCEEDED`, `ABORTED`, `RESOURCE_EXHAUSTED`

## Credentials

Loaded in priority order:
1. Explicit `api_key` argument
2. `DISTENSOR_API_KEY` environment variable
3. `~/.distensor/credentials` file

## SyncClient Methods

| Method | Description |
|--------|-------------|
| `assign_topology(request)` | Assign workers to a 4D parallelism topology |
| `get_topology(request)` | Query current topology for a job |
| `get_sync_events(request)` | Get sync events for observability |

## WorkerClient Methods

| Method | Description |
|--------|-------------|
| `load_model_shard(request)` | Load model shard onto worker |
| `execute_command(commands)` | Execute pipeline commands (streaming) |
| `heartbeat(request)` | Worker health check |
| `stream_heartbeat(requests)` | Streaming heartbeats |
| `save_checkpoint_shard(request)` | Save worker's checkpoint shard |
| `load_checkpoint_shard(request)` | Load checkpoint shard into worker |

## P2PClient Methods

| Method | Description |
|--------|-------------|
| `transfer_tensor(request)` | Send tensor to another worker |
| `allreduce_stream(requests)` | Bidirectional streaming AllReduce |
