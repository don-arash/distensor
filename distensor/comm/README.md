# Communication Package (`distensor.comm`)

Transport abstractions, gRPC clients, P2P networking, and security for disTensor.

## Modules

| Module | Purpose |
|--------|---------|
| `transport.py` | Abstract transport layer with `GrpcTransport`, `InProcessTransport`, `LocalSocketTransport` |
| `grpc_client.py` | `ClientManager` and service clients for Mesh, Job, Training, Checkpoint APIs |
| `p2p.py` | Peer-to-peer connections with NAT traversal (STUN/TURN) |
| `security.py` | TLS configuration and credential management |
| `retry.py` | Exponential backoff retry policies for gRPC calls |
| `messages.py` | Protocol version handling and compatibility checks |
| `converters.py` | Protobuf ↔ Python dataclass converters |

## Mode Behavior

| Mode | Transport | P2P |
|------|-----------|-----|
| `local` | InProcessTransport | None |
| `local_distributed` | LocalSocketTransport | Local TCP |
| `local_workers` | GrpcTransport (localhost) | Local TCP |
| `sandbox` / `production` | GrpcTransport | NAT traversal |

## Usage

```python
from distensor.comm import ClientManager, ClientConfig, Credentials

config = ClientConfig(endpoint="api.distensor.dev:443")
creds = Credentials(api_key="...")
manager = ClientManager(config=config, credentials=creds)

# Query mesh
info = manager.mesh.query_mesh(QueryMeshRequest())

# Submit job
response = manager.job.submit_job(SubmitJobRequest(...))

manager.close()
```

## Credentials

Loaded in priority order:
1. Explicit `api_key` argument
2. `DISTENSOR_API_KEY` environment variable
3. `~/.distensor/credentials` file

