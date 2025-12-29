# distensor.node

Compute execution layer for disTensor. Each node connects to the hub, receives model shards, and executes forward/backward passes.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                           Node                                   │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  │
│  │  ComputeService │  │   P2PService    │  │   P2PManager    │  │
│  │  (WorkerService)│  │  (gRPC server)  │  │ (NAT traversal) │  │
│  └────────┬────────┘  └────────┬────────┘  └────────┬────────┘  │
│           │                    │                    │           │
│           ▼                    ▼                    ▼           │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │                      TensorBuffer                           ││
│  │    (activations, gradients, allreduce chunks)               ││
│  └─────────────────────────────────────────────────────────────┘│
│           │                                                      │
│           ▼                                                      │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │                      ModelShard                              ││
│  │    (module, forward/backward, gradients)                     ││
│  └─────────────────────────────────────────────────────────────┘│
│           │                                                      │
│           ▼                                                      │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │                    ComputeBackend                            ││
│  │         (CUDABackend / MPSBackend / CPUBackend)              ││
│  └─────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼ ClientManager
                    ┌─────────────────┐
                    │       Hub       │
                    └─────────────────┘
```

## Package Structure

```
distensor/node/
├── __init__.py           # Public API exports
├── config.py             # NodeConfig, ShardMetadata, OptimizerSpec, DPSyncConfig
├── daemon.py             # NodeDaemon (long-running with reconnect)
├── server.py             # Node, TensorBuffer, main()
├── shard.py              # ModelShard, ForwardResult, BackwardResult, OptimizerStepResult
├── compute/
│   ├── __init__.py       # detect_backend()
│   ├── base.py           # ComputeBackend ABC, DeviceCapabilities
│   ├── cpu.py            # CPUBackend
│   ├── cuda.py           # CUDABackend
│   └── mps.py            # MPSBackend
└── services/
    ├── __init__.py
    ├── compute.py        # ComputeServiceImpl (WorkerService)
    └── p2p.py            # P2PServiceImpl, SyncEventLogger
```

## Integration with distensor.comm

This module extensively uses `distensor.comm` for communication:

| Component | From distensor.comm | Purpose |
|-----------|---------------------|---------|
| `ClientManager` | `grpc_client.py` | Hub communication with retry |
| `ClientConfig` | `grpc_client.py` | Connection configuration |
| `P2PManager` | `p2p.py` | Peer connections with NAT traversal |
| `P2PConfig` | `p2p.py` | STUN/TURN configuration |
| `TLSConfig` | `security.py` | TLS certificate configuration |
| `Credentials` | `security.py` | API key authentication |
| `load_credentials` | `security.py` | Load from env/file |
| `make_version_header` | `messages.py` | Protocol versioning |

## Quick Start

### Basic Node

```python
from distensor.node import Node, NodeConfig

node = Node(NodeConfig(hub_endpoint="localhost:50051"))
node.start()
node.wait_for_termination()
```

### With TLS and Authentication

```python
from distensor.comm import TLSConfig
from distensor.node import Node, NodeConfig

config = NodeConfig(
    hub_endpoint="hub.distensor.io:443",
    tls_config=TLSConfig(verify=True),
    api_key="your-api-key",  # or set DISTENSOR_API_KEY env
)
node = Node(config)
node.start()
```

### With P2P NAT Traversal

```python
from distensor.comm import P2PConfig
from distensor.node import Node, NodeConfig

config = NodeConfig(
    hub_endpoint="localhost:50051",
    p2p_config=P2PConfig(
        stun_servers=("stun.l.google.com:19302",),
        connect_timeout_seconds=15.0,
    ),
)
node = Node(config)
node.start()

# Connect to a peer directly
peer = node.p2p_manager.connect_to_peer("peer_1", "192.168.1.100:50053")
```

### Long-Running Daemon

```python
from distensor.node import NodeConfig, NodeDaemon

config = NodeConfig(
    hub_endpoint="hub.distensor.io:443",
    max_reconnect_attempts=0,  # Unlimited retries
    reconnect_interval_seconds=5.0,
)
daemon = NodeDaemon(config)
daemon.run()  # Blocks, auto-reconnects on failure
```

## CLI Usage

```bash
# Basic usage
python -m distensor.node.server --hub localhost:50051

# With GPU selection
python -m distensor.node.server --hub localhost:50051 --device cuda --gpu-memory-fraction 0.8

# With TLS
python -m distensor.node.server --hub hub.distensor.io:443 --tls-ca /path/to/ca.crt

# With authentication
DISTENSOR_API_KEY=your-key python -m distensor.node.server --hub hub.distensor.io:443
```

## Components

### NodeConfig

Frozen dataclass with all node configuration:

```python
@dataclass(frozen=True)
class NodeConfig:
    hub_endpoint: str = "localhost:50051"
    node_id: str | None = None
    port: int = 50052              # WorkerService port
    p2p_port: int = 50053          # P2PService port
    device: str = "auto"           # auto, cuda, mps, cpu
    device_index: int = 0          # GPU index
    gpu_memory_fraction: float = 0.9
    tls_config: TLSConfig | None = None
    p2p_config: P2PConfig | None = None
    api_key: str | None = None
    # ... more options
```

### ComputeBackend

Abstract base for compute devices:

```python
class ComputeBackend(ABC):
    @abstractmethod
    def is_available(self) -> bool: ...
    
    @property
    @abstractmethod
    def device(self) -> torch.device: ...
    
    @property
    @abstractmethod
    def capabilities(self) -> DeviceCapabilities: ...
    
    def memory_allocated(self) -> int: ...
    def synchronize(self) -> None: ...
    def empty_cache(self) -> None: ...
```

Backend priority: CUDA > MPS > CPU

### ModelShard

Holds a portion of a distributed model with local optimizer support:

```python
from distensor.node import ModelShard, ShardMetadata, OptimizerSpec, DPSyncConfig

# Configure optimizer and DP sync
optimizer_spec = OptimizerSpec(
    optimizer_type="adamw",
    learning_rate=1e-4,
    weight_decay=0.01,
)
dp_config = DPSyncConfig(dp_rank=0, dp_degree=4)

shard = ModelShard(
    metadata=ShardMetadata(job_id="job_1", stage_id=0),
    optimizer_spec=optimizer_spec,
    dp_sync_config=dp_config,
)
shard.load_module(my_module)

# Forward pass
result = shard.forward(input_tensor, micro_batch_id=0)

# Backward pass  
grad_result = shard.backward(grad_output, micro_batch_id=0)

# Scale gradients for DP (divide by dp_degree)
shard.scale_gradients()

# Apply local optimizer update
opt_result = shard.optimizer_step(grad_clip_norm=1.0, zero_grad_after=True)
print(f"Grad norm: {opt_result.grad_norm_before_clip:.4f}")
```

### OptimizerSpec

Configuration for node-local optimizer:

```python
@dataclass
class OptimizerSpec:
    optimizer_type: str = "adam"      # adam, adamw, sgd
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.999)  # For Adam
    eps: float = 1e-8                  # For Adam
    momentum: float = 0.0              # For SGD
    nesterov: bool = False             # For SGD
    
    @classmethod
    def from_proto(cls, config: OptimizerConfig) -> "OptimizerSpec":
        """Create from proto message sent by trainer."""
```

### DPSyncConfig

Configuration for data-parallel gradient scaling:

```python
@dataclass
class DPSyncConfig:
    dp_rank: int = 0                   # This node's DP rank
    dp_degree: int = 1                 # Total DP replicas
    
    @property
    def requires_sync(self) -> bool:
        """True if dp_degree > 1 (gradients need averaging)."""
```

### TensorBuffer

Thread-safe storage for P2P transfers:

```python
buffer = TensorBuffer()

# Store activation from upstream stage
buffer.store_activation("sync_123", tensor_bytes)

# Wait for activation (with timeout)
data = buffer.get_activation("sync_123", timeout=30.0)
```

## Services

### ComputeServiceImpl (WorkerService)

Implements the gRPC WorkerService:

- `LoadModelShard` - Load model weights with optimizer config
- `ExecuteCommand` - Forward/backward/sync/optimizer_step streaming
- `Heartbeat` / `StreamHeartbeat` - Health checks
- `SaveCheckpointShard` / `LoadCheckpointShard` - Distributed checkpoints

#### Local Optimizer Architecture

Each node creates its own optimizer instance matching the trainer's configuration:

```
┌─────────────────────────────────────────────────────────────────┐
│                     Training Step Flow                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  1. Trainer sends LoadShardRequest with:                         │
│     - model weights                                              │
│     - optimizer_config (Adam, lr=1e-4, etc.)                     │
│     - dp_rank, dp_degree (for gradient averaging)                │
│                                                                  │
│  2. Each node creates local optimizer matching trainer's config  │
│                                                                  │
│  3. Forward/Backward passes execute                              │
│                                                                  │
│  4. SyncGradients command → AllReduce (if dp_degree > 1)         │
│                                                                  │
│  5. OptimizerStepCommand → Each node runs optimizer.step()       │
│     - Clips gradients if grad_clip_norm > 0                      │
│     - Applies parameter updates locally                          │
│     - Returns grad_norm for monitoring                           │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### P2PServiceImpl

Implements the gRPC P2PService:

- `TransferTensor` - Direct tensor transfer
- `AllReduceStream` - Bidirectional AllReduce

## Testing

```bash
# Run node tests
uv run python -m unittest discover -t . -s tests/node -p 'test_*.py' -v

# Test specific component
uv run python -m unittest tests.node.test_shard -v
```

## Migration from Sandbox

The node module was migrated from `sandbox/worker/`:

| Sandbox | Node | Changes |
|---------|------|---------|
| `sandbox/worker/server.py` | `distensor/node/server.py` | Renamed to `Node`, uses `NodeConfig` |
| `sandbox/worker/model_shard.py` | `distensor/node/shard.py` | Enhanced typing, cleaner API |
| `WorkerServiceImpl` | `ComputeServiceImpl` | Renamed, uses distensor.comm |
| `P2PServiceImpl` | Same | Minor refactoring |

