# Node Module

The **Node** is the fundamental unit of computation in disTensor. It is a daemon process that runs on a machine with compute capabilities (GPU/CPU), manages local resources, and participates in the distributed mesh.

## 🏗️ Architecture

A Node is composed of two main services and a shared state buffer:

```mermaid
graph TD
    Hub[Hub] -->|gRPC Control| Compute[ComputeService]
    Trainer[Trainer] -->|gRPC Commands| Compute
    
    subgraph "Node Process"
        Compute -->|Execute| Shard[Model Shard]
        Shard -->|Read/Write| Buffer[TensorBuffer]
        P2P[P2PService] -->|Network IO| Buffer
    end
    
    P2P <-->|Direct Transfer| PeerP2P[Peer Node]
```

### Key Components

1.  **`ComputeService`** (`services/compute.py`):
    *   The "Control Plane" interface for the Node.
    *   Receives `LoadShard` commands to load model weights.
    *   Receives `ExecuteCommand` (Forward/Backward) from the `PipelineScheduler`.
    *   Executes local optimizer steps.
    *   Handles Checkpointing (Save/Load).

2.  **`P2PService`** (`services/p2p.py`):
    *   The "Data Plane" interface.
    *   Handles high-bandwidth tensor transfers between nodes.
    *   Bypasses the Hub and Trainer for direct worker-to-worker communication.
    *   Supports NAT traversal via `distensor.comm.p2p`.

3.  **`TensorBuffer`** (`server.py`):
    *   A thread-safe synchronization primitive (Monitor pattern).
    *   Allows the `ComputeService` (executing a forward pass) to block and wait for a tensor that the `P2PService` is receiving from the network.

4.  **`ModelShard`** (`shard.py`):
    *   Holds the actual PyTorch `nn.Module`.
    *   Wraps the local `torch.optim.Optimizer`.
    *   Manages gradient scaling for Data Parallelism.

## 🔄 Execution Flow

### 1. Registration
On startup (`daemon.py`), the Node contacts the Hub to register its capabilities (GPU type, VRAM, etc.). It then starts a heartbeat loop.

### 2. Job Assignment
When a user starts a training job:
1.  The Trainer instructs the Node to `LoadShard`.
2.  The Node initializes the model partition and a local optimizer.

### 3. Training Step
During execution, the Node acts as a remote executor for the Trainer's `PipelineScheduler`:

*   **Forward**:
    *   Receive `ForwardMicrobatch` command.
    *   If input is from another node, wait on `TensorBuffer` for activation.
    *   Run local forward pass.
    *   Send output to next node (via `P2PManager`).

*   **Backward**:
    *   Receive `BackwardMicrobatch` command.
    *   Wait for gradients from downstream node.
    *   Run local backward pass.
    *   Send gradients to upstream node.

*   **Synchronization**:
    *   Receive `SyncGradients` command.
    *   Participate in a Ring AllReduce with other Data Parallel replicas (via P2P).

*   **Update**:
    *   Receive `OptimizerStepCommand`.
    *   Apply local weight updates.

## 🛠️ Usage

### Starting a Node

```bash
# Basic start (auto-detect device)
python -m distensor.node.server --hub localhost:50051

# Force specific device and port
python -m distensor.node.server \
    --hub hub.example.com:443 \
    --port 50052 \
    --p2p-port 50053 \
    --device cuda:0
```

### Configuration via Code

```python
from distensor.node import Node, NodeConfig

config = NodeConfig(
    hub_endpoint="localhost:50051",
    gpu_memory_fraction=0.9,
    node_id="worker-1"
)

node = Node(config)
node.start()
node.wait_for_termination()
```

## 🔒 Security

Nodes use `distensor.comm` for secure communication:
*   **mTLS**: Can be configured with client certificates for Hub authentication.
*   **API Keys**: Supports bearer token authentication.
*   **Sandboxed**: Nodes only execute specific gRPC commands, not arbitrary code.
