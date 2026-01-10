# Plan 20: Node (Compute)

## Overview

Implement the `distensor.node` module - the compute execution layer that runs on each machine in the mesh. Nodes connect to the hub, receive model shards, execute forward/backward passes, and participate in P2P synchronization.

---

## Objectives

1. Implement `Node` class as the compute node abstraction
2. Implement `NodeDaemon` for long-running operation with auto-reconnect
3. Create `ComputeService` and `P2PService` implementations
4. Auto-registration with hub on startup
5. Heartbeat and health reporting
6. Model shard management and execution

---

## Dependencies

| Plan | What's Used |
|------|-------------|
| 19: Hub | Hub endpoint for registration |
| 02: Protocols | `worker.proto`, P2P transfer protos |
| 03: Communication | `ClientManager`, `P2PClient` |
| 06: Distributed Model | Model shard concepts |
| 11: Weights | `WeightLoader` for loading model weights |

---

## Deliverables

### D20.1: Package Structure

```
distensor/
└── node/
    ├── __init__.py           # Exports: Node, NodeConfig, NodeDaemon, main
    ├── daemon.py             # NodeDaemon (long-running process)
    ├── server.py             # Node gRPC server
    ├── config.py             # NodeConfig dataclass
    ├── shard.py              # ModelShard (from sandbox)
    ├── services/
    │   ├── __init__.py
    │   ├── compute.py        # ComputeService implementation
    │   └── p2p.py            # P2PService implementation
    └── compute/              # Compute backends (Plan 21)
        ├── __init__.py
        ├── base.py
        ├── cuda.py
        ├── mps.py
        └── cpu.py
```

### D20.2: Node Configuration (`node/config.py`)

```python
# distensor/node/config.py
"""Node configuration."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class NodeConfig:
    """Configuration for a disTensor compute node.
    
    Attributes:
        hub_endpoint: Hub address to connect to (host:port).
        node_id: Unique identifier for this node. Auto-generated if not provided.
        port: Port for the gRPC compute service.
        p2p_port: Port for P2P tensor transfers.
        device: Compute device ("auto", "cuda", "mps", "cpu").
        device_index: GPU index if multiple GPUs available.
        gpu_memory_fraction: Fraction of GPU memory to use (0.0-1.0).
        max_shard_memory_gb: Maximum memory for model shards.
        heartbeat_interval_seconds: Interval between heartbeats to hub.
        reconnect_interval_seconds: Interval between reconnect attempts.
        max_reconnect_attempts: Maximum reconnection attempts (0 = unlimited).
    """
    
    hub_endpoint: str = "localhost:50051"
    node_id: str | None = None
    port: int = 50052
    p2p_port: int = 50053
    device: str = "auto"
    device_index: int = 0
    gpu_memory_fraction: float = 0.9
    max_shard_memory_gb: float = 0.0  # 0 = auto
    heartbeat_interval_seconds: float = 10.0
    reconnect_interval_seconds: float = 5.0
    max_reconnect_attempts: int = 0  # 0 = unlimited
    
    # TLS configuration
    tls_cert_path: str | None = None
    tls_ca_path: str | None = None
    
    # Metadata for registration
    region: str = "unknown"
    labels: dict[str, str] = field(default_factory=dict)


@dataclass
class ShardMetadata:
    """Metadata for a loaded model shard.
    
    Attributes:
        job_id: Job this shard belongs to.
        stage_id: Pipeline stage ID.
        layer_names: Names of layers in this shard.
        param_count: Number of parameters.
        param_bytes: Size in bytes.
        is_first_stage: Whether this is the first pipeline stage.
        is_last_stage: Whether this is the last pipeline stage.
    """
    
    job_id: str = ""
    stage_id: int = 0
    layer_names: list[str] = field(default_factory=list)
    param_count: int = 0
    param_bytes: int = 0
    is_first_stage: bool = False
    is_last_stage: bool = False
```

### D20.3: Model Shard (`node/shard.py`)

Migrated from `sandbox/worker/model_shard.py` with enhancements:

```python
# distensor/node/shard.py
"""Model shard management for compute nodes."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from torch import Tensor

from distensor.node.config import ShardMetadata

logger = logging.getLogger(__name__)


@dataclass
class ForwardResult:
    """Result of a forward pass."""
    
    output: Tensor
    loss: float | None = None
    activations_saved: bool = False


@dataclass
class BackwardResult:
    """Result of a backward pass."""
    
    grad_input: Tensor | None = None
    grad_norms: dict[str, float] = field(default_factory=dict)


class ModelShard:
    """A shard of a distributed model held by a compute node.
    
    Each node holds one or more shards, corresponding to pipeline stages.
    The shard manages:
    - Module storage and execution
    - Activation checkpointing for backward pass
    - Gradient accumulation
    - Optimizer state (if applicable)
    """
    
    def __init__(
        self,
        metadata: ShardMetadata,
        device: str = "cpu",
    ) -> None:
        """Initialize model shard.
        
        Args:
            metadata: Shard metadata.
            device: Device to place the shard on.
        """
        self.metadata = metadata
        self._device = torch.device(device)
        self._module: nn.Module | None = None
        self._optimizer_state: dict[str, Any] = {}
        
        # Activation storage for backward pass
        self._saved_activations: dict[int, Tensor] = {}  # micro_batch_id -> input
        self._saved_outputs: dict[int, Tensor] = {}  # micro_batch_id -> output
    
    @property
    def module(self) -> nn.Module | None:
        """Get the underlying PyTorch module."""
        return self._module
    
    @property
    def device(self) -> torch.device:
        """Get the device this shard is on."""
        return self._device
    
    def load_from_bytes(self, data: bytes) -> None:
        """Load shard from serialized state dict.
        
        Args:
            data: Serialized state dict bytes.
        """
        buffer = io.BytesIO(data)
        state_dict = torch.load(buffer, map_location=self._device, weights_only=False)
        
        if isinstance(state_dict, nn.Module):
            # Direct module serialization
            self._module = state_dict.to(self._device)
        elif isinstance(state_dict, dict):
            if "_module" in state_dict:
                # Our format: {_module: Module, _metadata: dict}
                self._module = state_dict["_module"].to(self._device)
            else:
                # Just state dict - need module structure from elsewhere
                logger.warning("Received state dict without module structure")
        
        # Update metadata
        if self._module is not None:
            self.metadata.param_count = sum(
                p.numel() for p in self._module.parameters()
            )
            self.metadata.param_bytes = sum(
                p.numel() * p.element_size() for p in self._module.parameters()
            )
    
    def load_module(self, module: nn.Module) -> None:
        """Load a PyTorch module directly.
        
        Args:
            module: The module to load.
        """
        self._module = module.to(self._device)
        self.metadata.param_count = sum(
            p.numel() for p in self._module.parameters()
        )
        self.metadata.param_bytes = sum(
            p.numel() * p.element_size() for p in self._module.parameters()
        )
    
    def to_bytes(self) -> bytes:
        """Serialize shard to bytes.
        
        Returns:
            Serialized shard data.
        """
        buffer = io.BytesIO()
        data = {
            "_module": self._module,
            "_metadata": {
                "stage_id": self.metadata.stage_id,
                "layer_names": self.metadata.layer_names,
            },
        }
        torch.save(data, buffer)
        return buffer.getvalue()
    
    def forward(
        self,
        input_tensor: Tensor,
        labels: Tensor | None = None,
        micro_batch_id: int = 0,
    ) -> ForwardResult:
        """Execute forward pass.
        
        Args:
            input_tensor: Input tensor.
            labels: Labels for loss computation (last stage only).
            micro_batch_id: Micro-batch identifier for activation storage.
            
        Returns:
            Forward pass result.
        """
        if self._module is None:
            raise RuntimeError("No module loaded")
        
        # Move input to device
        input_tensor = input_tensor.to(self._device)
        
        # Save input for backward pass
        self._saved_activations[micro_batch_id] = input_tensor.detach()
        
        # Forward pass
        with torch.enable_grad():
            output = self._module(input_tensor)
        
        # Save output for backward pass
        self._saved_outputs[micro_batch_id] = output
        
        # Compute loss if this is the last stage and labels provided
        loss = None
        if self.metadata.is_last_stage and labels is not None:
            labels = labels.to(self._device)
            loss_fn = nn.CrossEntropyLoss()
            # Reshape if needed for classification
            if output.dim() == 3:  # (batch, seq, vocab)
                output_flat = output.view(-1, output.size(-1))
                labels_flat = labels.view(-1)
                loss_tensor = loss_fn(output_flat, labels_flat)
            else:
                loss_tensor = loss_fn(output, labels)
            loss = loss_tensor.item()
            # Store loss tensor for backward
            self._saved_outputs[micro_batch_id] = loss_tensor
        
        return ForwardResult(
            output=output.detach() if loss is None else output,
            loss=loss,
            activations_saved=True,
        )
    
    def backward(
        self,
        grad_output: Tensor | None = None,
        micro_batch_id: int = 0,
    ) -> BackwardResult:
        """Execute backward pass.
        
        Args:
            grad_output: Gradient from next stage (None for last stage).
            micro_batch_id: Micro-batch identifier.
            
        Returns:
            Backward pass result.
        """
        if self._module is None:
            raise RuntimeError("No module loaded")
        
        # Get saved tensors
        output = self._saved_outputs.pop(micro_batch_id, None)
        input_tensor = self._saved_activations.pop(micro_batch_id, None)
        
        if output is None:
            raise RuntimeError(f"No saved output for micro_batch {micro_batch_id}")
        
        # Backward pass
        if self.metadata.is_last_stage and isinstance(output, Tensor) and output.dim() == 0:
            # Loss tensor - backward from loss
            output.backward()
            grad_input = input_tensor.grad if input_tensor is not None else None
        else:
            # Intermediate stage - backward with grad_output
            if grad_output is None:
                raise RuntimeError("grad_output required for non-final stage")
            grad_output = grad_output.to(self._device)
            output.backward(grad_output)
            grad_input = input_tensor.grad if input_tensor is not None else None
        
        # Compute gradient norms
        grad_norms = {}
        for name, param in self._module.named_parameters():
            if param.grad is not None:
                grad_norms[name] = param.grad.norm().item()
        
        return BackwardResult(
            grad_input=grad_input,
            grad_norms=grad_norms,
        )
    
    def zero_grad(self) -> None:
        """Zero all gradients."""
        if self._module is not None:
            self._module.zero_grad()
    
    def parameters(self) -> list[nn.Parameter]:
        """Get all parameters."""
        if self._module is None:
            return []
        return list(self._module.parameters())
    
    def get_gradients(self) -> dict[str, Tensor]:
        """Get all gradients as a dict."""
        gradients = {}
        if self._module is not None:
            for name, param in self._module.named_parameters():
                if param.grad is not None:
                    gradients[name] = param.grad
        return gradients
    
    def set_gradients(self, gradients: dict[str, Tensor]) -> None:
        """Set gradients from a dict (after AllReduce)."""
        if self._module is not None:
            for name, param in self._module.named_parameters():
                if name in gradients:
                    param.grad = gradients[name].to(self._device)
    
    def state_dict(self) -> dict[str, Any]:
        """Get state dict."""
        if self._module is None:
            return {}
        return self._module.state_dict()
    
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load state dict."""
        if self._module is not None:
            self._module.load_state_dict(state_dict)
    
    def get_optimizer_state(self) -> dict[str, Any]:
        """Get optimizer state."""
        return self._optimizer_state
    
    def set_optimizer_state(self, state: dict[str, Any]) -> None:
        """Set optimizer state."""
        self._optimizer_state = state


def serialize_tensor(tensor: Tensor) -> bytes:
    """Serialize a tensor to bytes."""
    buffer = io.BytesIO()
    torch.save(tensor, buffer)
    return buffer.getvalue()


def deserialize_tensor(data: bytes, device: str = "cpu") -> Tensor:
    """Deserialize a tensor from bytes."""
    buffer = io.BytesIO(data)
    return torch.load(buffer, map_location=device, weights_only=True)
```

### D20.4: Node Server (`node/server.py`)

```python
# distensor/node/server.py
"""Node gRPC server implementation."""

import logging
import signal
import threading
import time
import uuid
from concurrent import futures

import grpc

from distensor.comm import ClientConfig, ClientManager
from distensor.node.config import NodeConfig
from distensor.node.services.compute import ComputeServiceImpl
from distensor.node.services.p2p import P2PServiceImpl
from distensor.node.shard import ModelShard
from distensor.proto.services_pb2_grpc import (
    add_P2PServiceServicer_to_server,
    add_WorkerServiceServicer_to_server,
)

logger = logging.getLogger(__name__)


class TensorBuffer:
    """Thread-safe buffer for tensor data during sync operations."""
    
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._activations: dict[str, bytes] = {}
        self._gradients: dict[str, bytes] = {}
        self._conditions: dict[str, threading.Condition] = {}
    
    def _get_condition(self, key: str) -> threading.Condition:
        with self._lock:
            if key not in self._conditions:
                self._conditions[key] = threading.Condition()
            return self._conditions[key]
    
    def store_activation(self, sync_id: str, data: bytes) -> None:
        cond = self._get_condition(f"act_{sync_id}")
        with cond:
            self._activations[sync_id] = data
            cond.notify_all()
    
    def get_activation(self, sync_id: str, timeout: float = 30.0) -> bytes | None:
        cond = self._get_condition(f"act_{sync_id}")
        with cond:
            if sync_id not in self._activations:
                cond.wait(timeout)
            return self._activations.pop(sync_id, None)
    
    def store_gradient(self, sync_id: str, data: bytes) -> None:
        cond = self._get_condition(f"grad_{sync_id}")
        with cond:
            self._gradients[sync_id] = data
            cond.notify_all()
    
    def get_gradient(self, sync_id: str, timeout: float = 30.0) -> bytes | None:
        cond = self._get_condition(f"grad_{sync_id}")
        with cond:
            if sync_id not in self._gradients:
                cond.wait(timeout)
            return self._gradients.pop(sync_id, None)


class Node:
    """disTensor compute node.
    
    A compute node in the mesh that:
    - Connects to the hub and registers itself
    - Receives and holds model shards
    - Executes forward/backward passes
    - Participates in P2P tensor transfers
    
    Example:
        node = Node(NodeConfig(hub_endpoint="localhost:50051"))
        node.start()
        node.wait_for_termination()
    """
    
    def __init__(self, config: NodeConfig | None = None) -> None:
        """Initialize the node.
        
        Args:
            config: Node configuration.
        """
        self._config = config or NodeConfig()
        self._node_id = self._config.node_id or f"node_{uuid.uuid4().hex[:8]}"
        
        # Detect compute backend
        self._backend = self._detect_backend()
        
        # Shared resources
        self._buffer = TensorBuffer()
        self._shards: dict[str, ModelShard] = {}
        
        # Services
        self._compute_service = ComputeServiceImpl(
            node_id=self._node_id,
            buffer=self._buffer,
            shards=self._shards,
            device=str(self._backend.device),
        )
        self._p2p_service = P2PServiceImpl(
            node_id=self._node_id,
            buffer=self._buffer,
        )
        
        # gRPC servers
        self._server = self._create_server()
        self._p2p_server = self._create_p2p_server()
        
        # Hub connection
        self._hub_client: ClientManager | None = None
        
        # Control
        self._stop_event = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
    
    def _detect_backend(self):
        """Detect and initialize compute backend."""
        from distensor.node.compute import detect_backend
        
        device = self._config.device
        if device == "auto":
            return detect_backend()
        
        from distensor.node.compute import CPUBackend, CUDABackend, MPSBackend
        
        if device == "cuda":
            return CUDABackend(device_index=self._config.device_index)
        elif device == "mps":
            return MPSBackend()
        else:
            return CPUBackend()
    
    def _create_server(self) -> grpc.Server:
        """Create the main gRPC server."""
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        add_WorkerServiceServicer_to_server(self._compute_service, server)
        server.add_insecure_port(f"[::]:{self._config.port}")
        return server
    
    def _create_p2p_server(self) -> grpc.Server:
        """Create the P2P gRPC server."""
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
        add_P2PServiceServicer_to_server(self._p2p_service, server)
        server.add_insecure_port(f"[::]:{self._config.p2p_port}")
        return server
    
    @property
    def node_id(self) -> str:
        """Get the node ID."""
        return self._node_id
    
    @property
    def backend(self):
        """Get the compute backend."""
        return self._backend
    
    @property
    def shards(self) -> dict[str, ModelShard]:
        """Get loaded model shards."""
        return self._shards
    
    def start(self) -> None:
        """Start the node."""
        # Start gRPC servers
        self._server.start()
        self._p2p_server.start()
        logger.info(
            f"Node {self._node_id} started on port {self._config.port}, "
            f"P2P port {self._config.p2p_port}, "
            f"backend {self._backend.__class__.__name__}"
        )
        
        # Connect to hub
        self._connect_to_hub()
        
        # Start heartbeat thread
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            daemon=True,
        )
        self._heartbeat_thread.start()
    
    def _connect_to_hub(self) -> None:
        """Connect to the hub and register."""
        try:
            self._hub_client = ClientManager(ClientConfig(
                endpoint=self._config.hub_endpoint,
                timeout_seconds=30.0,
                insecure=True,
            ))
            
            # Register with hub
            # This would call MeshService.RegisterNode RPC
            logger.info(f"Connected to hub at {self._config.hub_endpoint}")
        except Exception as e:
            logger.warning(f"Failed to connect to hub: {e}")
    
    def _heartbeat_loop(self) -> None:
        """Send periodic heartbeats to hub."""
        while not self._stop_event.is_set():
            if self._hub_client is not None:
                try:
                    # Send heartbeat
                    # self._hub_client.mesh.heartbeat(...)
                    pass
                except Exception as e:
                    logger.warning(f"Heartbeat failed: {e}")
            
            self._stop_event.wait(self._config.heartbeat_interval_seconds)
    
    def stop(self, grace: float = 5.0) -> None:
        """Stop the node.
        
        Args:
            grace: Grace period for ongoing operations.
        """
        logger.info(f"Stopping node {self._node_id}...")
        self._stop_event.set()
        
        # Unregister from hub
        if self._hub_client is not None:
            try:
                # Unregister
                pass
            except Exception:
                pass
            self._hub_client.close()
        
        # Stop servers
        self._server.stop(grace)
        self._p2p_server.stop(grace)
        logger.info(f"Node {self._node_id} stopped")
    
    def wait_for_termination(self) -> None:
        """Block until the node is stopped."""
        self._stop_event.wait()


def main() -> None:
    """CLI entry point for distensor-node."""
    import argparse
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    
    parser = argparse.ArgumentParser(
        description="disTensor Node - Compute Node"
    )
    parser.add_argument(
        "--hub", type=str, default="localhost:50051",
        help="Hub endpoint (default: localhost:50051)",
    )
    parser.add_argument(
        "--port", type=int, default=50052,
        help="Compute service port (default: 50052)",
    )
    parser.add_argument(
        "--p2p-port", type=int, default=50053,
        help="P2P service port (default: 50053)",
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Compute device (default: auto)",
    )
    parser.add_argument(
        "--node-id", type=str, default=None,
        help="Node ID (default: auto-generated)",
    )
    args = parser.parse_args()
    
    config = NodeConfig(
        hub_endpoint=args.hub,
        port=args.port,
        p2p_port=args.p2p_port,
        device=args.device,
        node_id=args.node_id,
    )
    
    node = Node(config)
    
    def handle_signal(signum, frame):
        del signum, frame
        node.stop()
    
    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)
    
    node.start()
    logger.info("Node ready. Press Ctrl+C to stop.")
    node.wait_for_termination()


if __name__ == "__main__":
    main()
```

### D20.5: Node Daemon (`node/daemon.py`)

```python
# distensor/node/daemon.py
"""Long-running node daemon with auto-reconnect."""

import logging
import time

from distensor.node.config import NodeConfig
from distensor.node.server import Node

logger = logging.getLogger(__name__)


class NodeDaemon:
    """Long-running node process with auto-reconnect.
    
    The daemon wraps a Node and handles:
    - Automatic reconnection to hub on disconnect
    - Graceful restart on errors
    - Resource cleanup
    
    Example:
        daemon = NodeDaemon(NodeConfig(hub_endpoint="hub.distensor.io:50051"))
        daemon.run()  # Blocks until stopped
    """
    
    def __init__(self, config: NodeConfig) -> None:
        """Initialize the daemon.
        
        Args:
            config: Node configuration.
        """
        self._config = config
        self._node: Node | None = None
        self._running = False
        self._reconnect_count = 0
    
    def run(self) -> None:
        """Run the daemon (blocking).
        
        This method blocks until the daemon is stopped via signal
        or max reconnect attempts are exhausted.
        """
        self._running = True
        
        while self._running:
            try:
                # Create and start node
                self._node = Node(self._config)
                self._node.start()
                self._reconnect_count = 0
                
                # Wait for termination
                self._node.wait_for_termination()
                
            except KeyboardInterrupt:
                logger.info("Received interrupt, shutting down...")
                self._running = False
                
            except Exception as e:
                logger.error(f"Node error: {e}")
                self._handle_error()
            
            finally:
                if self._node is not None:
                    try:
                        self._node.stop()
                    except Exception:
                        pass
                    self._node = None
    
    def _handle_error(self) -> None:
        """Handle node error with reconnect logic."""
        self._reconnect_count += 1
        
        max_attempts = self._config.max_reconnect_attempts
        if max_attempts > 0 and self._reconnect_count >= max_attempts:
            logger.error(
                f"Max reconnect attempts ({max_attempts}) reached, stopping"
            )
            self._running = False
            return
        
        # Exponential backoff
        wait_time = min(
            self._config.reconnect_interval_seconds * (2 ** (self._reconnect_count - 1)),
            300.0,  # Max 5 minutes
        )
        logger.info(
            f"Reconnecting in {wait_time:.1f}s "
            f"(attempt {self._reconnect_count})"
        )
        time.sleep(wait_time)
    
    def stop(self) -> None:
        """Stop the daemon."""
        self._running = False
        if self._node is not None:
            self._node.stop()
```

### D20.6: Compute Service (`node/services/compute.py`)

Migrated from `sandbox/worker/server.py`:

```python
# distensor/node/services/compute.py
"""ComputeService implementation for nodes."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Iterator

import grpc

from distensor.comm import make_version_header
from distensor.node.shard import ModelShard, deserialize_tensor, serialize_tensor
from distensor.proto import Duration, TensorMetadata
from distensor.proto.worker_pb2 import (
    BackwardMicrobatch,
    CommandResult,
    ForwardMicrobatch,
    HeartbeatRequest,
    HeartbeatResponse,
    LoadShardRequest,
    LoadShardResponse,
    PipelineCommand,
    SyncGradients,
)
from distensor.proto.services_pb2_grpc import WorkerServiceServicer

if TYPE_CHECKING:
    from distensor.node.server import TensorBuffer

logger = logging.getLogger(__name__)


class ComputeServiceImpl(WorkerServiceServicer):
    """gRPC service for compute operations on a node.
    
    Handles:
    - Model shard loading
    - Forward/backward pass execution
    - Gradient synchronization
    - Checkpoint operations
    """
    
    def __init__(
        self,
        node_id: str,
        buffer: TensorBuffer,
        shards: dict[str, ModelShard],
        device: str = "cpu",
    ) -> None:
        self._node_id = node_id
        self._buffer = buffer
        self._shards = shards
        self._device = device
    
    def LoadModelShard(
        self,
        request: LoadShardRequest,
        context: grpc.ServicerContext,
    ) -> LoadShardResponse:
        """Load a model shard onto this node."""
        del context
        start = time.time()
        
        job_id = request.job_id.uuid
        stage_id = request.stage_id
        
        try:
            from distensor.node.config import ShardMetadata
            
            metadata = ShardMetadata(
                job_id=job_id,
                stage_id=stage_id,
                layer_names=list(request.layer_names),
                is_first_stage=getattr(request, "is_first_stage", False),
                is_last_stage=getattr(request, "is_last_stage", False),
            )
            
            shard = ModelShard(metadata=metadata, device=self._device)
            
            if request.model_state:
                shard.load_from_bytes(request.model_state)
            
            self._shards[job_id] = shard
            
            elapsed = time.time() - start
            logger.info(
                f"Loaded shard job={job_id} stage={stage_id} "
                f"params={shard.metadata.param_count}"
            )
            
            # Build loaded params info
            loaded_params = {}
            if shard.module is not None:
                for name, param in shard.module.named_parameters():
                    loaded_params[name] = TensorMetadata(
                        shape=list(param.shape),
                        dtype=str(param.dtype).split(".")[-1],
                        device=str(param.device),
                        numel=param.numel(),
                        size_bytes=param.numel() * param.element_size(),
                    )
            
            return LoadShardResponse(
                success=True,
                memory_used_bytes=shard.metadata.param_bytes,
                load_time=Duration(
                    seconds=int(elapsed),
                    nanos=int((elapsed % 1) * 1e9),
                ),
                loaded_params=loaded_params,
            )
            
        except Exception as e:
            logger.error(f"Failed to load shard: {e}")
            return LoadShardResponse(
                success=False,
                error_message=str(e),
            )
    
    def ExecuteCommand(
        self,
        request_iterator: Iterator[PipelineCommand],
        context: grpc.ServicerContext,
    ) -> Iterator[CommandResult]:
        """Execute pipeline commands."""
        del context
        
        for cmd in request_iterator:
            start = time.time()
            result = self._process_command(cmd)
            elapsed = time.time() - start
            
            yield CommandResult(
                success=result.get("success", True),
                output_data=result.get("output_data", b""),
                output_metadata=result.get("output_metadata"),
                execution_time=Duration(
                    seconds=0,
                    nanos=int(elapsed * 1e9),
                ),
            )
    
    def _process_command(self, cmd: PipelineCommand) -> dict[str, Any]:
        """Process a single pipeline command."""
        if cmd.HasField("forward"):
            return self._process_forward(cmd.forward)
        elif cmd.HasField("backward"):
            return self._process_backward(cmd.backward)
        elif cmd.HasField("sync"):
            return self._process_sync(cmd.sync)
        return {"success": True}
    
    def _process_forward(self, fwd: ForwardMicrobatch) -> dict[str, Any]:
        """Process forward microbatch."""
        job_id = fwd.job_id.uuid if fwd.HasField("job_id") else "default"
        shard = self._shards.get(job_id)
        
        if shard is None or shard.module is None:
            # Pass through mode
            return {"success": True, "output_data": fwd.activations}
        
        if not fwd.activations:
            return {"success": False, "error": "No input activations"}
        
        input_tensor = deserialize_tensor(fwd.activations, self._device)
        result = shard.forward(
            input_tensor=input_tensor,
            micro_batch_id=fwd.micro_batch_id,
        )
        
        return {
            "success": True,
            "output_data": serialize_tensor(result.output),
            "loss": result.loss,
        }
    
    def _process_backward(self, bwd: BackwardMicrobatch) -> dict[str, Any]:
        """Process backward microbatch."""
        job_id = bwd.job_id.uuid if bwd.HasField("job_id") else "default"
        shard = self._shards.get(job_id)
        
        if shard is None or shard.module is None:
            return {"success": True, "output_data": bwd.gradients}
        
        grad_output = None
        if bwd.gradients:
            grad_output = deserialize_tensor(bwd.gradients, self._device)
        
        result = shard.backward(
            grad_output=grad_output,
            micro_batch_id=bwd.micro_batch_id,
        )
        
        output_data = b""
        if result.grad_input is not None:
            output_data = serialize_tensor(result.grad_input)
        
        return {
            "success": True,
            "output_data": output_data,
            "grad_norms": result.grad_norms,
        }
    
    def _process_sync(self, sync: SyncGradients) -> dict[str, Any]:
        """Process gradient sync."""
        job_id = sync.job_id.uuid if sync.HasField("job_id") else "default"
        shard = self._shards.get(job_id)
        
        total_grad_bytes = 0
        if shard is not None:
            gradients = shard.get_gradients()
            for grad in gradients.values():
                total_grad_bytes += grad.numel() * grad.element_size()
        
        return {
            "success": True,
            "grad_bytes": total_grad_bytes,
        }
    
    def Heartbeat(
        self,
        request: HeartbeatRequest,
        context: grpc.ServicerContext,
    ) -> HeartbeatResponse:
        """Handle heartbeat."""
        del request, context
        return HeartbeatResponse(ack=True, commands=[])
    
    def StreamHeartbeat(
        self,
        request_iterator: Iterator[HeartbeatRequest],
        context: grpc.ServicerContext,
    ) -> Iterator[HeartbeatResponse]:
        """Stream heartbeats."""
        del context
        for _ in request_iterator:
            yield HeartbeatResponse(ack=True, commands=[])
```

### D20.7: P2P Service (`node/services/p2p.py`)

```python
# distensor/node/services/p2p.py
"""P2PService implementation for direct node-to-node communication."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Iterator

import grpc

from distensor.comm import make_version_header
from distensor.proto import (
    P2PAck,
    P2PTensorTransfer,
    TransferType,
)
from distensor.proto.services_pb2_grpc import P2PServiceServicer

if TYPE_CHECKING:
    from distensor.node.server import TensorBuffer

logger = logging.getLogger(__name__)


class P2PServiceImpl(P2PServiceServicer):
    """P2P service for direct node-to-node tensor transfers.
    
    Used for:
    - Pipeline parallel activation/gradient transfers
    - Tensor parallel AllReduce operations
    """
    
    def __init__(
        self,
        node_id: str,
        buffer: TensorBuffer,
    ) -> None:
        self._node_id = node_id
        self._buffer = buffer
    
    def TransferTensor(
        self,
        request: P2PTensorTransfer,
        context: grpc.ServicerContext,
    ) -> P2PAck:
        """Receive a tensor transfer from another node."""
        del context
        
        sync_id = request.sync_id
        transfer_type = request.transfer_type
        tensor_data = request.tensor_data
        
        if transfer_type == TransferType.TRANSFER_TYPE_ACTIVATION:
            self._buffer.store_activation(sync_id, tensor_data)
        elif transfer_type == TransferType.TRANSFER_TYPE_GRADIENT:
            self._buffer.store_gradient(sync_id, tensor_data)
        else:
            return P2PAck(
                version=make_version_header(),
                sync_id=sync_id,
                success=False,
            )
        
        return P2PAck(
            version=make_version_header(),
            sync_id=sync_id,
            success=True,
        )
    
    def AllReduceStream(
        self,
        request_iterator: Iterator[P2PTensorTransfer],
        context: grpc.ServicerContext,
    ) -> Iterator[P2PTensorTransfer]:
        """Bidirectional streaming for AllReduce operations."""
        del context
        
        for request in request_iterator:
            # In a real implementation, this would aggregate and reduce
            yield P2PTensorTransfer(
                version=make_version_header(),
                sync_id=request.sync_id,
                source_worker=self._node_id,
                target_worker=request.source_worker,
                tensor_data=request.tensor_data,
                metadata=request.metadata,
                transfer_type=TransferType.TRANSFER_TYPE_ALLREDUCE,
            )
```

### D20.8: Public API (`node/__init__.py`)

```python
# distensor/node/__init__.py
"""disTensor Node - Compute Execution Layer.

A compute node in the mesh that executes forward/backward passes
and participates in distributed training.

Example:
    from distensor.node import Node, NodeConfig
    
    node = Node(NodeConfig(hub_endpoint="localhost:50051"))
    node.start()
    node.wait_for_termination()
"""

from distensor.node.config import NodeConfig, ShardMetadata
from distensor.node.daemon import NodeDaemon
from distensor.node.server import Node, TensorBuffer, main
from distensor.node.shard import (
    BackwardResult,
    ForwardResult,
    ModelShard,
    deserialize_tensor,
    serialize_tensor,
)

__all__ = [
    "BackwardResult",
    "ForwardResult",
    "ModelShard",
    "Node",
    "NodeConfig",
    "NodeDaemon",
    "ShardMetadata",
    "TensorBuffer",
    "deserialize_tensor",
    "main",
    "serialize_tensor",
]
```

---

## Migration from Sandbox

| From (Sandbox) | To (Node) | Changes |
|----------------|-----------|---------|
| `sandbox/worker/server.py` | `distensor/node/server.py` | Renamed to `Node`, uses `NodeConfig` |
| `sandbox/worker/model_shard.py` | `distensor/node/shard.py` | Enhanced with better typing |
| `WorkerServiceImpl` | `ComputeServiceImpl` | Renamed, improved structure |
| `P2PServiceImpl` | Same name | Minor refactoring |

---

## Testing Strategy

### Unit Tests

1. **ModelShard:**
   - Load from bytes
   - Forward/backward execution
   - Gradient management

2. **TensorBuffer:**
   - Concurrent access
   - Timeout behavior

3. **Node:**
   - Server startup
   - Backend detection

### Integration Tests

1. **Hub Connection:**
   - Node registers with hub
   - Heartbeat keeps connection alive

2. **Shard Loading:**
   - Load shard via gRPC
   - Execute forward pass

3. **P2P Transfer:**
   - Transfer tensors between nodes

---

## Success Criteria

- [ ] `Node` class starts gRPC servers correctly
- [ ] Auto-detects compute backend (CUDA > MPS > CPU)
- [ ] Connects to hub and registers
- [ ] `ModelShard` executes forward/backward correctly
- [ ] P2P transfers work between nodes
- [ ] `NodeDaemon` handles reconnection
- [ ] `distensor-node` CLI works correctly

