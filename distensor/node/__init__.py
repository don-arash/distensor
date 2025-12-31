"""disTensor Node - Compute Execution Layer.

A compute node in the mesh that executes forward/backward passes
and participates in distributed training.

Uses distensor.comm for:

- ClientManager for hub communication
- P2PManager for peer-to-peer tensor transfers with NAT traversal
- TLSConfig for secure connections
- Credentials for authentication

Example:
    >>> from distensor.node import Node, NodeConfig
    >>> node = Node(NodeConfig(hub_endpoint="localhost:50051"))
    >>> node.start()
    >>> node.wait_for_termination()

Example with TLS:
    >>> from distensor.node import Node, NodeConfig
    >>> config = NodeConfig.from_tls_paths(
    ...     hub_endpoint="hub.distensor.io:443",
    ...     ca_path="/path/to/ca.crt",
    ...     api_key="your-api-key",
    ... )
    >>> node = Node(config)
    >>> node.start()
"""

from distensor.node.compute import (
    BackendCapabilities,
    ComputeBackend,
    CPUBackend,
    CUDABackend,
    DeviceCapabilities,
    MPSBackend,
    cuda_available,
    cuda_device_count,
    detect_backend,
    list_available_backends,
    mps_available,
)
from distensor.node.config import (
    DPSyncConfig,
    NodeConfig,
    OptimizerSpec,
    ShardMetadata,
    TPSyncConfig,
)
from distensor.node.daemon import NodeDaemon
from distensor.node.server import Node, TensorBuffer, main
from distensor.node.services import ComputeServiceImpl, P2PServiceImpl
from distensor.node.services.p2p import SyncEventLogger
from distensor.node.shard import (
    BackwardResult,
    ForwardResult,
    ModelShard,
    OptimizerStepResult,
    deserialize_tensor,
    serialize_tensor,
)

__all__ = [
    "BackendCapabilities",
    "BackwardResult",
    "CPUBackend",
    "CUDABackend",
    "ComputeBackend",
    "ComputeServiceImpl",
    "DPSyncConfig",
    "DeviceCapabilities",
    "ForwardResult",
    "MPSBackend",
    "ModelShard",
    "Node",
    "NodeConfig",
    "NodeDaemon",
    "OptimizerSpec",
    "OptimizerStepResult",
    "P2PServiceImpl",
    "ShardMetadata",
    "SyncEventLogger",
    "TPSyncConfig",
    "TensorBuffer",
    "cuda_available",
    "cuda_device_count",
    "deserialize_tensor",
    "detect_backend",
    "list_available_backends",
    "main",
    "mps_available",
    "serialize_tensor",
]
