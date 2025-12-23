"""disTensor Node - Compute Execution Layer.

A compute node in the mesh that executes forward/backward passes
and participates in distributed training.

Uses distensor.comm for:
- ClientManager for hub communication
- P2PManager for peer-to-peer tensor transfers with NAT traversal
- TLSConfig for secure connections
- Credentials for authentication

Example:
    from distensor.node import Node, NodeConfig

    node = Node(NodeConfig(hub_endpoint="localhost:50051"))
    node.start()
    node.wait_for_termination()

Example with TLS:
    from distensor.node import Node, NodeConfig

    config = NodeConfig.from_tls_paths(
        hub_endpoint="hub.distensor.io:443",
        ca_path="/path/to/ca.crt",
        api_key="your-api-key",
    )
    node = Node(config)
    node.start()
"""

from distensor.node.compute import (
    ComputeBackend,
    CPUBackend,
    CUDABackend,
    DeviceCapabilities,
    MPSBackend,
    detect_backend,
)
from distensor.node.config import NodeConfig, ShardMetadata
from distensor.node.daemon import NodeDaemon
from distensor.node.server import Node, TensorBuffer, main
from distensor.node.services import ComputeServiceImpl, P2PServiceImpl
from distensor.node.services.p2p import SyncEventLogger
from distensor.node.shard import (
    BackwardResult,
    ForwardResult,
    ModelShard,
    deserialize_tensor,
    serialize_tensor,
)

__all__ = [
    "BackwardResult",
    "CPUBackend",
    "CUDABackend",
    "ComputeBackend",
    "ComputeServiceImpl",
    "DeviceCapabilities",
    "ForwardResult",
    "MPSBackend",
    "ModelShard",
    "Node",
    "NodeConfig",
    "NodeDaemon",
    "P2PServiceImpl",
    "ShardMetadata",
    "SyncEventLogger",
    "TensorBuffer",
    "deserialize_tensor",
    "detect_backend",
    "main",
    "serialize_tensor",
]
