"""disTensor Hub - Orchestration Layer.

The hub is the central control plane for distributed training. It manages
node registration, job lifecycle, and topology assignment.

Relationship to disTensor Cloud:
    The hub is the authoritative, gRPC-based control plane that workers
    talk to directly (registration and heartbeats). The cloud API provides
    HTTP dashboards, allocations, and billing by reading hub-backed state
    from Redis/Postgres. Training can continue even if the cloud API is
    unavailable, but the hub is on the critical training path.

Example:
    Basic hub startup::

        from distensor.hub import Hub, HubConfig

        hub = Hub(HubConfig(port=50051))
        hub.start()
        hub.wait_for_termination()

    With TLS::

        from pathlib import Path
        from distensor.hub import Hub, HubConfig, TLSConfig

        tls = TLSConfig(
            private_key_path=Path("/path/to/key.pem"),
            certificate_chain_path=Path("/path/to/cert.pem"),
        )
        hub = Hub(HubConfig(port=50051, tls_config=tls))

    Communicating with nodes::

        from distensor.hub import Hub, HubConfig, NodeInfo

        hub = Hub(HubConfig(port=50051, auth_required=False))
        hub.register_node(NodeInfo(node_id="node1", endpoint="localhost:50060"))

        # Get a ClientManager for the node
        client = hub.get_node_client("node1")
        if client:
            response = client.worker.heartbeat(HeartbeatRequest())
"""

from distensor.comm.grpc_client import ClientConfig, ClientManager
from distensor.comm.security import TLSConfig
from distensor.hub.config import HubConfig, NodeInfo
from distensor.hub.connections import NodeConnectionPool
from distensor.hub.planner import (
    BatchRecommendation,
    ModelSpecs,
    PlacementMapping,
    PlannerResult,
    format_planner_result,
    plan_parallelism,
)
from distensor.hub.registry.jobs import JobRecord, JobRegistry, JobState
from distensor.hub.registry.nodes import NodeRegistry
from distensor.hub.registry.topology import (
    NodePosition,
    TopologyAssignment,
    TopologyRegistry,
)
from distensor.hub.server import Hub, main

__all__ = [
    "BatchRecommendation",
    "ClientConfig",
    "ClientManager",
    "Hub",
    "HubConfig",
    "JobRecord",
    "JobRegistry",
    "JobState",
    "ModelSpecs",
    "NodeConnectionPool",
    "NodeInfo",
    "NodePosition",
    "NodeRegistry",
    "PlacementMapping",
    "PlannerResult",
    "TLSConfig",
    "TopologyAssignment",
    "TopologyRegistry",
    "format_planner_result",
    "main",
    "plan_parallelism",
]
