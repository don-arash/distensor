"""Hub configuration."""

import time
from dataclasses import dataclass, field
from typing import Any

from distensor.comm.security import TLSConfig


@dataclass(frozen=True)
class HubConfig:
    """Configuration for the disTensor hub.

    Attributes:
        port: Port to listen on for gRPC connections.
        host: Host address to bind to.
        max_workers: Maximum gRPC thread pool workers.
        auth_required: Whether API key authentication is required.
        auth_validator: Custom auth validator (for cloud integration).
        node_timeout_seconds: Time before marking node as stale.
        heartbeat_interval_seconds: Expected heartbeat frequency from nodes.
        metrics_port: Port for Prometheus metrics (0 to disable).
        enable_reflection: Enable gRPC reflection for debugging.
        tls_config: TLS configuration for secure connections.
        platform_webhook_url: URL for platform event webhooks.
        platform_api_key: API key for platform integration.
        enforce_version_match: Require exact distensor version match for nodes.
        enforce_protocol_version: Require protocol version compatibility.
        database_url: PostgreSQL URL for HybridNodeRegistry (None = in-memory).
        redis_url: Redis URL for HybridNodeRegistry (None = in-memory).

    Example:
        >>> from distensor.hub import HubConfig
        >>> config = HubConfig(port=50051, auth_required=False)
        >>> config.port
        50051
    """

    port: int = 50051
    host: str = "0.0.0.0"
    max_workers: int = 10
    auth_required: bool = True
    auth_validator: Any | None = None  # Callable[[str], tuple[bool, str]]
    node_timeout_seconds: float = 30.0
    heartbeat_interval_seconds: float = 10.0
    metrics_port: int = 9090
    enable_reflection: bool = False
    tls_config: TLSConfig | None = None
    platform_webhook_url: str | None = None
    platform_api_key: str | None = None
    enforce_version_match: bool = True  # Exact distensor version match (cloud_v1 default)
    enforce_protocol_version: bool = True  # Protocol compatibility check
    # Cloud storage - when set, uses HybridNodeRegistry (Redis + Postgres)
    # When None, uses in-memory NodeRegistry (for development/testing)
    database_url: str | None = None
    redis_url: str | None = None

    @property
    def use_hybrid_registry(self) -> bool:
        """Check if cloud storage is configured for HybridNodeRegistry.

        Example:
            >>> from distensor.hub import HubConfig
            >>> HubConfig(
            ...     database_url="postgresql://user:pass@localhost:5432/distensor",
            ...     redis_url="redis://localhost:6379/0",
            ... ).use_hybrid_registry
            True
        """
        return self.database_url is not None and self.redis_url is not None


@dataclass
class NodeInfo:
    """Information about a connected compute node.

    Attributes:
        node_id: Unique identifier for the node.
        endpoint: gRPC endpoint address (host:port).
        p2p_endpoint: P2P endpoint for direct node communication.
        gpu_type: Type of GPU (e.g., "A100", "RTX4090", "M2").
        gpu_memory_gb: Available GPU memory in gigabytes.
        compute_backend: Backend type ("cuda", "mps", "cpu").
        region: Geographic region.
        status: Current node status.
        last_heartbeat: Timestamp of last heartbeat.
        capabilities: Additional capability flags.
        distensor_version: disTensor package version reported by the node.
        protocol_version: Protocol version reported by the node.

    Example:
        >>> from distensor.hub import NodeInfo
        >>> node = NodeInfo(node_id="node-1", endpoint="localhost:50060", gpu_type="A100")
        >>> node.node_id
        'node-1'
    """

    node_id: str
    endpoint: str
    p2p_endpoint: str = ""
    gpu_type: str = "unknown"
    gpu_memory_gb: float = 0.0
    compute_backend: str = "cpu"
    region: str = "unknown"
    status: str = "idle"
    last_heartbeat: float = field(default_factory=time.time)
    capabilities: dict[str, str] = field(default_factory=dict)
    distensor_version: str = ""
    protocol_version: int = 0
    public_endpoint: str = ""
