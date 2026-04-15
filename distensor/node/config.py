"""Node configuration."""

from dataclasses import dataclass, field
from pathlib import Path

from distensor.comm import P2PConfig, TLSConfig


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
        gpu_type: GPU type name (e.g., "A100", "M2", "RTX4090").
        gpu_memory_gb: Total GPU memory in GB (reported to hub for allocation).
        gpu_memory_fraction: Fraction of GPU memory to use (0.0-1.0).
        max_shard_memory_gb: Maximum memory for model shards.
        heartbeat_interval_seconds: Interval between heartbeats to hub.
        reconnect_interval_seconds: Interval between reconnect attempts.
        max_reconnect_attempts: Maximum reconnection attempts (0 = unlimited).
        tls_config: TLS configuration for secure connections.
        p2p_config: P2P networking configuration with NAT traversal.
        api_key: API key for authentication (or use DISTENSOR_API_KEY env).
        region: Geographic region for node placement.
        labels: Custom labels for node metadata.
        advertise_host: Hostname/IP the worker registers with the hub. Use this
            when the worker's local hostname is not reachable from the hub or
            from peer workers (e.g. behind NAT, container bridges, port-mapped
            into the host). Defaults to ``DISTENSOR_NODE_HOST`` / ``HOSTNAME``.
        advertise_port: Compute-service port advertised to the hub. Use this
            when the container's internal ``port`` is remapped to a different
            external port (e.g. ``-p 50156:50052``). Defaults to ``port``.
        advertise_p2p_port: P2P-service port advertised to the hub. Defaults
            to ``p2p_port``.
    """

    hub_endpoint: str = "localhost:50051"
    node_id: str | None = None
    port: int = 50052
    p2p_port: int = 50053
    device: str = "auto"
    device_index: int = 0
    gpu_type: str = "unknown"
    gpu_memory_gb: float = 0.0
    gpu_memory_fraction: float = 0.9
    max_shard_memory_gb: float = 0.0  # 0 = auto
    heartbeat_interval_seconds: float = 10.0
    reconnect_interval_seconds: float = 5.0
    max_reconnect_attempts: int = 0  # 0 = unlimited
    tls_config: TLSConfig | None = None
    p2p_config: P2PConfig | None = None
    api_key: str | None = None
    region: str = "unknown"
    labels: dict[str, str] = field(default_factory=dict)
    advertise_host: str | None = None
    advertise_port: int | None = None
    advertise_p2p_port: int | None = None

    @property
    def insecure(self) -> bool:
        """Check if connection should be insecure (no TLS)."""
        return self.tls_config is None

    def get_tls_config(self) -> TLSConfig | None:
        """Get TLS config, building from legacy paths if needed."""
        return self.tls_config

    @classmethod
    def from_tls_paths(
        cls,
        hub_endpoint: str,
        cert_path: str | None = None,
        ca_path: str | None = None,
        **kwargs,
    ) -> "NodeConfig":
        """Create config from TLS certificate paths.

        Args:
            hub_endpoint: Hub address.
            cert_path: Path to client certificate.
            ca_path: Path to CA certificate.
            **kwargs: Additional NodeConfig arguments.

        Returns:
            NodeConfig with TLS configured.
        """
        tls_config = None
        if cert_path or ca_path:
            tls_config = TLSConfig(
                root_certs_path=Path(ca_path) if ca_path else None,
                certificate_chain_path=Path(cert_path) if cert_path else None,
            )
        return cls(hub_endpoint=hub_endpoint, tls_config=tls_config, **kwargs)


@dataclass
class ShardMetadata:
    """Metadata for a loaded model shard.

    Attributes:
        job_id: Job this shard belongs to.
        stage_id: Pipeline stage ID.
        dp_rank: Data parallel rank for this shard.
        tp_rank: Tensor parallel rank for this shard.
        pp_stage: Pipeline stage index for this shard (mirrors stage_id).
        layer_names: Names of layers in this shard.
        param_count: Number of parameters.
        param_bytes: Size in bytes.
        is_first_stage: Whether this is the first pipeline stage.
        is_last_stage: Whether this is the last pipeline stage.

    Example:
        >>> from distensor.node.config import ShardMetadata
        >>> meta = ShardMetadata(job_id="job-1", stage_id=0, layer_names=["layer1"])
        >>> meta.stage_id
        0
    """

    job_id: str = ""
    stage_id: int = 0
    dp_rank: int = 0
    tp_rank: int = 0
    pp_stage: int = 0
    layer_names: list[str] = field(default_factory=list)
    param_count: int = 0
    param_bytes: int = 0
    is_first_stage: bool = False
    is_last_stage: bool = False


@dataclass
class TPSyncConfig:
    """Configuration for tensor parallel synchronization on a node.

    Carries the P2P peer endpoints needed by the worker to construct a
    ``TPSyncExecutor``. The actual sync points are baked into the FX graph
    as ``tp_allreduce`` / ``tp_allgather`` call_function nodes by
    ``StageCompiler.apply_tp_sharding`` and bound to the executor at runtime
    by ``wire_tp_executor``.

    Attributes:
        enabled: Whether TP sync is enabled (True when tp_degree > 1).
        tp_rank: This node's rank within the TP group.
        tp_degree: Total number of workers in the TP group.
        dp_rank: Data parallel rank (for identifying TP group).
        pp_stage: Pipeline stage (for identifying TP group).
        peer_endpoints: Mapping of tp_rank to P2P endpoint for each peer.
        peer_public_endpoints: Mapping of tp_rank to STUN-discovered public endpoint.
    """

    enabled: bool = False
    tp_rank: int = 0
    tp_degree: int = 1
    dp_rank: int = 0
    pp_stage: int = 0
    peer_endpoints: dict[int, str] = field(default_factory=dict)
    peer_public_endpoints: dict[int, str] = field(default_factory=dict)


@dataclass
class OptimizerSpec:
    """Optimizer specification for a model shard.

    Allows each node to create a matching local optimizer for its shard,
    using the same algorithm and hyperparameters as specified by the user.

    Supported optimizer types:
        - "adam": torch.optim.Adam
        - "adamw": torch.optim.AdamW
        - "sgd": torch.optim.SGD
        - "lamb": Custom LAMB optimizer (if available)

    Attributes:
        optimizer_type: Type of optimizer ("adam", "adamw", "sgd").
        learning_rate: Base learning rate.
        weight_decay: Weight decay (L2 regularization).
        betas: Tuple of (beta1, beta2) for Adam variants.
        eps: Epsilon for numerical stability.
        momentum: Momentum for SGD.
        nesterov: Whether to use Nesterov momentum for SGD.
        extra_params: Additional optimizer-specific parameters.
    """

    optimizer_type: str = "adamw"
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    momentum: float = 0.0
    nesterov: bool = False
    extra_params: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_proto(cls, config) -> "OptimizerSpec":
        """Create from OptimizerConfig proto message.

        Args:
            config: OptimizerConfig proto message.

        Returns:
            OptimizerSpec instance.
        """
        return cls(
            optimizer_type=config.optimizer_type or "adamw",
            learning_rate=config.learning_rate or 1e-4,
            weight_decay=config.weight_decay,
            betas=(config.beta1 or 0.9, config.beta2 or 0.999),
            eps=config.eps or 1e-8,
            momentum=config.momentum,
            nesterov=config.nesterov,
            extra_params=dict(config.extra_params) if config.extra_params else {},
        )

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "optimizer_type": self.optimizer_type,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "betas": list(self.betas),
            "eps": self.eps,
            "momentum": self.momentum,
            "nesterov": self.nesterov,
            "extra_params": self.extra_params,
        }


@dataclass
class DPSyncConfig:
    """Configuration for data parallel gradient synchronization.

    Each node with the same (tp_rank, pp_stage) but different dp_rank
    must sync gradients before applying optimizer updates.

    Attributes:
        dp_rank: This node's data parallel rank.
        dp_degree: Total number of DP replicas.
        peer_endpoints: Mapping of dp_rank to P2P endpoint for gradient sync.
        allreduce_algorithm: Algorithm for collective operations (e.g., "ring", "tree").
        optimizer_strategy: Optimizer strategy ("dp", "zero1", "zero2", "zero3").
    """

    dp_rank: int = 0
    dp_degree: int = 1
    peer_endpoints: dict[int, str] = field(default_factory=dict)
    allreduce_algorithm: str = "ring"
    optimizer_strategy: str = "dp"

    @property
    def requires_sync(self) -> bool:
        """Check if gradient sync is required (dp_degree > 1)."""
        return self.dp_degree > 1

    @property
    def is_zero(self) -> bool:
        """Check if using a ZeRO optimizer strategy."""
        return self.optimizer_strategy in ("zero1", "zero2", "zero3")
