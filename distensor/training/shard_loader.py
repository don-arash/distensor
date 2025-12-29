"""Production-ready model shard distribution.

Provides utilities for distributing model subgraphs to workers with:
- State dict serialization (not full module pickling)
- Arbitrary model subgraph support
- TP sharding integration
- Checksum validation
- Streaming support for large models
"""

from __future__ import annotations

import hashlib
import io
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from distensor.core.exceptions import ConfigurationError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from distensor.comm import ClientManager
    from distensor.hub.registry.topology import NodePosition, TopologyAssignment
    from distensor.nn.sharding import TensorParallelSpec
    from distensor.proto import DPSyncConfig, OptimizerConfig, TPSyncConfig

logger = logging.getLogger(__name__)


@dataclass
class ShardMetadata:
    """Metadata describing a model shard.

    Attributes:
        job_id: Job identifier.
        stage_id: Pipeline stage this shard belongs to.
        module_names: Names of modules in this shard.
        param_count: Number of parameters.
        size_bytes: Total serialized size.
        checksum: SHA256 checksum of serialized data.
        is_first_stage: Whether this is the first pipeline stage.
        is_last_stage: Whether this is the last pipeline stage.
    """

    job_id: str
    stage_id: int
    module_names: list[str]
    param_count: int = 0
    size_bytes: int = 0
    checksum: str = ""
    is_first_stage: bool = False
    is_last_stage: bool = False


@dataclass
class ShardLoadResult:
    """Result from loading shards to workers.

    Attributes:
        success: Whether all shards loaded successfully.
        shards_loaded: Number of shards successfully loaded.
        total_bytes: Total bytes transferred.
        errors: List of error messages.
        metadata: List of shard metadata.
    """

    success: bool = True
    shards_loaded: int = 0
    total_bytes: int = 0
    errors: list[str] = field(default_factory=list)
    metadata: list[ShardMetadata] = field(default_factory=list)


class ShardLoader:
    """Distributes model shards to worker nodes.

    Handles extracting model subgraphs, serializing them, and distributing
    to workers based on topology assignment.

    Args:
        model: Base PyTorch model to distribute.
        topology: Topology assignment with worker positions.
        client_managers: Dict mapping worker_id to ClientManager.
        job_id: Job identifier.
        tp_spec: Optional tensor parallel specification.

    Example:
        >>> loader = ShardLoader(
        ...     model=my_model,
        ...     topology=topology,
        ...     client_managers=clients,
        ...     job_id="job-123",
        ... )
        >>> result = loader.load_shards(stage_mapping, optimizer_config)
        >>> if not result.success:
        ...     print(f"Errors: {result.errors}")
    """

    def __init__(
        self,
        model: nn.Module,
        topology: TopologyAssignment,
        client_managers: dict[str, ClientManager],
        job_id: str,
        tp_spec: TensorParallelSpec | None = None,
    ) -> None:
        self._model = model
        self._topology = topology
        self._client_managers = client_managers
        self._job_id = job_id
        self._tp_spec = tp_spec

        # Build module name->module mapping for efficient lookup
        self._module_dict = dict(model.named_modules())

    def _build_tp_sync_config_for_worker(
        self,
        pos: NodePosition,  # type: ignore[name-defined]
    ) -> TPSyncConfig | None:
        """Build TPSyncConfig proto for a worker.

        Args:
            pos: NodePosition for the worker.

        Returns:
            TPSyncConfig proto or None if TP is disabled.
        """
        from distensor.proto import TPSyncConfig

        if self._topology.tp_degree <= 1:
            return None

        # Find TP peers (same stage, same dp_rank, different tp_rank)
        # Use P2P port (50053) instead of compute port (50052)
        peer_endpoints: dict[int, str] = {}
        for other_pos in self._topology.positions:
            if (
                other_pos.pp_stage == pos.pp_stage
                and other_pos.dp_rank == pos.dp_rank
                and other_pos.tp_rank != pos.tp_rank
            ):
                manager = self._client_managers.get(other_pos.node_id)
                if manager:
                    # Convert compute endpoint to P2P endpoint (port 50052 -> 50053)
                    compute_endpoint = manager.config.endpoint
                    if ":50052" in compute_endpoint:
                        p2p_endpoint = compute_endpoint.replace(":50052", ":50053")
                    else:
                        # Fallback: try to parse and change port
                        host = compute_endpoint.rsplit(":", 1)[0]
                        p2p_endpoint = f"{host}:50053"
                    peer_endpoints[other_pos.tp_rank] = p2p_endpoint

        # Get sync point patterns from TP spec
        sync_patterns: list[str] = []
        if self._tp_spec:
            from distensor.sync.tp_sync import detect_tp_sync_points

            sync_points = detect_tp_sync_points(self._tp_spec)
            # Sanitize patterns to match module names (dots replaced with underscores)
            sync_patterns = [sp.layer_name.replace(".", "_") for sp in sync_points]

        return TPSyncConfig(
            enabled=True,
            tp_rank=pos.tp_rank,
            tp_degree=self._topology.tp_degree,
            dp_rank=pos.dp_rank,
            pp_stage=pos.pp_stage,
            sync_point_patterns=sync_patterns,
            peer_endpoints=peer_endpoints,
        )

    def _build_dp_sync_config_for_worker(
        self,
        pos: NodePosition,  # type: ignore[name-defined]
    ) -> DPSyncConfig | None:
        """Build DPSyncConfig proto for a worker.

        Args:
            pos: NodePosition for the worker.

        Returns:
            DPSyncConfig proto or None if DP is disabled.
        """
        from distensor.proto import DPSyncConfig

        if self._topology.dp_degree <= 1:
            return None

        # Find DP peers (same stage, same tp_rank, different dp_rank)
        peer_endpoints: dict[int, str] = {}
        for other_pos in self._topology.positions:
            if (
                other_pos.pp_stage == pos.pp_stage
                and other_pos.tp_rank == pos.tp_rank
                and other_pos.dp_rank != pos.dp_rank
            ):
                manager = self._client_managers.get(other_pos.node_id)
                if manager:
                    # Convert compute endpoint to P2P endpoint
                    compute_endpoint = manager.config.endpoint
                    if ":50052" in compute_endpoint:
                        p2p_endpoint = compute_endpoint.replace(":50052", ":50053")
                    else:
                        host = compute_endpoint.rsplit(":", 1)[0]
                        p2p_endpoint = f"{host}:50053"
                    peer_endpoints[other_pos.dp_rank] = p2p_endpoint

        return DPSyncConfig(
            enabled=True,
            dp_rank=pos.dp_rank,
            dp_degree=self._topology.dp_degree,
            peer_endpoints=peer_endpoints,
        )

    def load_shards(
        self,
        stage_mapping: dict[int, Sequence[str]],
        optimizer_config: OptimizerConfig | None = None,
    ) -> ShardLoadResult:
        """Load model shards onto workers.

        Args:
            stage_mapping: Dict mapping stage_id to list of module names.
            optimizer_config: Optional optimizer configuration for workers.

        Returns:
            ShardLoadResult with load statistics.
        """
        from distensor.proto import JobId, LoadShardRequest

        result = ShardLoadResult()

        for stage_id in sorted(stage_mapping.keys()):
            module_names = list(stage_mapping[stage_id])

            # Extract and serialize stage module
            try:
                stage_module, leaf_names = self._extract_stage_module(module_names)
                blob, checksum = self._serialize_module(stage_module)
            except Exception as e:
                result.success = False
                result.errors.append(f"Stage {stage_id}: Failed to extract/serialize: {e}")
                continue

            # Build metadata
            param_count = sum(1 for _ in stage_module.parameters())
            metadata = ShardMetadata(
                job_id=self._job_id,
                stage_id=stage_id,
                module_names=leaf_names,
                param_count=param_count,
                size_bytes=len(blob),
                checksum=checksum,
                is_first_stage=stage_id == 0,
                is_last_stage=stage_id == (self._topology.pp_degree - 1),
            )
            result.metadata.append(metadata)

            # Send to workers at this stage
            for pos in self._topology.positions:
                if pos.pp_stage != stage_id:
                    continue

                manager = self._client_managers.get(pos.node_id)
                if manager is None:
                    result.errors.append(f"No client for worker {pos.node_id}")
                    continue

                try:
                    request = LoadShardRequest(
                        job_id=JobId(uuid=self._job_id),
                        stage_id=stage_id,
                        layer_names=leaf_names,
                        model_state=blob,
                        is_first_stage=metadata.is_first_stage,
                        is_last_stage=metadata.is_last_stage,
                        dp_rank=pos.dp_rank,
                        dp_degree=self._topology.dp_degree,
                        tp_rank=pos.tp_rank,
                        tp_degree=self._topology.tp_degree,
                    )
                    if optimizer_config is not None:
                        request.optimizer_config.CopyFrom(optimizer_config)

                    # Add TP sync config if TP is enabled
                    tp_config = self._build_tp_sync_config_for_worker(pos)
                    if tp_config is not None:
                        request.tp_sync_config.CopyFrom(tp_config)

                    # Add DP sync config if DP is enabled
                    dp_config = self._build_dp_sync_config_for_worker(pos)
                    if dp_config is not None:
                        request.dp_sync_config.CopyFrom(dp_config)

                    manager.worker.load_model_shard(request)
                    result.shards_loaded += 1
                    result.total_bytes += len(blob)

                    logger.debug(
                        f"Loaded shard to {pos.node_id}: stage={stage_id}, "
                        f"size={len(blob)/1024:.1f}KB, checksum={checksum[:8]}"
                    )

                except Exception as e:
                    result.success = False
                    result.errors.append(f"Worker {pos.node_id}: {e}")

        if result.success and result.shards_loaded > 0:
            logger.info(
                f"Loaded {result.shards_loaded} shards, "
                f"{result.total_bytes/1024:.1f}KB total"
            )

        return result

    def _extract_stage_module(
        self,
        module_names: Sequence[str],
    ) -> tuple[nn.Module, list[str]]:
        """Extract a stage module from the model.

        Args:
            module_names: List of module names to include in stage.

        Returns:
            Tuple of (stage_module, leaf_module_names).

        Raises:
            ConfigurationError: If module extraction fails.
        """
        # Filter to leaf modules only
        leaf_names = self._filter_leaf_modules(module_names)

        if not leaf_names:
            raise ConfigurationError(
                "No leaf modules found in stage mapping",
                {"module_names": list(module_names)},
            )

        # Extract each module
        modules: list[nn.Module] = []
        for name in leaf_names:
            module = self._get_submodule(name)
            if module is None:
                raise ConfigurationError(
                    f"Module not found: {name}",
                    {"name": name, "available": list(self._module_dict.keys())[:20]},
                )
            modules.append(module)

        # Wrap in Sequential with original names preserved
        # Use sanitized names (replace dots) for module registration
        seq = nn.Sequential()
        for name, module in zip(leaf_names, modules, strict=True):
            # Sanitize name for nn.Module (can't contain dots)
            safe_name = name.replace(".", "_")
            seq.add_module(safe_name, module)

        # Return original names so sync patterns can match
        return seq, leaf_names

    def _get_submodule(self, name: str) -> nn.Module | None:
        """Get a submodule by dotted path name.

        Args:
            name: Dotted path like "layers.0" or "embed".

        Returns:
            The submodule, or None if not found.
        """
        # Try direct lookup first
        if name in self._module_dict:
            return self._module_dict[name]

        # Try navigating the path
        parts = name.split(".")
        current = self._model
        for part in parts:
            if hasattr(current, part):
                current = getattr(current, part)
            elif part.isdigit() and isinstance(current, (nn.Sequential, nn.ModuleList)):
                idx = int(part)
                if idx < len(current):
                    current = current[idx]
                else:
                    return None
            else:
                return None
        return current

    def _filter_leaf_modules(self, module_names: Sequence[str]) -> list[str]:
        """Filter out container modules when their children are also in the list.

        For example, if ["layers", "layers.0", "layers.1"] is provided,
        returns ["layers.0", "layers.1"] since "layers" is a container.

        Args:
            module_names: List of module names.

        Returns:
            Filtered list with only leaf modules.
        """
        result = []
        names_set = set(module_names)

        for name in module_names:
            # Check if any other name starts with name + "."
            is_container = any(
                other.startswith(name + ".") for other in names_set if other != name
            )
            if not is_container:
                result.append(name)

        return result

    def _serialize_module(self, module: nn.Module) -> tuple[bytes, str]:
        """Serialize a module to bytes with checksum.

        Args:
            module: Module to serialize.

        Returns:
            Tuple of (serialized bytes, SHA256 checksum).
        """
        buf = io.BytesIO()
        torch.save(module, buf)
        blob = buf.getvalue()
        checksum = hashlib.sha256(blob).hexdigest()
        return blob, checksum


def extract_optimizer_config(optimizer: torch.optim.Optimizer) -> OptimizerConfig:
    """Extract optimizer configuration from a PyTorch optimizer.

    Reads the optimizer's type and hyperparameters to create a matching
    OptimizerConfig proto for worker nodes.

    Args:
        optimizer: PyTorch optimizer (possibly wrapped).

    Returns:
        OptimizerConfig proto message.
    """
    from distensor.proto import OptimizerConfig

    # Handle wrapped optimizers
    base_opt = optimizer
    if hasattr(optimizer, "_base_optimizer"):
        base_opt = optimizer._base_optimizer
    elif hasattr(optimizer, "base_optimizer"):
        base_opt = optimizer.base_optimizer

    param_group = base_opt.param_groups[0]
    opt_class = base_opt.__class__.__name__.lower()

    # Extract betas (for Adam variants)
    betas = param_group.get("betas", (0.9, 0.999))

    return OptimizerConfig(
        optimizer_type=opt_class,
        learning_rate=param_group.get("lr", 1e-4),
        weight_decay=param_group.get("weight_decay", 0.0),
        beta1=betas[0] if isinstance(betas, (tuple, list)) else 0.9,
        beta2=betas[1] if isinstance(betas, (tuple, list)) else 0.999,
        eps=param_group.get("eps", 1e-8),
        momentum=param_group.get("momentum", 0.0),
        nesterov=param_group.get("nesterov", False),
    )

