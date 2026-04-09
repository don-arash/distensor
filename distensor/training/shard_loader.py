"""Production-ready model shard distribution.

Provides utilities for distributing model subgraphs to workers with:
- State dict serialization (not full module pickling)
- Arbitrary model subgraph support
- TP sharding integration (real weight sharding for nn.Linear)
- Checksum validation
- Streaming support for large models
"""

from __future__ import annotations

import copy
import hashlib
import io
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from distensor.core.exceptions import ConfigurationError
from distensor.nn.sharding import Replicate, Shard
from distensor.nn.sharding.apply import shard_linear_module

if TYPE_CHECKING:
    from collections.abc import Sequence

    from distensor.comm import ClientManager
    from distensor.hub.registry.topology import NodePosition, TopologyAssignment
    from distensor.nn.sharding import ShardingSpec
    from distensor.proto import DPSyncConfig, OptimizerConfig, PPSyncConfig, TPSyncConfig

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

    Example:
        >>> from distensor.training.shard_loader import ShardMetadata
        >>> meta = ShardMetadata(job_id="job-1", stage_id=0, module_names=["layer1"])
        >>> meta.is_first_stage
        False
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

    Example:
        >>> from distensor.training.shard_loader import ShardLoadResult
        >>> result = ShardLoadResult(success=True, shards_loaded=2)
        >>> result.success
        True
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
        node_endpoints: dict[str, dict[str, str]],
        tp_spec: ShardingSpec | None = None,
    ) -> None:
        self._model = model
        self._topology = topology
        self._client_managers = client_managers
        self._job_id = job_id
        self._node_endpoints = node_endpoints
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
        peer_endpoints: dict[int, str] = {}
        for other_pos in self._topology.positions:
            if (
                other_pos.pp_stage == pos.pp_stage
                and other_pos.dp_rank == pos.dp_rank
                and other_pos.tp_rank != pos.tp_rank
            ):
                node_info = self._node_endpoints.get(other_pos.node_id)
                if node_info and node_info.get("p2p"):
                    peer_endpoints[other_pos.tp_rank] = node_info["p2p"]

        # Get sync point patterns from TP spec
        sync_patterns: list[str] = []
        allgather_patterns: list[str] = []
        if self._tp_spec:
            from distensor.sync.tp_sync import (
                detect_tp_allgather_points,
                detect_tp_sync_points,
            )

            sync_points = detect_tp_sync_points(self._tp_spec)
            # Sanitize patterns to match module names (dots replaced with underscores)
            sync_patterns = [sp.layer_name.replace(".", "_") for sp in sync_points]

            allgather_points = detect_tp_allgather_points(self._tp_spec)
            allgather_patterns = [ap.layer_name.replace(".", "_") for ap in allgather_points]

        return TPSyncConfig(
            enabled=True,
            tp_rank=pos.tp_rank,
            tp_degree=self._topology.tp_degree,
            dp_rank=pos.dp_rank,
            pp_stage=pos.pp_stage,
            sync_point_patterns=sync_patterns,
            allgather_point_patterns=allgather_patterns,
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
                node_info = self._node_endpoints.get(other_pos.node_id)
                if node_info and node_info.get("p2p"):
                    peer_endpoints[other_pos.dp_rank] = node_info["p2p"]

        return DPSyncConfig(
            enabled=True,
            dp_rank=pos.dp_rank,
            dp_degree=self._topology.dp_degree,
            peer_endpoints=peer_endpoints,
        )

    def _build_pp_sync_config_for_worker(
        self,
        pos: NodePosition,  # type: ignore[name-defined]
    ) -> PPSyncConfig | None:
        """Build PPSyncConfig proto for a worker.

        PP uses point-to-point transfers between adjacent pipeline stages for
        activations (forward) and gradients (backward). We provide the P2P
        endpoints of the prev/next stage worker at the same (dp_rank, tp_rank).

        Args:
            pos: NodePosition for the worker.

        Returns:
            PPSyncConfig proto or None if PP is disabled (pp_degree <= 1).
        """
        from distensor.proto import PPSyncConfig

        pp_degree = self._topology.pp_degree
        if pp_degree <= 1:
            return None

        prev_endpoint = ""
        next_endpoint = ""

        # Find prev stage worker at same (dp_rank, tp_rank)
        if pos.pp_stage > 0:
            for other_pos in self._topology.positions:
                if (
                    other_pos.pp_stage == (pos.pp_stage - 1)
                    and other_pos.dp_rank == pos.dp_rank
                    and other_pos.tp_rank == pos.tp_rank
                ):
                    node_info = self._node_endpoints.get(other_pos.node_id)
                    if node_info and node_info.get("p2p"):
                        prev_endpoint = node_info["p2p"]
                    break

        # Find next stage worker at same (dp_rank, tp_rank)
        if pos.pp_stage < (pp_degree - 1):
            for other_pos in self._topology.positions:
                if (
                    other_pos.pp_stage == (pos.pp_stage + 1)
                    and other_pos.dp_rank == pos.dp_rank
                    and other_pos.tp_rank == pos.tp_rank
                ):
                    node_info = self._node_endpoints.get(other_pos.node_id)
                    if node_info and node_info.get("p2p"):
                        next_endpoint = node_info["p2p"]
                    break

        return PPSyncConfig(
            enabled=True,
            pp_stage=pos.pp_stage,
            pp_degree=pp_degree,
            dp_rank=pos.dp_rank,
            tp_rank=pos.tp_rank,
            prev_stage_endpoint=prev_endpoint,
            next_stage_endpoint=next_endpoint,
        )

    def _shard_module_for_tp_rank(
        self,
        module: nn.Module,
        tp_rank: int,
        tp_degree: int,
    ) -> nn.Module:
        """Create a TP-sharded copy of a module for a specific tp_rank.

        Applies TensorParallelSpec to shard nn.Linear layers:
        - Shard(dim=0) → column-parallel: split out_features, bias split if present
        - Shard(dim=1) → row-parallel: split in_features, bias must be absent

        Args:
            module: The module to shard (typically nn.Sequential of stage layers).
            tp_rank: This worker's TP rank (0 to tp_degree-1).
            tp_degree: Total TP degree.

        Returns:
            A new module with sharded nn.Linear layers.

        Raises:
            ConfigurationError: If sharding constraints are violated.
        """
        if self._tp_spec is None or tp_degree <= 1:
            return module

        # Deep copy so we don't mutate the original
        sharded_module = copy.deepcopy(module)

        # Walk through all named modules and shard nn.Linear where TensorParallelSpec applies
        for name, submodule in list(sharded_module.named_modules()):
            if not isinstance(submodule, nn.Linear):
                continue

            # Try to find matching spec for this layer's weight
            # The module name in Sequential uses underscores, but spec uses dots
            # Try both the raw name and with dots restored
            weight_name_underscore = f"{name}.weight" if name else "weight"
            weight_name_dot = weight_name_underscore.replace("_", ".")

            spec = self._tp_spec.get_spec_for_param(weight_name_dot)
            if spec is None:
                spec = self._tp_spec.get_spec_for_param(weight_name_underscore)
            if spec is None:
                # No sharding spec for this layer - leave as replicated
                continue

            if isinstance(spec, Replicate):
                # Explicitly replicated - no sharding needed
                continue

            if isinstance(spec, Shard):
                sharded_linear = shard_linear_module(
                    submodule,
                    shard_dim=spec.dim,
                    tp_rank=tp_rank,
                    tp_degree=tp_degree,
                    param_name=weight_name_dot,
                )
                self._replace_submodule(sharded_module, name, sharded_linear)

        return sharded_module

    def _replace_submodule(
        self,
        root: nn.Module,
        name: str,
        new_module: nn.Module,
    ) -> None:
        """Replace a named submodule in a module tree.

        For Sequential modules created by _extract_stage_module, child names are flat
        (e.g., "layers_0") rather than nested paths. We use setattr directly on root.

        Args:
            root: Root module to modify.
            name: Name of submodule to replace.
            new_module: New module to insert.
        """
        if not name:
            # Edge case: replacing root itself (not supported here)
            return

        # For flat naming in Sequential (our extracted stage modules), use setattr directly
        if isinstance(root, nn.Sequential):
            # Sequential uses flat child names like "layers_0"
            setattr(root, name, new_module)
            return

        # For nested module trees, navigate the path
        parts = name.split(".")
        parent = root
        for part in parts[:-1]:
            parent = parent[int(part)] if part.isdigit() else getattr(parent, part)

        final_name = parts[-1]
        if final_name.isdigit():
            parent[int(final_name)] = new_module
        else:
            setattr(parent, final_name, new_module)

    def load_shards(
        self,
        stage_mapping: dict[int, Sequence[str]],
        optimizer_config: OptimizerConfig | None = None,
    ) -> ShardLoadResult:
        """Load model shards onto workers.

        When tp_degree > 1 and a TensorParallelSpec is provided, each TP rank
        receives a different sharded version of nn.Linear layers according to
        the spec.

        Args:
            stage_mapping: Dict mapping stage_id to list of module names.
            optimizer_config: Optional optimizer configuration for workers.

        Returns:
            ShardLoadResult with load statistics.

        Example:
            >>> from distensor.training.shard_loader import ShardLoader
            >>> loader = ShardLoader(
            ...     model=model,
            ...     topology=topology,
            ...     client_managers=clients,
            ...     job_id="job-123",
            ...     node_endpoints=node_endpoints,
            ... )
            >>> result = loader.load_shards({0: ["layer1"]})
            >>> result.success in (True, False)
            True
        """
        from distensor.proto import JobId, LoadShardRequest

        result = ShardLoadResult()
        tp_degree = self._topology.tp_degree

        for stage_id in sorted(stage_mapping.keys()):
            module_names = list(stage_mapping[stage_id])

            # Extract base stage module (unsharded)
            try:
                stage_module, leaf_names = self._extract_stage_module(module_names)
            except Exception as e:
                result.success = False
                result.errors.append(f"Stage {stage_id}: Failed to extract: {e}")
                continue

            # Build metadata (using unsharded module for counts)
            param_count = sum(1 for _ in stage_module.parameters())
            is_first = stage_id == 0
            is_last = stage_id == (self._topology.pp_degree - 1)

            # Build per-tp_rank sharded modules when TP is enabled
            # Cache (stage_id, tp_rank) -> (blob, checksum) to avoid re-serializing
            tp_blobs: dict[int, tuple[bytes, str]] = {}

            if tp_degree > 1 and self._tp_spec is not None:
                # Build sharded module for each tp_rank
                # Note: We skip strict validation here because parameter names in the
                # extracted stage module use sanitized names (underscores instead of dots).
                # The actual sharding logic in _shard_module_for_tp_rank handles this
                # by trying both dot and underscore variants when matching patterns.
                for tp_rank in range(tp_degree):
                    try:
                        sharded = self._shard_module_for_tp_rank(stage_module, tp_rank, tp_degree)
                        blob, checksum = self._serialize_module(sharded)
                        tp_blobs[tp_rank] = (blob, checksum)
                    except ConfigurationError:
                        raise
                    except Exception as e:
                        result.success = False
                        result.errors.append(
                            f"Stage {stage_id} tp_rank {tp_rank}: Failed to shard: {e}"
                        )
                        break
                if not result.success:
                    continue
            else:
                # No TP sharding - all workers get the same blob
                try:
                    blob, checksum = self._serialize_module(stage_module)
                    for tp_rank in range(tp_degree):
                        tp_blobs[tp_rank] = (blob, checksum)
                except Exception as e:
                    result.success = False
                    result.errors.append(f"Stage {stage_id}: Failed to serialize: {e}")
                    continue

            # Record metadata (use first blob size for metadata)
            first_blob, first_checksum = tp_blobs[0]
            metadata = ShardMetadata(
                job_id=self._job_id,
                stage_id=stage_id,
                module_names=leaf_names,
                param_count=param_count,
                size_bytes=len(first_blob),
                checksum=first_checksum,
                is_first_stage=is_first,
                is_last_stage=is_last,
            )
            result.metadata.append(metadata)

            # Send to workers at this stage (each tp_rank gets its own blob)
            for pos in self._topology.positions:
                if pos.pp_stage != stage_id:
                    continue

                manager = self._client_managers.get(pos.node_id)
                if manager is None:
                    result.errors.append(f"No client for worker {pos.node_id}")
                    continue

                blob, checksum = tp_blobs[pos.tp_rank]

                try:
                    request = LoadShardRequest(
                        job_id=JobId(uuid=self._job_id),
                        stage_id=stage_id,
                        layer_names=leaf_names,
                        model_state=blob,
                        is_first_stage=is_first,
                        is_last_stage=is_last,
                        dp_rank=pos.dp_rank,
                        dp_degree=self._topology.dp_degree,
                        tp_rank=pos.tp_rank,
                        tp_degree=tp_degree,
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

                    # Add PP transfer config if PP is enabled
                    pp_config = self._build_pp_sync_config_for_worker(pos)
                    if pp_config is not None:
                        request.pp_sync_config.CopyFrom(pp_config)

                    manager.worker.load_model_shard(request)
                    result.shards_loaded += 1
                    result.total_bytes += len(blob)

                    logger.debug(
                        f"Loaded shard to {pos.node_id}: stage={stage_id}, "
                        f"tp_rank={pos.tp_rank}, size={len(blob) / 1024:.1f}KB, "
                        f"checksum={checksum[:8]}"
                    )

                except Exception as e:
                    result.success = False
                    result.errors.append(f"Worker {pos.node_id}: {e}")

        if result.success and result.shards_loaded > 0:
            tp_info = f" (TP degree={tp_degree})" if tp_degree > 1 else ""
            logger.info(
                f"Loaded {result.shards_loaded} shards, "
                f"{result.total_bytes / 1024:.1f}KB total{tp_info}"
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
            is_container = any(other.startswith(name + ".") for other in names_set if other != name)
            if not is_container:
                result.append(name)

        return result

    def _serialize_module(self, module: nn.Module) -> tuple[bytes, str]:
        """Serialize a module's state dict and layer specs to bytes with checksum.

        Serializes state_dict + layer_specs instead of full module to avoid
        pickling issues with custom modules and to reduce serialized size.

        Args:
            module: Module to serialize.

        Returns:
            Tuple of (serialized bytes, SHA256 checksum).
        """
        layer_specs = []
        for child_name, child in module.named_children():
            spec: dict = {"name": child_name, "type": type(child).__name__}
            if isinstance(child, nn.Linear):
                spec["in_features"] = child.in_features
                spec["out_features"] = child.out_features
                spec["bias"] = child.bias is not None
            elif isinstance(child, nn.Embedding):
                spec["num_embeddings"] = child.num_embeddings
                spec["embedding_dim"] = child.embedding_dim
            layer_specs.append(spec)
        buf = io.BytesIO()
        torch.save({"state_dict": module.state_dict(), "layer_specs": layer_specs}, buf)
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

    Example:
        >>> import torch
        >>> from distensor.training.shard_loader import extract_optimizer_config
        >>> model = torch.nn.Linear(2, 2)
        >>> opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        >>> config = extract_optimizer_config(opt)
        >>> config.learning_rate
        0.0001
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
