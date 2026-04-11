"""Production-ready model shard distribution.

Drives :class:`distensor.training.stage_compiler.StageCompiler` to compile
each pipeline stage into per-TP-rank FX GraphModule blobs, then ships those
blobs to the assigned workers via the existing ``LoadModelShard`` gRPC. The
sync-config builders (TP/DP/PP peer endpoints) are unchanged — they describe
*who talks to whom*, not model structure.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

    from distensor.comm import ClientManager
    from distensor.hub.registry.topology import NodePosition, TopologyAssignment
    from distensor.nn.sharding import ShardingSpec
    from distensor.nn.sharding.stage_mapping import StageMapping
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
        >>> result = loader.load_shards(stage_mapping, optimizer_config)  # doctest: +SKIP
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

        # sync_point_patterns / allgather_point_patterns are intentionally left
        # empty: TP sync ops are baked into the FX graph as tp_allreduce /
        # tp_allgather call_function nodes, so the worker no longer needs to
        # pattern-match layer names at runtime. The proto fields are kept for
        # one release and removed in Step 4 of the rework.
        return TPSyncConfig(
            enabled=True,
            tp_rank=pos.tp_rank,
            tp_degree=self._topology.tp_degree,
            dp_rank=pos.dp_rank,
            pp_stage=pos.pp_stage,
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

    def load_shards(
        self,
        stage_mapping: StageMapping,
        optimizer_config: OptimizerConfig | None = None,
    ) -> ShardLoadResult:
        """Compile each stage with :class:`StageCompiler` and ship to workers.

        Args:
            stage_mapping: Pipeline stage assignments.
            optimizer_config: Optional optimizer configuration for workers.

        Returns:
            ShardLoadResult with load statistics.
        """
        from distensor.proto import JobId, LoadShardRequest
        from distensor.training.stage_compiler import StageCompiler

        result = ShardLoadResult()
        tp_degree = self._topology.tp_degree
        pp_degree = self._topology.pp_degree

        try:
            compiler = StageCompiler(
                model=self._model,
                stage_mapping=stage_mapping,
                tp_spec=self._tp_spec,
                tp_degree=tp_degree,
            )
        except Exception as e:
            result.success = False
            result.errors.append(f"StageCompiler init failed: {e}")
            return result

        for stage_id in sorted(stage_mapping.stages.keys()):
            try:
                compiled = compiler.compile_stage(stage_id)
            except Exception as e:
                result.success = False
                result.errors.append(f"Stage {stage_id}: failed to compile: {e}")
                continue

            module_names = list(stage_mapping.get_modules_for_stage(stage_id))
            is_first = stage_id == 0
            is_last = stage_id == (pp_degree - 1)

            rank0 = compiled[0]
            metadata = ShardMetadata(
                job_id=self._job_id,
                stage_id=stage_id,
                module_names=module_names,
                param_count=rank0.param_count,
                size_bytes=len(rank0.blob),
                checksum=hashlib.sha256(rank0.blob).hexdigest(),
                is_first_stage=is_first,
                is_last_stage=is_last,
            )
            result.metadata.append(metadata)

            for pos in self._topology.positions:
                if pos.pp_stage != stage_id:
                    continue

                manager = self._client_managers.get(pos.node_id)
                if manager is None:
                    result.success = False
                    result.errors.append(f"No client for worker {pos.node_id}")
                    continue

                blob = compiled[pos.tp_rank].blob

                try:
                    request = LoadShardRequest(
                        job_id=JobId(uuid=self._job_id),
                        stage_id=stage_id,
                        layer_names=module_names,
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

                    tp_config = self._build_tp_sync_config_for_worker(pos)
                    if tp_config is not None:
                        request.tp_sync_config.CopyFrom(tp_config)

                    dp_config = self._build_dp_sync_config_for_worker(pos)
                    if dp_config is not None:
                        request.dp_sync_config.CopyFrom(dp_config)

                    pp_config = self._build_pp_sync_config_for_worker(pos)
                    if pp_config is not None:
                        request.pp_sync_config.CopyFrom(pp_config)

                    response = manager.worker.load_model_shard(request)
                    if not response.success:
                        result.success = False
                        result.errors.append(
                            f"Worker {pos.node_id} rejected shard "
                            f"(stage={stage_id}, tp_rank={pos.tp_rank}): "
                            f"{response.error_message or 'unknown error'}"
                        )
                        continue
                    result.shards_loaded += 1
                    result.total_bytes += len(blob)

                    logger.debug(
                        f"Loaded shard to {pos.node_id}: stage={stage_id}, "
                        f"tp_rank={pos.tp_rank}, size={len(blob) / 1024:.1f}KB"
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
