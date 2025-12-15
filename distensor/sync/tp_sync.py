"""Tensor parallel synchronization point detection and execution.

Detects where TP AllReduce should be inserted based on TensorParallelSpec
and executes synchronization within TP groups.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from distensor.nn.sharding import Shard, TensorParallelSpec
from distensor.primitives import (
    CollectiveContext,
    Participant,
    ReduceOp,
    create_allreduce,
)
from distensor.sync.groups import TPGroup


@dataclass(frozen=True)
class TPSyncPoint:
    """A synchronization point for tensor parallelism.

    Represents a location where TP AllReduce should occur, typically
    after row-parallel layers (Shard dim=1).

    Attributes:
        param_name: Parameter name that triggers this sync point
        layer_name: Module/layer name (derived from param_name)
        shard_dim: Dimension along which the parameter is sharded
    """

    param_name: str
    layer_name: str
    shard_dim: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "param_name": self.param_name,
            "layer_name": self.layer_name,
            "shard_dim": self.shard_dim,
        }


def detect_tp_sync_points(spec: TensorParallelSpec) -> list[TPSyncPoint]:
    """Detect where TP AllReduce should occur based on TensorParallelSpec.

    Row-parallel layers (Shard(dim=1)) require AllReduce after execution
    because each worker has a partial sum that needs to be combined.

    Column-parallel layers (Shard(dim=0)) do NOT require AllReduce because
    the outputs are simply concatenated, not summed.

    Args:
        spec: Tensor parallel specification with sharding info

    Returns:
        List of sync points where AllReduce is needed
    """
    sync_points = []
    for pattern, shard_spec in spec.specs.items():
        if isinstance(shard_spec, Shard) and shard_spec.dim == 1:
            # Row-parallel: needs AllReduce after this layer
            layer_name = _param_to_layer_name(pattern)
            sync_points.append(
                TPSyncPoint(
                    param_name=pattern,
                    layer_name=layer_name,
                    shard_dim=shard_spec.dim,
                )
            )
    return sync_points


def _param_to_layer_name(param_name: str) -> str:
    """Extract layer name from parameter name.

    Removes the final component (e.g., 'weight', 'bias') to get the module path.

    Args:
        param_name: Full parameter name (e.g., "layers.*.self_attn.o_proj.weight")

    Returns:
        Layer name (e.g., "layers.*.self_attn.o_proj")
    """
    parts = param_name.rsplit(".", 1)
    return parts[0] if len(parts) > 1 else param_name


@dataclass
class TPSyncExecutor:
    """Executes TP AllReduce operations within a TP group.

    Attributes:
        tp_group: The tensor parallel group
        algorithm: AllReduce algorithm to use (default: "ring")
    """

    tp_group: TPGroup
    algorithm: str = "ring"
    _context: CollectiveContext | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        """Initialize collective context for this TP group."""
        participants = [
            Participant(worker_id=w.worker_id, rank=w.tp_rank)
            for w in self.tp_group.workers
        ]
        self._context = CollectiveContext(participants=participants)

    @property
    def tp_degree(self) -> int:
        """Tensor parallel degree."""
        return self.tp_group.size

    def allreduce(
        self,
        tensor: torch.Tensor,
        reduce_op: ReduceOp = ReduceOp.SUM,
        all_tensors: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Execute AllReduce within this TP group.

        Args:
            tensor: Local tensor to reduce
            reduce_op: Reduction operation (SUM, AVG, etc.)
            all_tensors: For simulation mode, all tensors from each rank

        Returns:
            Reduced tensor (identical on all workers)
        """
        if self._context is None:
            raise RuntimeError("TPSyncExecutor not initialized")

        # Single worker, no reduction needed
        if self.tp_degree == 1:
            return tensor

        allreduce = create_allreduce(self.algorithm, reduce_op)

        if all_tensors is not None:
            # Simulation mode: all tensors provided
            return allreduce.execute(tensor, self._context, all_tensors=all_tensors)

        # Real execution mode
        return allreduce.execute(tensor, self._context)

    def is_sync_point(self, layer_name: str, sync_points: list[TPSyncPoint]) -> bool:
        """Check if a layer requires TP synchronization.

        Args:
            layer_name: Name of the layer being checked
            sync_points: List of detected sync points

        Returns:
            True if this layer needs AllReduce
        """
        return any(
            _matches_layer(layer_name, point.layer_name) for point in sync_points
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "tp_group": self.tp_group.to_dict(),
            "algorithm": self.algorithm,
            "tp_degree": self.tp_degree,
        }


def _matches_layer(actual: str, pattern: str) -> bool:
    """Check if an actual layer name matches a pattern.

    Handles glob-style patterns with * wildcards.

    Args:
        actual: Actual layer name (e.g., "layers.0.self_attn.o_proj")
        pattern: Pattern from spec (e.g., "layers.*.self_attn.o_proj")

    Returns:
        True if the actual name matches the pattern
    """
    import re

    # Convert glob pattern to regex
    escaped = re.escape(pattern)
    escaped = escaped.replace(r"\*", "[^.]*")
    regex = re.compile(f"^{escaped}$")
    return bool(regex.match(actual))


def count_sync_points_per_layer(
    spec: TensorParallelSpec,
    num_layers: int,
) -> dict[str, int]:
    """Count expected sync points for a transformer model.

    For standard transformers, expects ~2 sync points per layer:
    - After attention output (o_proj)
    - After MLP output (down_proj)

    Args:
        spec: Tensor parallel specification
        num_layers: Number of transformer layers

    Returns:
        Dict with counts: {"attention": N, "mlp": N, "total": N}
    """
    sync_points = detect_tp_sync_points(spec)

    attention_syncs = 0
    mlp_syncs = 0
    for point in sync_points:
        if "attn" in point.layer_name.lower() or "attention" in point.layer_name.lower():
            attention_syncs += 1
        elif "mlp" in point.layer_name.lower() or "ffn" in point.layer_name.lower():
            mlp_syncs += 1

    # Patterns with * match all layers, so multiply by num_layers
    return {
        "attention": attention_syncs * num_layers,
        "mlp": mlp_syncs * num_layers,
        "total": (attention_syncs + mlp_syncs) * num_layers,
        "patterns": len(sync_points),
    }

