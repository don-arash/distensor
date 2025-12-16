"""Gradient synchronization logic for distributed training.

Handles AllReduce of gradients across data-parallel replicas. Supports
both flat (bucketed) and per-parameter synchronization strategies.
"""

from __future__ import annotations

from collections.abc import Iterator  # noqa: TC003 - used at runtime in signatures
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from distensor.primitives import (
    CollectiveContext,
    Participant,
    ReduceOp,
    create_allreduce,
)

if TYPE_CHECKING:
    from distensor.sync.groups import DPGroup


@dataclass
class SyncStats:
    """Statistics from gradient synchronization.

    Attributes:
        grad_norm_before: Gradient norm before sync
        grad_norm_after: Gradient norm after sync
        num_params: Number of parameters synced
        total_elements: Total gradient elements
        sync_time_ms: Time spent in sync (if measured)
    """

    grad_norm_before: float = 0.0
    grad_norm_after: float = 0.0
    num_params: int = 0
    total_elements: int = 0
    sync_time_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "grad_norm_before": self.grad_norm_before,
            "grad_norm_after": self.grad_norm_after,
            "num_params": self.num_params,
            "total_elements": self.total_elements,
            "sync_time_ms": self.sync_time_ms,
        }


@dataclass
class GradientBucket:
    """Bucket of parameters for efficient gradient sync.

    Flattening gradients into buckets reduces AllReduce overhead by
    amortizing communication latency.

    Attributes:
        params: Parameters in this bucket
        flat_grad: Flattened gradient buffer (created on first sync)
        size_bytes: Total size of bucket in bytes
    """

    params: list[nn.Parameter] = field(default_factory=list)
    flat_grad: torch.Tensor | None = None
    size_bytes: int = 0

    def add_param(self, param: nn.Parameter) -> None:
        """Add a parameter to the bucket."""
        self.params.append(param)
        if param.grad is not None:
            self.size_bytes += param.grad.numel() * param.grad.element_size()

    def flatten(self) -> torch.Tensor:
        """Flatten all gradients into a single buffer."""
        grads = [p.grad.view(-1) for p in self.params if p.grad is not None]
        if not grads:
            return torch.tensor([])
        self.flat_grad = torch.cat(grads)
        return self.flat_grad

    def unflatten(self, flat_grad: torch.Tensor) -> None:
        """Copy flattened buffer back to parameter gradients."""
        offset = 0
        for p in self.params:
            if p.grad is not None:
                numel = p.grad.numel()
                p.grad.copy_(flat_grad[offset : offset + numel].view_as(p.grad))
                offset += numel


class GradientSynchronizer:
    """Synchronizes gradients across data-parallel replicas.

    The synchronizer handles AllReduce of parameter gradients with support
    for bucketing (flat sync) and per-parameter sync modes.

    Attributes:
        algorithm: AllReduce algorithm name (ring, tree, etc.)
        bucket_size_mb: Size of gradient buckets in MB (0 for per-param)
    """

    def __init__(
        self,
        algorithm: str = "ring",
        bucket_size_mb: float = 25.0,
    ) -> None:
        """Initialize gradient synchronizer.

        Args:
            algorithm: AllReduce algorithm (ring, tree, hierarchical, etc.)
            bucket_size_mb: Bucket size in MB. Set to 0 for per-parameter sync.
        """
        self.algorithm = algorithm
        self.bucket_size_bytes = int(bucket_size_mb * 1024 * 1024)
        self._allreduce = create_allreduce(algorithm, reduce_op=ReduceOp.AVG)

    def sync_gradients(
        self,
        parameters: Iterator[nn.Parameter],
        context: CollectiveContext,
    ) -> SyncStats:
        """Synchronize gradients across DP replicas.

        Performs AllReduce (average) of all parameter gradients. Uses bucketing
        for efficiency if bucket_size_bytes > 0.

        Args:
            parameters: Iterator over model parameters
            context: Collective context with DP group participants

        Returns:
            SyncStats with synchronization metrics
        """
        params = [p for p in parameters if p.grad is not None]
        if not params:
            return SyncStats()

        # Single worker: no sync needed
        if context.world_size <= 1:
            total_norm = self._compute_norm(params)
            return SyncStats(
                grad_norm_before=total_norm,
                grad_norm_after=total_norm,
                num_params=len(params),
                total_elements=sum(p.grad.numel() for p in params),
            )

        # Compute pre-sync norm
        norm_before = self._compute_norm(params)

        # Bucket or per-param sync
        if self.bucket_size_bytes > 0:
            self._sync_bucketed(params, context)
        else:
            self._sync_per_param(params, context)

        # Compute post-sync norm
        norm_after = self._compute_norm(params)

        return SyncStats(
            grad_norm_before=norm_before,
            grad_norm_after=norm_after,
            num_params=len(params),
            total_elements=sum(p.grad.numel() for p in params),
        )

    def sync_gradients_from_dp_group(
        self,
        parameters: Iterator[nn.Parameter],
        dp_group: DPGroup,
    ) -> SyncStats:
        """Synchronize gradients using a DPGroup from WorkerTopology.

        Convenience method that creates CollectiveContext from DPGroup.

        Args:
            parameters: Iterator over model parameters
            dp_group: Data parallel group from WorkerTopology

        Returns:
            SyncStats with synchronization metrics
        """
        participants = [
            Participant(worker_id=w.worker_id, rank=w.dp_rank)
            for w in dp_group.workers
        ]
        context = CollectiveContext(participants=participants)
        return self.sync_gradients(parameters, context)

    def _sync_bucketed(
        self,
        params: list[nn.Parameter],
        context: CollectiveContext,
    ) -> None:
        """Sync gradients using bucketing for efficiency."""
        buckets = self._create_buckets(params)

        for bucket in buckets:
            flat_grad = bucket.flatten()
            if flat_grad.numel() == 0:
                continue

            # AllReduce the flattened buffer
            synced = self._allreduce.execute(flat_grad, context)
            bucket.unflatten(synced)

    def _sync_per_param(
        self,
        params: list[nn.Parameter],
        context: CollectiveContext,
    ) -> None:
        """Sync gradients one parameter at a time."""
        for p in params:
            if p.grad is not None:
                synced = self._allreduce.execute(p.grad, context)
                p.grad.copy_(synced)

    def _create_buckets(
        self,
        params: list[nn.Parameter],
    ) -> list[GradientBucket]:
        """Create gradient buckets based on size limit."""
        buckets: list[GradientBucket] = []
        current_bucket = GradientBucket()

        for p in params:
            if p.grad is None:
                continue

            param_size = p.grad.numel() * p.grad.element_size()

            # Start new bucket if current would exceed limit
            if (
                current_bucket.size_bytes > 0
                and current_bucket.size_bytes + param_size > self.bucket_size_bytes
            ):
                buckets.append(current_bucket)
                current_bucket = GradientBucket()

            current_bucket.add_param(p)

        # Add final bucket
        if current_bucket.params:
            buckets.append(current_bucket)

        return buckets

    def _compute_norm(self, params: list[nn.Parameter]) -> float:
        """Compute L2 norm of gradients."""
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return 0.0

        total_norm = torch.norm(
            torch.stack([torch.norm(g, 2.0) for g in grads]),
            2.0,
        )
        return total_norm.item()


def create_dp_context(
    dp_group: DPGroup,
    dtype: torch.dtype = torch.float32,
) -> CollectiveContext:
    """Create CollectiveContext from a DPGroup.

    Args:
        dp_group: Data parallel group from WorkerTopology
        dtype: Tensor dtype for the context

    Returns:
        CollectiveContext configured for the DP group
    """
    participants = [
        Participant(worker_id=w.worker_id, rank=w.dp_rank)
        for w in dp_group.workers
    ]
    return CollectiveContext(participants=participants, dtype=dtype)

