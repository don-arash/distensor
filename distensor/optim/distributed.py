"""DistributedOptimizer - wrapper for distributed training.

Coordinates gradient synchronization across data-parallel replicas and
manages optimizer state in a distributed setting.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import torch.optim as optim  # noqa: TC002 - used at runtime

from distensor.core.exceptions import ConfigurationError, TrainingError
from distensor.optim.clipping import (
    ClipType,
    check_grad_health,
    clip_grad_norm,
    clip_grad_value,
)
from distensor.optim.grad_sync import GradientSynchronizer, SyncStats
from distensor.optim.state_dict import (
    OptimizerStateMetadata,
    extract_state_dict,
    restore_state_dict,
)
from distensor.primitives import CollectiveContext, Participant

if TYPE_CHECKING:
    from distensor.nn import DistributedModel


logger = logging.getLogger(__name__)


class DistributedOptimizer:
    """Wrapper for PyTorch optimizers enabling distributed training.

    DistributedOptimizer handles gradient synchronization across data-parallel
    replicas on `step()` and supports gradient clipping and accumulation.

    Attributes:
        base_optimizer: The wrapped PyTorch optimizer
        model: Reference to DistributedModel
        grad_clip: Gradient clipping threshold (None to disable)
        grad_clip_type: Clipping method ("norm" or "value")
        sync_frequency: Steps between gradient syncs (for accumulation)

    Example:
        >>> import torch
        >>> import torch.nn as nn
        >>> from distensor.nn import DistributedModel, StageMapping
        >>> from distensor.core.config import ParallelConfig
        >>> from distensor.optim import DistributedOptimizer
        >>>
        >>> model = nn.Linear(10, 10)
        >>> config = ParallelConfig(data_parallel=2)
        >>> mapping = StageMapping.from_dict({0: ["0"]})
        >>> dist_model = DistributedModel(model, config, mapping)
        >>>
        >>> base_optimizer = torch.optim.Adam(dist_model.parameters(), lr=1e-3)
        >>> optimizer = DistributedOptimizer(
        ...     base_optimizer=base_optimizer,
        ...     model=dist_model,
        ...     grad_clip=1.0,
        ... )
        >>>
        >>> # Training loop
        >>> optimizer.zero_grad()
        >>> loss = dist_model.forward_backward(batch, labels)
        >>> optimizer.step()
    """

    def __init__(
        self,
        base_optimizer: optim.Optimizer,
        model: DistributedModel,
        grad_clip: float | None = None,
        grad_clip_type: str = "norm",
        sync_frequency: int = 1,
        skip_on_nan: bool = False,
        allreduce_algorithm: str | None = None,
        bucket_size_mb: float = 25.0,
        dp_context: CollectiveContext | None = None,
    ) -> None:
        """Initialize DistributedOptimizer.

        Args:
            base_optimizer: PyTorch optimizer to wrap (Adam, SGD, etc.)
            model: DistributedModel being optimized
            grad_clip: Gradient clipping threshold (None to disable)
            grad_clip_type: "norm" for gradient norm clipping, "value" for
                per-element value clipping
            sync_frequency: Number of steps between gradient syncs.
                Values > 1 enable gradient accumulation.
            skip_on_nan: If True, skip step when NaN gradients detected
                instead of raising error
            allreduce_algorithm: AllReduce algorithm (defaults to config)
            bucket_size_mb: Size of gradient buckets in MB
            dp_context: Optional DP collective context. If not provided, DP gradient
                synchronization is disabled in single-process/local mode.

        Raises:
            ConfigurationError: If grad_clip_type is invalid
        """
        if grad_clip_type not in ("norm", "value"):
            raise ConfigurationError(
                f"grad_clip_type must be 'norm' or 'value', got '{grad_clip_type}'",
                {"grad_clip_type": grad_clip_type},
            )
        if sync_frequency < 1:
            raise ConfigurationError(
                f"sync_frequency must be >= 1, got {sync_frequency}",
                {"sync_frequency": sync_frequency},
            )

        self._base_optimizer = base_optimizer
        self._model = model
        self._grad_clip = grad_clip
        self._grad_clip_type = ClipType(grad_clip_type)
        self._sync_frequency = sync_frequency
        self._skip_on_nan = skip_on_nan
        self._step_count = 0
        self._accumulation_count = 0

        # Gradient synchronizer
        algorithm = allreduce_algorithm or model.parallel_config.allreduce_op
        self._synchronizer = GradientSynchronizer(
            algorithm=algorithm,
            bucket_size_mb=bucket_size_mb,
        )

        # Collective context for DP sync (built lazily)
        self._dp_context: CollectiveContext | None = None
        self._last_sync_stats: SyncStats | None = None
        self._last_grad_norm: float | None = None
        self._dp_context = dp_context
        self._warned_dp_no_context = False

    @property
    def base_optimizer(self) -> optim.Optimizer:
        """Get the wrapped PyTorch optimizer."""
        return self._base_optimizer

    @property
    def model(self) -> DistributedModel:
        """Get the DistributedModel reference."""
        return self._model

    @property
    def grad_clip(self) -> float | None:
        """Get the gradient clipping threshold."""
        return self._grad_clip

    @property
    def grad_clip_type(self) -> str:
        """Get the gradient clipping type."""
        return self._grad_clip_type.value

    @property
    def sync_frequency(self) -> int:
        """Get the sync frequency (gradient accumulation steps)."""
        return self._sync_frequency

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        """Proxy to base optimizer param_groups."""
        return self._base_optimizer.param_groups

    @param_groups.setter
    def param_groups(self, value: list[dict[str, Any]]) -> None:
        """Set param_groups on base optimizer."""
        self._base_optimizer.param_groups = value

    @property
    def step_count(self) -> int:
        """Get the total number of optimizer steps taken."""
        return self._step_count

    @property
    def last_sync_stats(self) -> SyncStats | None:
        """Get statistics from the last gradient sync."""
        return self._last_sync_stats

    @property
    def last_grad_norm(self) -> float | None:
        """Get the gradient norm from the last step."""
        return self._last_grad_norm

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear gradients of all optimized parameters.

        Args:
            set_to_none: If True, set gradients to None instead of zero.
                More memory efficient but may cause issues with some
                gradient accumulation patterns.
        """
        self._base_optimizer.zero_grad(set_to_none=set_to_none)

    def step(self, closure: Any = None) -> float | None:
        """Perform optimization step with gradient sync.

        The step performs:
        1. Check gradient health (NaN/Inf detection)
        2. Gradient clipping (if configured)
        3. AllReduce gradients across DP replicas (if sync_frequency reached)
        4. Base optimizer step

        Args:
            closure: Optional closure for optimizers requiring re-evaluation

        Returns:
            Loss value if closure provided, else None

        Raises:
            TrainingError: If NaN/Inf gradients detected and skip_on_nan=False
        """
        self._accumulation_count += 1

        # Check if we should sync this step
        should_sync = self._accumulation_count >= self._sync_frequency

        # Check gradient health
        is_healthy, stats = check_grad_health(self._model.parameters())
        if not is_healthy:
            if self._skip_on_nan:
                self.zero_grad()
                return None
            raise TrainingError(
                f"Unhealthy gradients detected: {stats['nan_count']} NaN, "
                f"{stats['inf_count']} Inf in {stats['total_params']} parameters",
                stats,
            )

        # Gradient clipping (before sync for efficiency)
        if self._grad_clip is not None and self._grad_clip > 0:
            self._apply_gradient_clipping()

        # Gradient sync across DP replicas
        if should_sync:
            self._sync_gradients()
            self._accumulation_count = 0

        # Base optimizer step
        loss = self._base_optimizer.step(closure)
        self._step_count += 1

        return loss

    def _apply_gradient_clipping(self) -> None:
        """Apply gradient clipping based on configured method."""
        if self._grad_clip_type == ClipType.NORM:
            norm = clip_grad_norm(
                self._model.parameters(),
                self._grad_clip,
                context=self._get_dp_context(),
            )
            self._last_grad_norm = norm.item()
        else:
            clip_grad_value(self._model.parameters(), self._grad_clip)
            # Compute norm for stats
            from distensor.optim.clipping import compute_grad_norm

            self._last_grad_norm = compute_grad_norm(self._model.parameters()).item()

    def _sync_gradients(self) -> None:
        """Synchronize gradients across DP replicas."""
        context = self._get_dp_context()
        if context is None or context.world_size <= 1:
            # No sync needed for single worker
            return

        self._last_sync_stats = self._synchronizer.sync_gradients(
            self._model.parameters(),
            context,
        )

        # Scale gradients by accumulation steps
        if self._sync_frequency > 1:
            scale = 1.0 / self._sync_frequency
            for p in self._model.parameters():
                if p.grad is not None:
                    p.grad.mul_(scale)

    def _get_dp_context(self) -> CollectiveContext | None:
        """Get or create the DP collective context."""
        dp = self._model.parallel_config.data_parallel
        if dp <= 1:
            return None
        if self._dp_context is None and not self._warned_dp_no_context:
            # In single-process/local execution there are no true DP replicas to sync.
            # Require an explicit context from a distributed runtime instead of fabricating one.
            logger.info(
                "DP=%d configured but no dp_context provided; skipping DP gradient sync in local mode.",
                dp,
            )
            self._warned_dp_no_context = True
        return self._dp_context

    def state_dict(self) -> dict[str, Any]:
        """Get complete optimizer state for checkpointing.

        Returns:
            State dict including base optimizer state and metadata
        """
        metadata = OptimizerStateMetadata(
            step_count=self._step_count,
            grad_clip=self._grad_clip,
            grad_clip_type=self._grad_clip_type.value,
            sync_frequency=self._sync_frequency,
            param_count=sum(1 for _ in self._model.parameters()),
        )
        return extract_state_dict(
            self._base_optimizer,
            self._model,
            metadata,
        )

    def load_state_dict(
        self,
        state_dict: dict[str, Any],
        strict: bool = True,
    ) -> None:
        """Load optimizer state from checkpoint.

        Args:
            state_dict: State dict from previous checkpoint
            strict: If True, require exact parameter match

        Raises:
            ValueError: If strict=True and parameters don't match
        """
        metadata = restore_state_dict(
            self._base_optimizer,
            state_dict,
            self._model,
            strict=strict,
        )
        self._step_count = metadata.step_count

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Add a parameter group to the optimizer.

        Args:
            param_group: Parameter group dict with 'params' key
        """
        self._base_optimizer.add_param_group(param_group)

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"DistributedOptimizer(\n"
            f"  base_optimizer={self._base_optimizer.__class__.__name__},\n"
            f"  grad_clip={self._grad_clip},\n"
            f"  grad_clip_type={self._grad_clip_type.value},\n"
            f"  sync_frequency={self._sync_frequency},\n"
            f"  step_count={self._step_count},\n"
            f")"
        )
