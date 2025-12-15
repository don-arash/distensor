"""DistributedModel - the central abstraction for distributed training."""

from __future__ import annotations

from collections.abc import Iterator  # noqa: TC003
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from distensor.core.config import ParallelConfig  # noqa: TC001
from distensor.core.exceptions import ConfigurationError, TraceabilityError
from distensor.graph import trace_model
from distensor.nn.analysis import Analysis, analyze_model
from distensor.nn.large_model import (
    WeightsSource,
    is_meta_device,
    validate_sharding_for_model,
)
from distensor.nn.partition_plan import PartitionPlan
from distensor.nn.sharding import StageMapping, TensorParallelSpec  # noqa: TC001


@dataclass
class LossResult:
    """Result from forward_backward execution.

    Attributes:
        loss: Aggregated loss value
        micro_batch_losses: Per-micro-batch losses
        step: Training step number
        attribution: Worker and stage attribution data
        diagnostics: Optional diagnostic information
    """

    loss: float
    micro_batch_losses: list[float] = field(default_factory=list)
    step: int = 0
    attribution: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "loss": self.loss,
            "micro_batch_losses": self.micro_batch_losses,
            "step": self.step,
            "attribution": self.attribution,
            "diagnostics": self.diagnostics,
        }


class DistributedModel:
    """Wrapper for PyTorch models enabling distributed training.

    DistributedModel is the central abstraction for distributed training.
    Users must provide sharding configuration (StageMapping and optionally
    TensorParallelSpec). The system validates and executes the configuration.

    Attributes:
        partition_plan: Validated partition plan for execution
        parallel_config: Active parallelism configuration
        stage_mapping: User's stage definition
        tensor_parallel_spec: User's TP definition (if TP > 1)

    Example:
        >>> import torch.nn as nn
        >>> from distensor.core.config import ParallelConfig
        >>> from distensor.nn import DistributedModel, StageMapping
        >>>
        >>> model = nn.Sequential(
        ...     nn.Linear(512, 256),
        ...     nn.ReLU(),
        ...     nn.Linear(256, 10),
        ... )
        >>> config = ParallelConfig(pipeline_parallel=2)
        >>> mapping = StageMapping.from_dict(
        ...     {
        ...         0: ["0", "1"],
        ...         1: ["2"],
        ...     }
        ... )
        >>> dist_model = DistributedModel(model, config, mapping)
    """

    def __init__(
        self,
        model: nn.Module,
        parallel_config: ParallelConfig,
        stage_mapping: StageMapping,
        tensor_parallel_spec: TensorParallelSpec | None = None,
        weights_source: WeightsSource | None = None,
    ) -> None:
        """Initialize DistributedModel with user-provided sharding.

        Args:
            model: PyTorch model to distribute
            parallel_config: Parallelism configuration (DP, TP, PP)
            stage_mapping: Required pipeline stage mapping
            tensor_parallel_spec: Required if TP > 1
            weights_source: Optional source for loading weights (for meta device)

        Raises:
            ConfigurationError: If sharding configuration is invalid
            TraceabilityError: If model cannot be traced with torch.fx
        """
        self._model = model
        self._parallel_config = parallel_config
        self._stage_mapping = stage_mapping
        self._tensor_parallel_spec = tensor_parallel_spec
        self._weights_source = weights_source
        self._is_meta = is_meta_device(model)
        self._step = 0

        # Validate configuration
        self._validate()

        # Create partition plan
        self._partition_plan = self._build_partition_plan()

    def _validate(self) -> None:
        """Validate sharding configuration against model."""
        # Validate stage count matches PP
        if self._stage_mapping.num_stages != self._parallel_config.pipeline_parallel:
            raise ConfigurationError(
                f"Stage count ({self._stage_mapping.num_stages}) doesn't match "
                f"pipeline_parallel ({self._parallel_config.pipeline_parallel})",
                {
                    "stage_count": self._stage_mapping.num_stages,
                    "pipeline_parallel": self._parallel_config.pipeline_parallel,
                },
            )

        # Require tensor_parallel_spec when TP > 1
        if self._parallel_config.tensor_parallel > 1 and not self._tensor_parallel_spec:
            raise ConfigurationError(
                "tensor_parallel > 1 but no tensor_parallel_spec provided",
                {"tensor_parallel": self._parallel_config.tensor_parallel},
            )

        # Validate sharding against model structure
        errors = validate_sharding_for_model(
            self._model,
            self._stage_mapping,
            self._tensor_parallel_spec,
            self._parallel_config.tensor_parallel,
        )
        if errors:
            raise ConfigurationError(
                f"Invalid sharding configuration: {errors[0]}",
                {"errors": errors},
            )

        # Trace model (validates traceability) - skip for meta device
        if not self._is_meta:
            try:
                trace_model(self._model)
            except TraceabilityError:
                raise

    def _build_partition_plan(self) -> PartitionPlan:
        """Build partition plan from validated configuration."""
        # Get stage statistics if model has weights
        stage_stats = None
        if not self._is_meta:
            try:
                analysis = analyze_model(self._model, self._stage_mapping)
                stage_stats = {}
                for stage_id in self._stage_mapping.stages:
                    stage_stats[stage_id] = {
                        "memory_gb": analysis.memory_per_stage.get(stage_id, 0.0),
                        "params": analysis.params_per_stage.get(stage_id, 0),
                        "flops": analysis.compute_per_stage.get(stage_id, 0),
                    }
            except Exception:
                # Analysis is best-effort
                pass

        return PartitionPlan.from_sharding(
            self._stage_mapping,
            self._parallel_config,
            self._tensor_parallel_spec,
            stage_stats,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        model_class: type[nn.Module],
        parallel_config: ParallelConfig,
        stage_mapping: StageMapping,
        tensor_parallel_spec: TensorParallelSpec | None = None,
        token: str | None = None,
        device: str = "meta",
    ) -> DistributedModel:
        """Create DistributedModel from a pretrained model reference.

        Creates model on meta device and defers weight loading to workers.

        Args:
            model_id: Model identifier (e.g., HuggingFace model ID)
            model_class: PyTorch model class to instantiate
            parallel_config: Parallelism configuration
            stage_mapping: Required pipeline stage mapping
            tensor_parallel_spec: Required if TP > 1
            token: Optional auth token for gated models
            device: Device for initial model ("meta" for large models)

        Returns:
            DistributedModel configured for the pretrained model
        """
        # Create model on meta device for structure inspection
        with torch.device(device):
            model = model_class()

        weights_source = WeightsSource.from_huggingface(model_id, token=token)

        return cls(
            model=model,
            parallel_config=parallel_config,
            stage_mapping=stage_mapping,
            tensor_parallel_spec=tensor_parallel_spec,
            weights_source=weights_source,
        )

    @property
    def partition_plan(self) -> PartitionPlan:
        """Get the validated partition plan."""
        return self._partition_plan

    @property
    def parallel_config(self) -> ParallelConfig:
        """Get the active parallelism configuration."""
        return self._parallel_config

    @property
    def stage_mapping(self) -> StageMapping:
        """Get the user's stage definition."""
        return self._stage_mapping

    @property
    def tensor_parallel_spec(self) -> TensorParallelSpec | None:
        """Get the user's TP definition."""
        return self._tensor_parallel_spec

    def forward_backward(
        self,
        batch: torch.Tensor | dict[str, torch.Tensor],
        labels: torch.Tensor | None = None,
    ) -> LossResult:
        """Execute forward and backward pass across distributed workers.

        This is the main training method. It coordinates with the server
        to execute the pipeline schedule and collect results.

        Args:
            batch: Input batch (tensor or dict of tensors)
            labels: Optional labels for loss computation

        Returns:
            LossResult with aggregated loss and attribution
        """
        self._step += 1

        # For local/testing mode, run forward pass directly
        if self._is_meta:
            # Cannot run forward on meta device
            return LossResult(
                loss=0.0,
                step=self._step,
                attribution={"mode": "meta_device"},
            )

        # Local execution for testing
        output = self._model(**batch) if isinstance(batch, dict) else self._model(batch)

        # Compute loss if labels provided
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            if output.dim() > 2:
                # Flatten for sequence models
                output = output.view(-1, output.size(-1))
                labels = labels.view(-1)
            loss = loss_fn(output, labels)
            loss_value = loss.item()

            # Backward pass
            loss.backward()
        else:
            loss_value = 0.0

        return LossResult(
            loss=loss_value,
            micro_batch_losses=[loss_value],
            step=self._step,
            attribution={
                "mode": "local",
                "workers": 1,
            },
        )

    def analyze(self, input_shape: tuple[int, ...] | None = None) -> Analysis:
        """Analyze the model's distribution characteristics.

        Args:
            input_shape: Optional input shape for more accurate analysis

        Returns:
            Analysis with memory, compute, and balance metrics
        """
        return analyze_model(self._model, self._stage_mapping, input_shape)

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]:
        """Return an iterator over model parameters.

        Args:
            recurse: Whether to recurse into submodules

        Returns:
            Iterator over parameters
        """
        return self._model.parameters(recurse=recurse)

    def named_parameters(
        self,
        prefix: str = "",
        recurse: bool = True,
    ) -> Iterator[tuple[str, nn.Parameter]]:
        """Return an iterator over named model parameters.

        Args:
            prefix: Prefix for parameter names
            recurse: Whether to recurse into submodules

        Returns:
            Iterator over (name, parameter) tuples
        """
        return self._model.named_parameters(prefix=prefix, recurse=recurse)

    def state_dict(self) -> dict[str, Any]:
        """Return the model state dict for checkpointing.

        Returns:
            State dict with model weights
        """
        return self._model.state_dict()

    def load_state_dict(
        self,
        state_dict: dict[str, Any],
        strict: bool = True,
    ) -> None:
        """Load a state dict into the model.

        Args:
            state_dict: State dict to load
            strict: Whether to enforce strict key matching
        """
        self._model.load_state_dict(state_dict, strict=strict)

    def train(self, mode: bool = True) -> DistributedModel:
        """Set the model to training mode.

        Args:
            mode: Training mode (True) or eval mode (False)

        Returns:
            Self for chaining
        """
        self._model.train(mode)
        return self

    def eval(self) -> DistributedModel:
        """Set the model to evaluation mode.

        Returns:
            Self for chaining
        """
        self._model.eval()
        return self

    def to(self, device: str | torch.device) -> DistributedModel:
        """Move model to device.

        Args:
            device: Target device

        Returns:
            Self for chaining
        """
        self._model.to(device)
        return self

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"DistributedModel(\n"
            f"  model={self._model.__class__.__name__},\n"
            f"  parallel_config={self._parallel_config},\n"
            f"  num_stages={self._stage_mapping.num_stages},\n"
            f"  total_workers={self._partition_plan.total_workers},\n"
            f")"
        )
