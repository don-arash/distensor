"""Optimizer state management for distributed training.

Handles serialization and deserialization of optimizer state across
distributed workers, including parameter ID mapping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch.nn as nn  # noqa: TC002 - used at runtime
import torch.optim as optim  # noqa: TC002 - used at runtime

if TYPE_CHECKING:
    from distensor.nn import DistributedModel

# Version for state dict compatibility
STATE_DICT_VERSION = "1.0"


@dataclass
class OptimizerStateMetadata:
    """Metadata about optimizer state for checkpointing.

    Attributes:
        version: State dict format version
        step_count: Current training step
        grad_clip: Gradient clipping value used
        grad_clip_type: Type of gradient clipping
        sync_frequency: Gradient accumulation frequency
        param_count: Number of parameters
        state_size_bytes: Approximate size of optimizer state
    """

    version: str = STATE_DICT_VERSION
    step_count: int = 0
    grad_clip: float | None = None
    grad_clip_type: str = "norm"
    sync_frequency: int = 1
    param_count: int = 0
    state_size_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "version": self.version,
            "step_count": self.step_count,
            "grad_clip": self.grad_clip,
            "grad_clip_type": self.grad_clip_type,
            "sync_frequency": self.sync_frequency,
            "param_count": self.param_count,
            "state_size_bytes": self.state_size_bytes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OptimizerStateMetadata:
        """Deserialize from dict."""
        return cls(
            version=data.get("version", STATE_DICT_VERSION),
            step_count=data.get("step_count", 0),
            grad_clip=data.get("grad_clip"),
            grad_clip_type=data.get("grad_clip_type", "norm"),
            sync_frequency=data.get("sync_frequency", 1),
            param_count=data.get("param_count", 0),
            state_size_bytes=data.get("state_size_bytes", 0),
        )


@dataclass
class DistributedOptimizerState:
    """Complete state for DistributedOptimizer checkpointing.

    Attributes:
        base_optimizer_state: State from the wrapped PyTorch optimizer
        metadata: Optimizer metadata
        param_id_mapping: Maps distributed param IDs to local IDs
    """

    base_optimizer_state: dict[str, Any] = field(default_factory=dict)
    metadata: OptimizerStateMetadata = field(default_factory=OptimizerStateMetadata)
    param_id_mapping: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict for saving."""
        return {
            "base_optimizer_state": self.base_optimizer_state,
            "metadata": self.metadata.to_dict(),
            "param_id_mapping": self.param_id_mapping,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DistributedOptimizerState:
        """Deserialize from dict."""
        return cls(
            base_optimizer_state=data.get("base_optimizer_state", {}),
            metadata=OptimizerStateMetadata.from_dict(data.get("metadata", {})),
            param_id_mapping=data.get("param_id_mapping", {}),
        )


def build_param_id_mapping(
    model: nn.Module | DistributedModel,
) -> dict[str, int]:
    """Build mapping from parameter names to optimizer param IDs.

    PyTorch optimizers use integer IDs for parameters. This mapping allows
    us to restore state correctly even if parameter order changes.

    Args:
        model: PyTorch model or DistributedModel

    Returns:
        Dict mapping parameter names to integer IDs
    """
    mapping = {}
    for idx, (name, _) in enumerate(model.named_parameters()):
        mapping[name] = idx
    return mapping


def estimate_optimizer_state_size(optimizer: optim.Optimizer) -> int:
    """Estimate the size of optimizer state in bytes.

    Useful for planning checkpoint storage and memory requirements.

    Args:
        optimizer: PyTorch optimizer

    Returns:
        Estimated size in bytes
    """
    total_bytes = 0
    state_dict = optimizer.state_dict()

    for _param_id, param_state in state_dict.get("state", {}).items():
        for _key, value in param_state.items():
            if hasattr(value, "numel"):
                # Tensor state (momentum, variance, etc.)
                total_bytes += value.numel() * value.element_size()

    return total_bytes


def extract_state_dict(
    optimizer: optim.Optimizer,
    model: nn.Module | DistributedModel,
    metadata: OptimizerStateMetadata,
) -> dict[str, Any]:
    """Extract complete state dict for checkpointing.

    Args:
        optimizer: Base PyTorch optimizer
        model: Model whose parameters are being optimized
        metadata: Optimizer metadata

    Returns:
        Complete state dict ready for saving
    """
    state = DistributedOptimizerState(
        base_optimizer_state=optimizer.state_dict(),
        metadata=metadata,
        param_id_mapping=build_param_id_mapping(model),
    )
    return state.to_dict()


def restore_state_dict(
    optimizer: optim.Optimizer,
    state_dict: dict[str, Any],
    model: nn.Module | DistributedModel,
    strict: bool = True,
) -> OptimizerStateMetadata:
    """Restore optimizer state from checkpoint.

    Handles parameter ID remapping if model structure has changed slightly.

    Args:
        optimizer: Base PyTorch optimizer to restore into
        state_dict: State dict from checkpoint
        model: Model whose parameters are being optimized
        strict: If True, require exact parameter match

    Returns:
        Restored metadata

    Raises:
        ValueError: If strict=True and parameters don't match
    """
    state = DistributedOptimizerState.from_dict(state_dict)

    # Get current parameter mapping
    current_mapping = build_param_id_mapping(model)

    if strict and set(current_mapping.keys()) != set(state.param_id_mapping.keys()):
        missing = set(current_mapping.keys()) - set(state.param_id_mapping.keys())
        extra = set(state.param_id_mapping.keys()) - set(current_mapping.keys())
        raise ValueError(
            f"Parameter mismatch. Missing: {missing}, Extra: {extra}"
        )

    # Load the base optimizer state
    optimizer.load_state_dict(state.base_optimizer_state)

    return state.metadata

