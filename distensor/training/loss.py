"""Loss configuration for distributed training.

Provides configurable loss functions that can be serialized and sent to
worker nodes for consistent loss computation across the distributed system.

Example:
    >>> from distensor.training import LossConfig, register_loss
    >>>
    >>> # Default CrossEntropyLoss
    >>> config = LossConfig()
    >>>
    >>> # With label smoothing
    >>> config = LossConfig(label_smoothing=0.1)
    >>>
    >>> # MSE for regression
    >>> config = LossConfig(loss_type="mse")
    >>>
    >>> # With class weights for imbalanced data
    >>> config = LossConfig(
    ...     loss_type="cross_entropy",
    ...     class_weights=[1.0, 2.0, 0.5],
    ...     ignore_index=-100,
    ... )
    >>>
    >>> # Register a custom serializable loss function
    >>> @register_loss("focal")
    ... class FocalLoss(nn.Module):
    ...     def __init__(self, gamma=2.0, **kwargs):
    ...         super().__init__()
    ...         self.gamma = gamma
    ...
    ...     def forward(self, output, target):
    ...         # Focal loss implementation
    ...         ce = F.cross_entropy(output, target, reduction="none")
    ...         pt = torch.exp(-ce)
    ...         return ((1 - pt) ** self.gamma * ce).mean()
    >>>
    >>> # Use the registered loss (serializable to workers)
    >>> config = LossConfig(loss_type="focal", custom_params={"gamma": 2.5})

    >>> # Default loss config (CrossEntropyLoss)
    >>> from distensor.training import DEFAULT_LOSS_CONFIG
    >>> DEFAULT_LOSS_CONFIG.loss_type
    'cross_entropy'
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from collections.abc import Callable


# =============================================================================
# Loss Registry - for serializable custom loss functions
# =============================================================================

# Global registry mapping loss names to factory functions
_LOSS_REGISTRY: dict[str, type[nn.Module] | Callable[..., nn.Module]] = {}


def register_loss(
    name: str,
) -> Callable[[type[nn.Module]], type[nn.Module]]:
    """Decorator to register a custom loss function by name.

    Registered losses can be serialized to workers by name, enabling
    distributed training with custom loss functions.

    Args:
        name: Unique name for the loss function. Will be used in LossConfig.

    Returns:
        Decorator function.

    Example:
        >>> import torch.nn.functional as F
        >>>
        >>> @register_loss("focal")
        ... class FocalLoss(nn.Module):
        ...     def __init__(self, gamma=2.0, alpha=None, reduction="mean", **kwargs):
        ...         super().__init__()
        ...         self.gamma = gamma
        ...         self.alpha = alpha
        ...         self.reduction = reduction
        ...
        ...     def forward(self, output, target):
        ...         ce = F.cross_entropy(output, target, reduction="none")
        ...         pt = torch.exp(-ce)
        ...         focal = (1 - pt) ** self.gamma * ce
        ...         if self.reduction == "mean":
        ...             return focal.mean()
        ...         elif self.reduction == "sum":
        ...             return focal.sum()
        ...         return focal
        >>>
        >>> # Use in training
        >>> config = LossConfig(loss_type="focal", custom_params={"gamma": 2.5})
        >>> result = trainer.train_step(batch, labels, loss_config=config)
    """

    def decorator(cls: type[nn.Module]) -> type[nn.Module]:
        if name in _LOSS_REGISTRY:
            raise ValueError(f"Loss '{name}' is already registered")
        _LOSS_REGISTRY[name] = cls
        return cls

    return decorator


def register_loss_fn(
    name: str,
    factory: type[nn.Module] | Callable[..., nn.Module],
) -> None:
    """Register a loss function factory by name (non-decorator version).

    Args:
        name: Unique name for the loss function.
        factory: Loss class or factory function that creates an nn.Module.

    Example:
        >>> from torch.nn import HuberLoss
        >>> register_loss_fn("huber", HuberLoss)
        >>>
        >>> # Or with a factory function
        >>> def create_custom_loss(**kwargs):
        ...     return MyCustomLoss(**kwargs)
        >>> register_loss_fn("my_custom", create_custom_loss)
    """
    if name in _LOSS_REGISTRY:
        raise ValueError(f"Loss '{name}' is already registered")
    _LOSS_REGISTRY[name] = factory


def get_registered_losses() -> list[str]:
    """Get list of all registered loss function names.

    Returns:
        List of registered loss names.

    Example:
        >>> from distensor.training.loss import get_registered_losses
        >>> names = get_registered_losses()
        >>> isinstance(names, list)
        True
    """
    return list(_LOSS_REGISTRY.keys())


def is_loss_registered(name: str) -> bool:
    """Check if a loss function is registered.

    Args:
        name: Loss function name.

    Returns:
        True if registered, False otherwise.

    Example:
        >>> from distensor.training.loss import is_loss_registered
        >>> is_loss_registered("cross_entropy")
        False
    """
    return name in _LOSS_REGISTRY


@dataclass
class LossConfig:
    """Configuration for loss computation.

    This configuration can be serialized and sent to worker nodes to ensure
    consistent loss computation across the distributed system.

    Attributes:
        loss_type: Type of loss function. Supported values:
            - "cross_entropy": CrossEntropyLoss (default, for classification)
            - "mse": MSELoss (for regression)
            - "bce": BCEWithLogitsLoss (for binary classification)
            - "nll": NLLLoss (negative log likelihood)
            - "huber": HuberLoss (robust regression)
            - "custom": Use custom_fn (local execution only, not serializable)
            - Any registered loss name (see register_loss())
        label_smoothing: Label smoothing factor for CrossEntropyLoss.
            0.0 means no smoothing (default), values up to 1.0 smooth labels.
        reduction: Reduction mode for the loss. One of:
            - "mean": Mean of losses (default)
            - "sum": Sum of losses
            - "none": No reduction, returns per-element losses
        class_weights: Optional per-class weights for CrossEntropyLoss/NLLLoss.
            Useful for imbalanced datasets.
        ignore_index: Target value to ignore in loss computation.
            Default -100 (standard PyTorch ignore index).
        custom_params: Parameters to pass to registered loss functions.
            These are serialized and sent to workers.
        custom_fn: Custom loss function callable. Only used when loss_type="custom".
            Must have signature: fn(output, labels) -> Tensor.
            Note: Custom functions are NOT serializable to workers.
            For distributed training, use register_loss() instead.

    Example:
        >>> # CrossEntropyLoss with label smoothing
        >>> config = LossConfig(label_smoothing=0.1)
        >>> loss_fn = create_loss_fn(config)
        >>> loss = loss_fn(logits, labels)

        >>> # MSE for regression tasks
        >>> config = LossConfig(loss_type="mse")
        >>> loss_fn = create_loss_fn(config)

        >>> # Weighted cross entropy for imbalanced classes
        >>> config = LossConfig(
        ...     loss_type="cross_entropy",
        ...     class_weights=[1.0, 5.0, 2.0],  # 3 classes, class 1 weighted 5x
        ... )

        >>> # Using a registered custom loss (serializable to workers)
        >>> @register_loss("focal")
        ... class FocalLoss(nn.Module):
        ...     def __init__(self, gamma=2.0, **kwargs):
        ...         super().__init__()
        ...         self.gamma = gamma
        ...
        ...     def forward(self, output, target): ...
        >>> config = LossConfig(loss_type="focal", custom_params={"gamma": 3.0})
    """

    loss_type: str = "cross_entropy"
    label_smoothing: float = 0.0
    reduction: str = "mean"
    class_weights: list[float] | None = None
    ignore_index: int = -100
    custom_params: dict[str, Any] | None = field(default=None)
    custom_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = field(
        default=None, repr=False
    )

    # Built-in loss types that don't require registration
    _BUILTIN_TYPES: frozenset[str] = field(
        default=frozenset({"cross_entropy", "mse", "bce", "nll", "huber", "custom"}),
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        """Validate configuration."""
        # Check if it's a built-in type or registered custom loss
        is_builtin = self.loss_type in self._BUILTIN_TYPES
        is_registered = self.loss_type in _LOSS_REGISTRY

        if not is_builtin and not is_registered:
            available = list(self._BUILTIN_TYPES) + list(_LOSS_REGISTRY.keys())
            raise ValueError(
                f"Invalid loss_type '{self.loss_type}'. "
                f"Must be one of {sorted(available)} or register with @register_loss"
            )

        valid_reductions = {"mean", "sum", "none"}
        if self.reduction not in valid_reductions:
            raise ValueError(
                f"Invalid reduction '{self.reduction}'. Must be one of {valid_reductions}"
            )

        if self.label_smoothing < 0.0 or self.label_smoothing > 1.0:
            raise ValueError(f"label_smoothing must be in [0.0, 1.0], got {self.label_smoothing}")

        if self.loss_type == "custom" and self.custom_fn is None:
            raise ValueError("custom_fn is required when loss_type='custom'")

    @property
    def is_serializable(self) -> bool:
        """Check if this config can be serialized to workers.

        Returns:
            True if serializable (built-in or registered), False if custom_fn only.

        Example:
            >>> from distensor.training.loss import LossConfig
            >>> LossConfig(loss_type="cross_entropy").is_serializable
            True
        """
        return self.loss_type != "custom"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary (for proto conversion).

        Note: custom_fn is not serializable and will be omitted.

        Returns:
            Dictionary representation of the config.

        Example:
            >>> from distensor.training.loss import LossConfig
            >>> LossConfig(loss_type="mse").to_dict()["loss_type"]
            'mse'
        """
        result = {
            "loss_type": self.loss_type,
            "label_smoothing": self.label_smoothing,
            "reduction": self.reduction,
            "class_weights": self.class_weights,
            "ignore_index": self.ignore_index,
        }
        if self.custom_params:
            result["custom_params"] = self.custom_params
        return result

    @classmethod
    def cross_entropy(
        cls,
        label_smoothing: float = 0.0,
        class_weights: list[float] | None = None,
        ignore_index: int = -100,
    ) -> LossConfig:
        """Create CrossEntropyLoss config.

        Args:
            label_smoothing: Label smoothing factor (0.0 to 1.0).
            class_weights: Optional per-class weights for imbalanced datasets.
            ignore_index: Target value to ignore (default -100).

        Returns:
            LossConfig for cross-entropy loss.
        """
        return cls(
            loss_type="cross_entropy",
            label_smoothing=label_smoothing,
            class_weights=class_weights,
            ignore_index=ignore_index,
        )

    @classmethod
    def mse(cls) -> LossConfig:
        """Create MSELoss config for regression tasks."""
        return cls(loss_type="mse")

    @classmethod
    def bce(cls, class_weights: list[float] | None = None) -> LossConfig:
        """Create BCEWithLogitsLoss config for binary classification.

        Args:
            class_weights: Optional per-class weights.
        """
        return cls(loss_type="bce", class_weights=class_weights)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LossConfig:
        """Create LossConfig from dictionary.

        Args:
            data: Dictionary with loss configuration.

        Returns:
            LossConfig instance.

        Example:
            >>> from distensor.training.loss import LossConfig
            >>> config = LossConfig.from_dict({"loss_type": "bce"})
            >>> config.loss_type
            'bce'
        """
        return cls(
            loss_type=data.get("loss_type", "cross_entropy"),
            label_smoothing=data.get("label_smoothing", 0.0),
            reduction=data.get("reduction", "mean"),
            class_weights=data.get("class_weights"),
            ignore_index=data.get("ignore_index", -100),
            custom_params=data.get("custom_params"),
        )


#: Default loss configuration for backward compatibility.
#:
#: Example:
#:     >>> from distensor.training import DEFAULT_LOSS_CONFIG
#:     >>> DEFAULT_LOSS_CONFIG.loss_type
#:     'cross_entropy'
DEFAULT_LOSS_CONFIG = LossConfig()


def create_loss_fn(
    config: LossConfig | None = None,
    device: torch.device | str | None = None,
) -> nn.Module:
    """Create a PyTorch loss function from configuration.

    Args:
        config: Loss configuration. Uses DEFAULT_LOSS_CONFIG if None.
        device: Device to place class weights on (if specified).

    Returns:
        PyTorch loss module.

    Raises:
        ValueError: If loss_type is "custom" but no custom_fn provided.
        ValueError: If loss_type is a registered name but not found in registry.

    Example:
        >>> config = LossConfig(loss_type="cross_entropy", label_smoothing=0.1)
        >>> loss_fn = create_loss_fn(config)
        >>> loss = loss_fn(model_output, labels)

        >>> # Using a registered loss
        >>> config = LossConfig(loss_type="focal", custom_params={"gamma": 2.0})
        >>> loss_fn = create_loss_fn(config)
    """
    if config is None:
        config = DEFAULT_LOSS_CONFIG

    # Handle class weights
    weights = None
    if config.class_weights is not None:
        weights = torch.tensor(config.class_weights, dtype=torch.float32)
        if device is not None:
            weights = weights.to(device)

    # Build common kwargs for registered losses
    common_kwargs = {
        "reduction": config.reduction,
    }
    if config.custom_params:
        common_kwargs.update(config.custom_params)

    # Built-in loss types
    if config.loss_type == "cross_entropy":
        return nn.CrossEntropyLoss(
            weight=weights,
            ignore_index=config.ignore_index,
            label_smoothing=config.label_smoothing,
            reduction=config.reduction,
        )

    if config.loss_type == "mse":
        return nn.MSELoss(reduction=config.reduction)

    if config.loss_type == "bce":
        return nn.BCEWithLogitsLoss(
            weight=weights,
            reduction=config.reduction,
        )

    if config.loss_type == "nll":
        return nn.NLLLoss(
            weight=weights,
            ignore_index=config.ignore_index,
            reduction=config.reduction,
        )

    if config.loss_type == "huber":
        delta = common_kwargs.pop("delta", 1.0)
        return nn.HuberLoss(reduction=config.reduction, delta=delta)

    if config.loss_type == "custom":
        if config.custom_fn is None:
            raise ValueError("custom_fn is required for loss_type='custom'")
        return _CustomLossWrapper(config.custom_fn)

    # Check registry for custom registered losses
    if config.loss_type in _LOSS_REGISTRY:
        factory = _LOSS_REGISTRY[config.loss_type]
        # Pass class weights and ignore_index if the factory accepts them
        if weights is not None:
            common_kwargs["weight"] = weights
        common_kwargs["ignore_index"] = config.ignore_index
        common_kwargs["label_smoothing"] = config.label_smoothing

        try:
            return factory(**common_kwargs)
        except TypeError:
            # Factory doesn't accept all kwargs, try with just custom_params
            params = config.custom_params or {}
            params["reduction"] = config.reduction
            return factory(**params)

    raise ValueError(f"Unknown loss_type: {config.loss_type}")


class _CustomLossWrapper(nn.Module):
    """Wrapper to make a callable behave like nn.Module."""

    def __init__(self, fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> None:
        super().__init__()
        self._fn = fn

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute loss using the wrapped function.

        Example:
            >>> import torch
            >>> from distensor.training.loss import _CustomLossWrapper
            >>> wrapper = _CustomLossWrapper(lambda out, tgt: (out - tgt).abs().mean())
            >>> loss = wrapper.forward(torch.tensor([1.0]), torch.tensor([0.0]))
            >>> loss.item()
            1.0
        """
        return self._fn(output, target)


def compute_loss(
    output: torch.Tensor,
    labels: torch.Tensor,
    config: LossConfig | None = None,
) -> torch.Tensor:
    """Convenience function to compute loss in one call.

    Handles common preprocessing like flattening sequence outputs for
    cross-entropy loss.

    Args:
        output: Model output tensor.
        labels: Target labels tensor.
        config: Loss configuration. Uses DEFAULT_LOSS_CONFIG if None.

    Returns:
        Loss tensor.

    Example:
        >>> output = model(batch)  # (batch, seq, vocab)
        >>> loss = compute_loss(output, labels, LossConfig(label_smoothing=0.1))
    """
    if config is None:
        config = DEFAULT_LOSS_CONFIG

    loss_fn = create_loss_fn(config)

    # Handle sequence model outputs for cross-entropy
    if config.loss_type in ("cross_entropy", "nll"):
        if output.dim() == 3:
            # (batch, seq, vocab) -> (batch*seq, vocab)
            _batch, _seq, vocab = output.shape
            output = output.view(-1, vocab)
            labels = labels.view(-1)
        elif output.dim() > 3:
            # Flatten all but last dimension
            vocab = output.size(-1)
            output = output.view(-1, vocab)
            labels = labels.view(-1)

    # Handle MSE with dimension mismatch
    if config.loss_type == "mse":
        if output.dim() != labels.dim():
            output = output.squeeze()
        labels = labels.float()

    # Handle BCE
    if config.loss_type == "bce":
        labels = labels.float()

    return loss_fn(output, labels)
