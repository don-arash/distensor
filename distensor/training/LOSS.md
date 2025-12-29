# Loss Configuration System

The loss module provides a flexible, serializable loss function configuration system for distributed training. Users can configure built-in losses or register custom losses that work seamlessly across distributed workers.

## Quick Start

```python
from distensor.training import LossConfig, Trainer

# Default: CrossEntropyLoss
result = trainer.train_step(batch, labels)

# With label smoothing
result = trainer.train_step(
    batch, labels,
    loss_config=LossConfig(label_smoothing=0.1)
)

# MSE for regression
result = trainer.train_step(
    batch, labels,
    loss_config=LossConfig(loss_type="mse")
)
```

## Built-in Loss Types

| Type | PyTorch Class | Use Case |
|------|---------------|----------|
| `cross_entropy` | `nn.CrossEntropyLoss` | Multi-class classification (default) |
| `mse` | `nn.MSELoss` | Regression |
| `bce` | `nn.BCEWithLogitsLoss` | Binary classification |
| `nll` | `nn.NLLLoss` | When using log-softmax output |
| `huber` | `nn.HuberLoss` | Robust regression |

## LossConfig Options

```python
@dataclass
class LossConfig:
    loss_type: str = "cross_entropy"      # Loss function type
    label_smoothing: float = 0.0          # Label smoothing (0.0-1.0)
    reduction: str = "mean"               # "mean", "sum", or "none"
    class_weights: list[float] | None     # Per-class weights
    ignore_index: int = -100              # Target value to ignore
    custom_params: dict[str, Any] | None  # Params for registered losses
```

### Examples

```python
# Weighted cross-entropy for imbalanced classes
config = LossConfig(
    loss_type="cross_entropy",
    class_weights=[1.0, 5.0, 2.0],  # 3 classes, class 1 weighted 5x
)

# Huber loss with custom delta
config = LossConfig(
    loss_type="huber",
    custom_params={"delta": 0.5}
)

# Cross-entropy with label smoothing and ignore padding
config = LossConfig(
    label_smoothing=0.1,
    ignore_index=0,  # Ignore padding token
)
```

## Custom Serializable Loss Functions

For distributed training, custom losses must be **registered** so workers can recreate them by name. This is done via the `@register_loss` decorator or `register_loss_fn()` function.

### Using the Decorator

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from distensor.training import register_loss, LossConfig

@register_loss("focal")
class FocalLoss(nn.Module):
    """Focal Loss for class imbalance (Lin et al., 2017)."""
    
    def __init__(
        self, 
        gamma: float = 2.0, 
        alpha: float | None = None,
        reduction: str = "mean",
        **kwargs  # Accept extra kwargs for compatibility
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(output, target, reduction='none')
        pt = torch.exp(-ce)
        focal = (1 - pt) ** self.gamma * ce
        
        if self.alpha is not None:
            focal = self.alpha * focal
            
        if self.reduction == "mean":
            return focal.mean()
        elif self.reduction == "sum":
            return focal.sum()
        return focal

# Use in training
config = LossConfig(
    loss_type="focal",
    custom_params={"gamma": 2.5, "alpha": 0.25}
)
result = trainer.train_step(batch, labels, loss_config=config)
```

### Using register_loss_fn()

For existing classes or factory functions:

```python
from distensor.training import register_loss_fn

# Register an existing PyTorch loss
register_loss_fn("smooth_l1", nn.SmoothL1Loss)

# Register with a factory function
def create_dice_loss(**kwargs):
    return DiceLoss(**kwargs)

register_loss_fn("dice", create_dice_loss)
```

### Important: Worker Registration

For distributed training, **the custom loss class must be importable on all workers**. Typically:

1. Define your custom loss in a module that's part of your package
2. Import that module at worker startup (e.g., in your training script)

```python
# my_project/losses.py
from distensor.training import register_loss

@register_loss("focal")
class FocalLoss(nn.Module):
    ...

# my_project/train.py
import my_project.losses  # Registers the loss on import

from distensor.training import LossConfig, Trainer
# Now "focal" is available on all workers
```

## API Reference

### Functions

```python
# Create loss function from config
loss_fn = create_loss_fn(config, device=None)

# Compute loss with automatic preprocessing (sequence flattening, etc.)
loss = compute_loss(output, labels, config)

# Registry management
register_loss(name)(cls)           # Decorator
register_loss_fn(name, factory)    # Function
get_registered_losses() -> list[str]
is_loss_registered(name) -> bool
```

### Serialization

`LossConfig` is designed to be serializable for distributed training:

```python
# Serialize to dict (for proto/JSON)
config_dict = config.to_dict()

# Restore from dict
config = LossConfig.from_dict(config_dict)

# Check if serializable (custom_fn is NOT serializable)
config.is_serializable  # True for built-in and registered losses
```

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Coordinator                              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │  LossConfig  │───▶│   Trainer    │───▶│ PipelineScheduler│  │
│  │              │    │ train_step() │    │                  │  │
│  └──────────────┘    └──────────────┘    └────────┬─────────┘  │
│                                                    │            │
└────────────────────────────────────────────────────┼────────────┘
                                                     │ gRPC
                                                     │ LossConfigProto
                                                     ▼
┌─────────────────────────────────────────────────────────────────┐
│                          Worker                                  │
│  ┌──────────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │ LossConfigProto  │───▶│  LossConfig  │───▶│  ModelShard  │  │
│  │ (deserialized)   │    │ (recreated)  │    │ _compute_loss│  │
│  └──────────────────┘    └──────────────┘    └──────────────┘  │
│                                                     │           │
│                                              ┌──────▼──────┐    │
│                                              │create_loss_fn│   │
│                                              │  + registry  │   │
│                                              └─────────────┘    │
└─────────────────────────────────────────────────────────────────┘
```

## Proto Definition

The `LossConfig` proto message in `training.proto`:

```protobuf
message LossConfig {
  string loss_type = 1;
  float label_smoothing = 2;
  string reduction = 3;
  repeated float class_weights = 4;
  int32 ignore_index = 5;
  string custom_params_json = 6;  // JSON-encoded dict
}
```

