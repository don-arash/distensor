# Training Module Tests

Unit tests for `distensor.training` components.

## Test Files

| File | Tests |
|------|-------|
| `test_trainer.py` | `Trainer`, `StepResult`, `TrainingResult` |
| `test_scheduler.py` | `PipelineScheduler`, `MicroBatchResult`, `ScheduleType` |
| `test_hooks.py` | `TrainingCallback`, `LoggingCallback`, `EarlyStoppingCallback` |
| `test_label_dist.py` | `LabelDistributor` for streaming labels to workers |

## Running Tests

```bash
# All training tests
make test-fast -- tests/training/

# Specific test file
uv run python -m pytest tests/training/test_trainer.py -v
```

---

## Loss Configuration Module

The `distensor.training.loss` module provides configurable loss functions for distributed training.

### Built-in Loss Types

| Type | PyTorch Class | Use Case |
|------|---------------|----------|
| `cross_entropy` | `CrossEntropyLoss` | Multi-class classification (default) |
| `mse` | `MSELoss` | Regression |
| `bce` | `BCEWithLogitsLoss` | Binary classification |
| `nll` | `NLLLoss` | Log-softmax output |
| `huber` | `HuberLoss` | Robust regression |

### Usage

```python
from distensor.training import LossConfig, Trainer

# Default CrossEntropyLoss
result = trainer.train_step(batch, labels)

# With label smoothing
result = trainer.train_step(
    batch, labels,
    loss_config=LossConfig(label_smoothing=0.1)
)

# Weighted cross-entropy
result = trainer.train_step(
    batch, labels,
    loss_config=LossConfig(class_weights=[1.0, 5.0, 2.0])
)
```

### Custom Serializable Losses

Register custom losses for distributed training:

```python
from distensor.training import register_loss, LossConfig
import torch.nn as nn
import torch.nn.functional as F

@register_loss("focal")
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, reduction="mean", **kwargs):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, output, target):
        ce = F.cross_entropy(output, target, reduction='none')
        pt = torch.exp(-ce)
        focal = (1 - pt) ** self.gamma * ce
        return focal.mean() if self.reduction == "mean" else focal

# Use registered loss
config = LossConfig(loss_type="focal", custom_params={"gamma": 2.5})
result = trainer.train_step(batch, labels, loss_config=config)
```

### API

```python
from distensor.training import (
    LossConfig,           # Configuration dataclass
    create_loss_fn,       # Create nn.Module from config
    compute_loss,         # Convenience function
    register_loss,        # Decorator for custom losses
    register_loss_fn,     # Register existing classes
    get_registered_losses,
    is_loss_registered,
)
```

