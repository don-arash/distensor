# Training Module

The `distensor.training` module orchestrates distributed training across worker nodes.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                              Trainer                                     │
│  - High-level API: fit(), train_step()                                  │
│  - Manages training loop, checkpointing, callbacks                       │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        ▼                    ▼                    ▼
┌───────────────┐   ┌────────────────┐   ┌────────────────┐
│PipelineScheduler│   │LabelDistributor│   │TrainingCallback│
│- GPipe/1F1B    │   │- Stream labels │   │- Hooks system  │
│- Stage routing │   │  to last stage │   │- Logging/Stop  │
└───────┬───────┘   └────────────────┘   └────────────────┘
        │
        ▼ gRPC (via ClientManager)
┌───────────────────────────────────────────────────────────────┐
│                        Workers                                 │
│  ModelShard.forward() → loss computation → backward()          │
└───────────────────────────────────────────────────────────────┘
```

## Components

| Component | File | Purpose |
|-----------|------|---------|
| `Trainer` | `trainer.py` | Main orchestrator, `train_step()`, `fit()` |
| `PipelineScheduler` | `scheduler.py` | GPipe/1F1B schedule execution |
| `LabelDistributor` | `label_dist.py` | Stream labels to last pipeline stage |
| `TrainingCallback` | `hooks.py` | Extension points for training events |
| `LossConfig` | `loss.py` | Configurable loss functions |

## Dependencies

```
distensor.training
├── distensor.comm          # gRPC clients (ClientManager)
├── distensor.nn            # DistributedModel
├── distensor.optim         # DistributedOptimizer
├── distensor.data          # DataLoader, BatchSplitter
├── distensor.checkpoint    # save/load checkpoints
└── distensor.proto         # Proto messages for worker communication
```

## Communication Flow

### train_step() Execution

1. **Trainer** splits batch into micro-batches
2. **PipelineScheduler** executes forward/backward across stages:
   - Sends `ForwardMicrobatch` proto to stage 0 workers
   - Activations flow stage-to-stage via gRPC
   - Last stage receives labels + `LossConfig`, computes loss
   - Gradients flow backward through stages
3. **Trainer** triggers gradient sync (DP AllReduce) if `dp_degree > 1`
4. **Trainer** sends `OptimizerStepCommand` to apply updates

### Proto Messages

| Message | Direction | Purpose |
|---------|-----------|---------|
| `ForwardMicrobatch` | Coord → Worker | Forward pass input + labels |
| `BackwardMicrobatch` | Coord → Worker | Backward pass gradients |
| `SyncGradients` | Coord → Worker | Trigger DP AllReduce |
| `OptimizerStepCommand` | Coord → Worker | Apply optimizer update |
| `LossConfig` | Coord → Worker | Loss function configuration |

## Design Patterns

### Callback System

```python
class TrainingCallback(ABC):
    def on_train_begin(self, trainer, state): ...
    def on_train_end(self, trainer, state): ...
    def on_epoch_begin(self, trainer, state): ...
    def on_epoch_end(self, trainer, state): ...
    def on_step_begin(self, trainer, state): ...
    def on_step_end(self, trainer, state, result): ...
    def should_stop(self, trainer, state) -> bool: ...
```

Built-in callbacks: `LoggingCallback`, `EarlyStoppingCallback`

### Pipeline Schedules

| Schedule | Description |
|----------|-------------|
| `GPIPE` | All forwards, then all backwards (simple, high memory) |
| `ONE_F_ONE_B` | Interleaved forward/backward (memory-efficient) |

### Loss Configuration

Serializable loss config sent to workers:

```python
LossConfig(
    loss_type="cross_entropy",  # or registered custom loss
    label_smoothing=0.1,
    class_weights=[1.0, 2.0],
    custom_params={"gamma": 2.0},  # for registered losses
)
```

Register custom losses with `@register_loss("name")` decorator.

---

## Test Files

| File | Tests |
|------|-------|
| `test_trainer.py` | `Trainer`, `StepResult`, `TrainingResult` |
| `test_scheduler.py` | `PipelineScheduler`, `MicroBatchResult`, `ScheduleType` |
| `test_hooks.py` | `TrainingCallback`, `LoggingCallback`, `EarlyStoppingCallback` |
| `test_label_dist.py` | `LabelDistributor` for streaming labels |

## Running Tests

```bash
uv run python -m pytest tests/training/ -v
```
