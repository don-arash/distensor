# Training Module Tests

Tests for `distensor.training` - the high-level orchestration module for distributed training.

## Test Structure

```
tests/training/
├── __init__.py
├── README.md              # This file
├── test_trainer.py        # Trainer, StepResult, TrainingResult
├── test_scheduler.py      # PipelineScheduler, GPipe/1F1B execution
├── test_hooks.py          # TrainingCallback, logging, early stopping
├── test_label_dist.py     # LabelDistributor for streaming labels
├── test_optimizer_step.py # distributed_optimizer_step across workers
├── test_inputs.py         # Input validation, split_batch_across_dp
├── test_dp_semantics.py   # DP gradient averaging correctness
└── test_tp_sharding.py    # TP weight slicing via ShardLoader
```

## Test Coverage

| File | Tests |
|------|-------|
| `test_trainer.py` | `Trainer.__init__`, `train_step`, `fit`, topology assignment, checkpoint save/load |
| `test_scheduler.py` | `PipelineScheduler`, `MicroBatchResult`, GPipe/1F1B schedules, TP-aware routing |
| `test_hooks.py` | `TrainingCallback`, `LoggingCallback`, `EarlyStoppingCallback`, `should_stop` |
| `test_label_dist.py` | `LabelDistributor.send_labels`, last-stage worker targeting |
| `test_optimizer_step.py` | `distributed_optimizer_step`, `SyncGradients`, `OptimizerStepCommand` |
| `test_inputs.py` | `split_batch_across_dp`, `split_dict_batch_across_dp`, policy validation |
| `test_dp_semantics.py` | Gradient averaging correctness, AllReduce semantics |
| `test_tp_sharding.py` | `ShardLoader`, `shard_linear_module`, TP weight slicing |

## Key Fixtures

```python
# Common fixtures used across tests

@pytest.fixture
def simple_model():
    """Simple Sequential model for testing."""
    return nn.Sequential(
        nn.Linear(64, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )

@pytest.fixture
def parallel_config():
    """Standard parallel config for tests."""
    return ParallelConfig(
        data_parallel=2,
        tensor_parallel=2,
        pipeline_parallel=2,
    )

@pytest.fixture
def mock_topology(parallel_config):
    """Mock TopologyAssignment for testing."""
    ...
```

## Running Tests

```bash
# Run all training tests
uv run python -m pytest tests/training/ -v

# Run specific test file
uv run python -m pytest tests/training/test_trainer.py -v

# Run with coverage
uv run python -m pytest tests/training/ --cov=distensor.training --cov-report=term-missing

# Run specific test
uv run python -m pytest tests/training/test_scheduler.py::test_gpipe_schedule -v
```

## Test Categories

### Unit Tests
- `test_inputs.py`: Input splitting and validation
- `test_hooks.py`: Callback behavior in isolation
- `test_label_dist.py`: Label distribution logic

### Integration Tests
- `test_trainer.py`: Full training loop with mocked workers
- `test_scheduler.py`: Pipeline execution with simulated stages
- `test_optimizer_step.py`: Distributed optimizer command execution

### Semantic Tests
- `test_dp_semantics.py`: Validates DP gradient averaging produces correct results
- `test_tp_sharding.py`: Validates TP weight slicing maintains invariants

## Mocking Strategy

Tests use `unittest.mock` to simulate distributed components:

```python
# Mock ClientManager for worker communication
with patch.object(trainer, '_client_managers', mock_managers):
    result = trainer.train_step(batch, labels)

# Mock Hub for topology assignment
with patch.object(hub, 'sync') as mock_sync:
    mock_sync.assign_topology.return_value = MockAssignment(...)
```

## Dependencies

- `pytest`: Test framework
- `pytest-cov`: Coverage reporting
- `torch`: For tensor operations
- `unittest.mock`: For mocking distributed components
