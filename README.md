# disTensor

Decentralized distributed training with explicit 4D parallelism control.

[![PyPI version](https://badge.fury.io/py/distensor.svg)](https://badge.fury.io/py/distensor)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

## Overview

disTensor is a decentralized distributed training platform that leverages heterogeneous consumer compute for large-scale machine learning training jobs. The system provides explicit control over 4D parallelism (Data, Tensor, Pipeline, Sequence) while keeping your training loop structure intact.

### Key Features

- **4D Parallelism First-Class:** DP, TP, PP, SP all explicitly configurable
- **Mesh-Aware Configuration:** Query what's possible before committing
- **Layered Control:** From full auto to manual tensor specs
- **Loss Attribution:** Every result traces back to workers, stages, and data
- **User Owns Training Loop:** System handles distribution, you write standard PyTorch code

## Installation

```bash
pip install distensor
```

For development:

```bash
pip install distensor[dev]
```

## Quick Start

```python
import distensor as ds

# Initialize in local mode for development
ds.init(mode="local")

# Configure parallelism
parallel = ds.ParallelConfig(
    data_parallel=8,
    tensor_parallel=2,
    pipeline_parallel=4,
)

print(f"Total workers needed: {parallel.total_workers}")  # 64
```

## Execution Modes

disTensor supports 5 execution modes for progressive development:

| Mode | Description | Use Case |
|------|-------------|----------|
| `local` | Single process, simulated | Fast iteration, debugging |
| `local_distributed` | Multi-process, real comms | Test distributed logic |
| `local_workers` | Real worker daemons locally | Full stack testing |
| `sandbox` | Cloud infra, limited scale | Integration testing |
| `production` | Full cloud infrastructure | Production training |

```python
# Development
ds.init(mode="local")

# Test distributed logic
ds.init(mode="local_distributed")

# Production
ds.init(mode="production", api_key="...")
```

## Configuration

### ParallelConfig

Configure your parallelism strategy:

```python
parallel = ds.ParallelConfig(
    data_parallel=8,      # Independent gradient streams
    tensor_parallel=2,    # Shard layers across GPUs
    pipeline_parallel=4,  # Pipeline stages
    sequence_parallel=1,  # Sequence dimension sharding
    allreduce_op="ring",  # Collective algorithm
)
```

### Requirements

Specify compute requirements:

```python
requirements = ds.Requirements(
    min_gpu_memory_gb=24,
    gpu_types=["A100", "H100"],
    regions=["us-west-2", "us-east-1"],
)
```

### JobConfig

Configure job settings:

```python
job_config = ds.JobConfig(
    timeout_hours=48.0,
    packages=["transformers>=4.35"],
    environment={"CUDA_VISIBLE_DEVICES": "0,1"},
)
```

## Development

We use [uv](https://docs.astral.sh/uv/) for fast, reliable Python package management, [ruff](https://docs.astral.sh/ruff/) for linting and formatting, and [absl-py](https://abseil.io/docs/python/) for testing.

### Setup

```bash
git clone https://github.com/distensor/distensor.git
cd distensor
uv pip install -e ".[dev]"
# Or use the requirements file:
uv pip install -r requirements-dev.txt
```

### Testing

```bash
# Run all tests with pytest (discovers absltest tests)
uv run python -m pytest tests/

# Or run individual test files directly
python tests/core/test_config.py
python tests/core/test_exceptions.py
python tests/core/test_modes.py
python tests/core/test_session.py
```

### Linting & Formatting

```bash
# Check for issues
uv run ruff check distensor tests

# Auto-fix issues
uv run ruff check --fix distensor tests

# Format code
uv run ruff format distensor tests
```

## License

Apache 2.0 - see [LICENSE](LICENSE) for details.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

