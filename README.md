# disTensor

Decentralized distributed training with explicit 4D parallelism control.

## Installation

```bash
# Base install
pip install distensor

# With role-specific extras
pip install distensor[trainer]   # SDK for trainers (minimal)
pip install distensor[worker]    # Node daemon dependencies
pip install distensor[cloud]     # Hub/cloud service dependencies
pip install distensor[dev]       # Development dependencies
```

## Quick Start

```python
import distensor

# Initialize session
distensor.init(hub_endpoint="localhost:50051")

# Check mesh availability
mesh = distensor.query_mesh()
print(f"Available workers: {mesh.available_workers}")
```

## Architecture

disTensor uses a hub-and-spoke architecture:

- **Hub**: Central control plane for job orchestration and node management
- **Nodes**: Compute workers that execute forward/backward passes
- **Trainer**: SDK for submitting and monitoring training jobs

### Parallelism Modes

- **Data Parallel (DP)**: Replicate model across workers, split data
- **Tensor Parallel (TP)**: Shard layers across workers
- **Pipeline Parallel (PP)**: Split model into stages across workers
- **Context Parallel (CP)**: Split sequence dimension (coming soon)

## Development

```bash
# Setup development environment
make dev

# Run tests
make test

# Run linting
make lint

# See all available commands
make help
```

## License

Apache-2.0
