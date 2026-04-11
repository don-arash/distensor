# disTensor

Decentralized distributed training with explicit 4D parallelism control.

## Installation

The package is served from the disTensor cloud API, not PyPI.

```bash
# Trainer SDK (submit and monitor training jobs)
pip install distensor --extra-index-url https://api.distensor.dev/install/simple/

# Compute provider — macOS Apple Silicon (one-liner)
DISTENSOR_API_KEY=dt_p_... curl -fsSL https://api.distensor.dev/install/macos.sh | bash

# Development (editable, from source)
make dev
```

## Quick Start

```python
import distensor as ds

# Local mode — no hub, no GPUs, simulated mesh
ds.init(mode="local")

mesh = ds.query_mesh()
print(f"Available workers: {mesh.available_workers}")

# Production — requires API key (dt_u_...) and DISTENSOR_HUB_ENDPOINT
ds.reset()
ds.init(mode="production", api_key="dt_u_...")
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
