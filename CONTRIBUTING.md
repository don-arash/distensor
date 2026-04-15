# Contributing to disTensor

Thank you for your interest in contributing to disTensor! This document provides guidelines and instructions for contributing.

## Code of Conduct

Please be respectful and constructive in all interactions. We welcome contributors of all backgrounds and experience levels.

## Getting Started

### Development Setup

We use [uv](https://docs.astral.sh/uv/) for fast, reliable Python package management and [absl-py](https://abseil.io/docs/python/) for testing.

1. Install uv (if not already installed):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Fork and clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/distensor.git
   cd distensor
   ```

3. Install development dependencies:
   ```bash
   uv pip install -e ".[dev]"
   # Or use the requirements file:
   uv pip install -r requirements-dev.txt
   ```

4. Verify your setup:
   ```bash
   python tests/core/test_config.py
   uv run ruff check distensor
   ```

## Development Workflow

### Branch Naming

- `feature/` - New features
- `fix/` - Bug fixes
- `docs/` - Documentation changes
- `refactor/` - Code refactoring
- `test/` - Test additions or modifications

Example: `feature/add-custom-allreduce`

### Making Changes

1. Create a new branch from `main`:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes following our coding standards (see below)

3. Add tests for new functionality

4. Run the test suite:
   ```bash
   # Run with uv and pytest (discovers all absltest tests)
   uv run python -m pytest tests/
   
   # Or run individual test files directly
   python tests/core/test_config.py
   python tests/core/test_session.py
   # etc.
   ```

5. Run linting and formatting:
   ```bash
   uv run ruff check --fix distensor tests
   uv run ruff format distensor tests
   ```

6. Commit your changes with a clear message:
   ```bash
   git commit -m "Add feature: description of changes"
   ```

7. Push and create a pull request

## Coding Standards

### Python Style

- **Python version:** 3.10+
- **Formatter:** Ruff (line length 100)
- **Linter:** Ruff
- **Test framework:** absl-py (absltest)
- **Package manager:** uv

### Type Hints

All code must be fully typed:

```python
def process_batch(
    batch: dict[str, torch.Tensor],
    config: ParallelConfig,
) -> LossResult:
    ...
```

### Docstrings

Use Google-style docstrings:

```python
def calculate_shards(tensor: torch.Tensor, num_shards: int) -> list[torch.Tensor]:
    """Split a tensor into equal shards.

    Args:
        tensor: The tensor to split.
        num_shards: Number of shards to create.

    Returns:
        A list of tensor shards.

    Raises:
        ValueError: If tensor cannot be evenly divided.
    """
    ...
```

### Error Messages

Make error messages actionable:

```python
# Good
raise ConfigurationError(
    "data_parallel must be >= 1",
    details={"provided": value, "field": "data_parallel"},
)

# Bad
raise ValueError("Invalid value")
```

### Immutability

Prefer immutable data structures:

```python
# Good - frozen dataclass
@dataclass(frozen=True)
class ParallelConfig:
    data_parallel: int = 1

# Good - tuple instead of list for config
gpu_types: tuple[str, ...] = ("A100", "H100")
```

## Testing

disTensor has three layers of testing, and most changes should touch at least two of them:

1. **Unit tests** in `tests/` — fast, in-process, no Docker. This is where algorithmic correctness lives.
2. **Sandbox scenarios** in `sandbox/scenarios/` — full stack under Docker Compose (coordinator + workers + runner). This is where real gRPC and P2P paths get exercised.
3. **Cloud sandbox** — adds Postgres, Redis, MinIO, and the HTTP API on top of the sandbox. This is where cloud-touching code (auth, allocations, billing, telemetry) gets validated.

New code should land with unit tests. Changes that touch the runtime (primitives, sync, training orchestration, hub, node) should also land with a sandbox scenario or an extension to an existing one.

### Test Structure

Tests mirror the package layout one-for-one. If you add `distensor/foo/bar.py`, its test goes in `tests/foo/test_bar.py`:

```
distensor/primitives/ring_allreduce.py   →  tests/primitives/test_allreduce.py
distensor/sync/ring_allreduce.py         →  tests/sync/test_ring_allreduce.py
distensor/sync/tp_sync.py                →  tests/sync/test_tp_sync.py
distensor/cloud/services/auth.py         →  tests/cloud/services/test_auth.py
```

When you're looking for a pattern to copy, find the test next to the closest existing module.

### Writing Tests

We use [absltest](https://abseil.io/docs/python/guides/testing) from Google's Abseil library. Every test file ends with an `absltest.main()` entry point so you can run it directly:

```python
from absl.testing import absltest

import distensor as ds


class TestParallelConfig(absltest.TestCase):
    """Tests for ParallelConfig dataclass."""

    def test_defaults(self) -> None:
        """Default values should create valid config."""
        config = ds.ParallelConfig()
        self.assertEqual(config.data_parallel, 1)

    def test_validation_rejects_zero(self) -> None:
        """Zero parallelism should raise ConfigurationError."""
        with self.assertRaises(ds.ConfigurationError):
            ds.ParallelConfig(data_parallel=0)


if __name__ == "__main__":
    absltest.main()
```

Guidelines:

- **Name tests by behavior, not by method.** `test_validation_rejects_zero` is better than `test_init`.
- **One assertion per behavior.** If a test needs multiple assertions to describe the same behavior, that's fine — but don't pile unrelated checks into one test.
- **Prefer `torch.testing.assert_close`** for tensor comparisons instead of `assertEqual`, so you get tolerance-aware messages.
- **Don't mock what you can run.** In-process simulation (see below) is cheap and catches real bugs; mocks drift.

### Running Tests

```bash
# Full suite
make test
uv run python -m pytest tests/

# Unittest discovery (useful if you want a verbose run)
uv run python -m unittest discover -t . -s tests -p 'test_*.py' -v

# A single test module, run directly (every test file has an absltest.main())
python tests/core/test_config.py
python tests/primitives/test_allreduce.py
python tests/sync/test_ring_allreduce.py -v

# Linting & formatting
uv run ruff check distensor tests
uv run ruff format distensor tests
```

### Kernels & Collective Primitives

Low-level collectives live in two places:

- [`distensor/primitives/`](distensor/primitives/) — the portable `CollectiveOp` interface (`AllReduce`, `AllGather`, `ReduceScatter`, `Scatter`, `Broadcast`, `Gather`) with algorithm variants (ring, tree, butterfly, hierarchical, recursive-halving-doubling) and compression codecs.
- [`distensor/sync/`](distensor/sync/) — ring implementations wired into the real communication backend (`ring_allreduce.py`, `ring_allgather.py`, `ring_reducescatter.py`) plus the `TPSyncExecutor`, `PPTransferExecutor`, and `DPSyncExecutor` that use them.

Each directory has its own README explaining the contracts — read those first:

- [`distensor/primitives/README.md`](distensor/primitives/README.md)
- [`distensor/sync/README.md`](distensor/sync/README.md)

**To add a new kernel or collective algorithm:**

1. Subclass the appropriate base from `distensor/primitives/base.py` (`AllReduceOp`, `AllGatherOp`, etc.). Implement `execute(tensor, context, **kwargs)` and `estimate_time(...)`.
2. Register it via the decorator so `ExecutionPlan` can resolve it by name:
   ```python
   from distensor.primitives.base import AllReduceOp
   from distensor.primitives.registry import register_collective

   @register_collective("my_allreduce")
   class MyAllReduce(AllReduceOp):
       def execute(self, tensor, context, **kwargs):
           ...
   ```
3. Add unit tests in `tests/primitives/` (or `tests/sync/` for ring variants). Use **simulation mode** — primitives accept an `all_tensors` kwarg that lets you test the reduction math without any real networking:
   ```python
   op = RingAllReduce(reduce_op=ReduceOp.SUM)
   participants = [Participant(worker_id=f"w{i}", rank=i) for i in range(4)]
   context = CollectiveContext(participants=participants)
   all_tensors = [torch.ones(5) * (i + 1) for i in range(4)]
   result = op.execute(torch.zeros(5), context, all_tensors=all_tensors)
   torch.testing.assert_close(result, torch.ones(5) * 10)
   ```
   `tests/primitives/test_allreduce.py` and `tests/sync/test_ring_allreduce.py` are the canonical templates.
4. For correctness under a real topology — real gRPC, real workers, real P2P — add or extend a sandbox scenario (next section).

The same pattern applies to compression codecs (`distensor/primitives/compression.py` → `tests/primitives/test_compression.py`) and to PP/DP synchronizers in `distensor/sync/`.

### Sandbox Testing

Unit tests cover the math. The **sandbox** covers the system: it spins up a coordinator, 8 workers, and a runner under Docker Compose, so your code runs against real gRPC control-plane calls and real P2P data-plane transfers.

```bash
make sandbox-up                              # Coordinator + 8 workers + runner
make sandbox-logs                            # Tail logs
make sandbox-down                            # Cleanup

# Run a scenario
make sandbox-scenario SCENARIO=dp_only       # DP=2
make sandbox-scenario SCENARIO=tp_only       # TP=2
make sandbox-scenario SCENARIO=dp_tp_pp      # Full 3D (DP=2, TP=2, PP=2)
make sandbox-scenario SCENARIO=zero3_dp      # ZeRO-3 sharding
make sandbox-scenario SCENARIO=grad_correctness
make sandbox-scenario SCENARIO=user_loop_dp  # User-facing Trainer API with DP
make sandbox-scenario SCENARIO=user_loop_3d  # User-facing Trainer API with 3D
```

Scenarios are plain Python files under [`sandbox/scenarios/`](sandbox/scenarios/). Each one builds a `ParallelConfig`, hands it to `SandboxOrchestrator`, and drives training. To validate a new collective, sync pattern, or pipeline schedule end-to-end, copy the scenario that's closest to your code path, wire in your changes, and run it through `make sandbox-scenario SCENARIO=<name>`. See [`sandbox/README.md`](sandbox/README.md) for scenario authoring and the network-fault harness.

**Cloud sandbox** — use this when your change touches the hub registry, auth, allocations, telemetry, or anything served by the HTTP API. It adds Postgres, Redis, MinIO, and the FastAPI cloud app on top of the plain sandbox:

```bash
make sandbox-cloud-up                        # Hub + workers + cloud API + PG/Redis/MinIO
make sandbox-cloud-migrate                   # alembic upgrade head against sandbox DB
make sandbox-cloud-seed                      # Seed dev trainer+provider accounts, print API keys
make sandbox-cloud-scenario SCENARIO=user_loop_dp
make sandbox-cloud-logs
make sandbox-cloud-down                      # Tear down and remove volumes
```

If you add a new DB model or change an existing one, generate a migration with `make cloud-db-migrate MSG='...'` and verify it applies cleanly against the sandbox DB via `make sandbox-cloud-migrate` before opening a PR.

## Documentation

User-facing docs are Sphinx + MyST under [`docs/`](docs/). Every public module, class, and function needs a Google-style docstring (see [Docstrings](#docstrings) above).

```bash
make docs-build                              # Build HTML to docs/_build/html
make docs-serve                              # Build and serve on :8080
make docs-ui                                 # Copy built docs into the console app
```

**Architecture documentation follows a C4 zoom hierarchy** — `context.rst` is the outermost view, `overview.rst` zooms to containers, and each subsystem page is the component zoom. Each page picks *one* zoom level. Ports, service names, proto methods, and wire formats live on exactly one page; everywhere else links to it.

**ADRs for load-bearing decisions.** Any change that alters a wire protocol, a stored schema, shifts responsibility between hub/cloud/worker/trainer, breaks public API, or changes a load-bearing invariant (driver-mediated execution, explicit sharding, immutable `ExecutionPlan`, hybrid registry) gets an ADR in [`docs/architecture/decisions/`](docs/architecture/decisions/). Copy `template.md`, number sequentially, keep it under two pages. ADRs are immutable once accepted — supersede with a new one, don't edit.

**No aspirational APIs.** Every code snippet, signature, and field name in docs must match real source. Document what exists; don't document TODOs. Update diagrams in the same PR as the code they describe.

## Pull Request Process

1. **Title:** Clear, concise description of the change
2. **Description:** Explain what and why, not how
3. **Tests:** All new code must have tests
4. **Documentation:** Update docs if API changes
5. **Changelog:** Add entry to CHANGELOG.md

### PR Checklist

- [ ] Unit tests pass (`make test`)
- [ ] Linting passes (`uv run ruff check distensor tests`)
- [ ] Formatting applied (`uv run ruff format distensor tests`)
- [ ] Runtime changes validated in the sandbox (`make sandbox-scenario SCENARIO=...`)
- [ ] Cloud-touching changes validated in the cloud sandbox (`make sandbox-cloud-scenario ...`)
- [ ] DB schema changes include an Alembic migration, verified via `make sandbox-cloud-migrate`
- [ ] Docstrings updated for any public API changes
- [ ] ADR added under `docs/architecture/decisions/` for load-bearing changes
- [ ] Changelog updated

## Contribution Areas

| Area | Description | Difficulty |
|------|-------------|------------|
| Documentation | Tutorials, API docs, examples | Beginner |
| Bug Fixes | Fix reported issues | Beginner-Intermediate |
| Platform Support | Windows/macOS/Linux improvements | Intermediate |
| Compression Methods | Gradient compression techniques | Intermediate |
| Custom Partitioners | Partitioning strategies | Intermediate |
| New Collectives | AllReduce variants | Advanced |
| Device Backends | TPU, AMD support | Advanced |

## Questions?

- Open an issue for bugs or feature requests
- Start a discussion for questions or ideas

Thank you for contributing!

