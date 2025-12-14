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

### Test Structure

Tests are located in `tests/` mirroring the package structure:

```
tests/
├── __init__.py
├── core/
│   ├── __init__.py
│   ├── test_session.py
│   ├── test_config.py
│   ├── test_modes.py
│   └── test_exceptions.py
```

### Writing Tests

We use [absltest](https://abseil.io/docs/python/guides/testing) from Google's Abseil library:

```python
from absl.testing import absltest

import distensor as ds


class TestParallelConfig(absltest.TestCase):
    """Tests for ParallelConfig dataclass."""

    def test_defaults(self) -> None:
        """Default values should create valid config."""
        config = ds.ParallelConfig()
        self.assertEqual(config.data_parallel, 1)
        self.assertEqual(config.total_workers, 1)

    def test_validation_rejects_zero(self) -> None:
        """Zero parallelism should raise ConfigurationError."""
        with self.assertRaises(ds.ConfigurationError):
            ds.ParallelConfig(data_parallel=0)


if __name__ == "__main__":
    absltest.main()
```

### Running Tests

```bash
# Run all tests with pytest (discovers absltest tests)
uv run python -m pytest tests/

# Run individual test file
python tests/core/test_config.py

# Run with verbose output
python tests/core/test_config.py -v
```

## Pull Request Process

1. **Title:** Clear, concise description of the change
2. **Description:** Explain what and why, not how
3. **Tests:** All new code must have tests
4. **Documentation:** Update docs if API changes
5. **Changelog:** Add entry to CHANGELOG.md

### PR Checklist

- [ ] Tests pass (`uv run python -m pytest tests/`)
- [ ] Linting passes (`uv run ruff check distensor tests`)
- [ ] Formatting applied (`uv run ruff format distensor tests`)
- [ ] Documentation updated (if applicable)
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

