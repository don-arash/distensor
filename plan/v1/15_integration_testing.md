# Plan 15: Integration & Testing - End-to-End Validation

## Overview

Establish comprehensive testing infrastructure that validates the entire system works correctly across all modes, from local development through production. This plan covers testing strategy, CI/CD setup, and example implementations.

---

## Objectives

1. Define testing strategy for each module
2. Set up CI/CD pipeline with GitHub Actions
3. Create integration tests for full training flows
4. Build example implementations for documentation
5. Establish performance benchmarking

---

## Deliverables

### D15.1: Test Structure

```
tests/
├── unit/
│   ├── test_core/
│   ├── test_mesh/
│   ├── test_graph/
│   ├── test_nn/
│   ├── test_optim/
│   ├── test_data/
│   ├── test_primitives/
│   └── test_results/
├── integration/
│   ├── test_local_mode.py
│   ├── test_local_distributed.py
│   ├── test_training_loop.py
│   └── test_checkpoint.py
├── e2e/
│   ├── test_gpt2_training.py
│   ├── test_llama_inference.py
│   └── test_large_model.py
├── performance/
│   ├── bench_collectives.py
│   ├── bench_throughput.py
│   └── bench_memory.py
└── conftest.py               # Shared fixtures
```

### D15.1b: Test Environments (Docker Sandbox)

The default integration environment is the **Sandbox Mesh Emulator** from Plan 03.5.

- **Required (PR/CI):** Docker Compose sandbox mesh (deterministic, fast)
- **Optional (nightly/manual):** Docker Swarm sandbox mesh (scale/scheduling realism, heavier)

Integration tests should prefer the compose harness and only opt into swarm for scale/chaos realism scenarios.

### D15.2: Testing Strategy by Module

| Module | Unit Tests | Integration Tests | E2E Tests |
|--------|-----------|-------------------|-----------|
| core | Session, config validation | Mode switching | - |
| mesh | Cache, profiling | Server queries | - |
| graph | Node classification, estimation | Full model analysis | - |
| nn | Sharding configs | Model wrapping | Full training |
| optim | Gradient clipping | Sync behavior | - |
| data | Source iteration, batching | Streaming | - |
| primitives | Algorithm correctness | Collective execution | - |
| results | Attribution, timing | - | - |

### D15.3: CI/CD Pipeline

**GitHub Actions Workflow:**

```yaml
jobs:
  lint:
    - uv run ruff check
    - uv run ruff format --check
  
  test-unit:
    # Unit tests MUST NOT depend on Docker (fast, hermetic).
    # Uses absl-py testing framework
    - uv run python -m pytest tests/unit
  
  test-integration:
    # Integration tests MAY depend on Docker (Plan 03.5 sandbox mesh).
    # Uses absl-py testing framework
    - uv run python -m pytest tests/integration
  
  test-e2e:
    # Uses absl-py testing framework
    - uv run python -m pytest tests/e2e (on GPU runners)
  
  build:
    - uv run python -m build
    - uv run python -c "import distensor as ds; print(ds.__version__)"
```

### D15.4: Example Implementations

```
examples/
├── quickstart/
│   ├── simple_training.py      # Minimal example
│   └── README.md
├── models/
│   ├── gpt2_training.py
│   ├── llama_finetuning.py
│   └── custom_model.py
├── parallelism/
│   ├── data_parallel.py
│   ├── tensor_parallel.py
│   ├── pipeline_parallel.py
│   └── 4d_parallel.py
├── large_models/
│   ├── 70b_lora.py
│   └── meta_device.py
└── custom/
    ├── custom_collective.py
    └── custom_partitioner.py
```

### D15.5: Performance Benchmarks

**Benchmark Suite:**
- Collective operation throughput
- End-to-end training throughput
- Memory usage accuracy
- Scaling efficiency (weak/strong)

**Reporting:**
- Automated benchmark runs on releases
- Performance regression detection
- Public benchmark results

### D15.6: Test Fixtures

**Common Fixtures:**
```python
# Using absl.testing framework
from absl.testing import absltest

class TestExample(absltest.TestCase):
    def setUp(self):
        ds.init(mode="local")
    
    def tearDown(self):
        ds.reset()
    
    def test_something(self):
        session = ds.get_session()
        self.assertIsNotNone(session)
```

---

## Design Philosophy Alignment

| Principle | How This Plan Addresses It |
|-----------|---------------------------|
| **Layered Control** | Tests validate all sharding levels |
| **User Owns Training Loop** | E2E tests use realistic training loops |
| **Open Source** | Clear examples for community |

---

## Dependencies

- **External:** absl-py (for testing), torch (for examples)
- **Internal:** All previous plans

---

## Success Criteria

1. >90% test coverage on core modules
2. CI pipeline runs on every PR
3. E2E tests pass on real models
4. Examples are runnable and documented
5. Performance benchmarks are reproducible

