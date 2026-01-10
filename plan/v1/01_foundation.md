# Plan 01: Foundation - Core Module & Project Structure

## Overview

Establish the foundational structure of the `distensor` Python package, including project scaffolding, core session management, configuration dataclasses, execution modes, and the exception hierarchy.

---

## Objectives

1. Create the Python package structure with proper module organization
2. Implement the singleton session pattern for `ds.init()`
3. Define immutable configuration dataclasses
4. Implement the 5 execution modes (local → production)
5. Establish a custom exception hierarchy
6. Set up project tooling (pyproject.toml, testing, linting)

---

## Deliverables

### D1.1: Project Scaffolding

- `pyproject.toml` with modern Python packaging (PEP 517/518)
- Development dependencies: absl-py, ruff
- Package metadata for PyPI publishing
- Apache 2.0 LICENSE file
- Contributing guidelines (CONTRIBUTING.md)
- Basic README with installation and quick-start

### D1.2: Package Structure

Create the directory layout as specified in PRD Section 5.1:

```
distensor/
├── __init__.py           # Public API exports
├── core/
│   ├── __init__.py
│   ├── session.py
│   ├── config.py
│   ├── modes.py
│   └── exceptions.py
└── py.typed              # PEP 561 marker
```

### D1.3: Session Management (`core/session.py`)

**Singleton Pattern:**
- Global `_session` instance, initialized once per process
- Thread-safe initialization with proper locking
- Clear error if `ds.init()` called twice without explicit reset
- Session stores: mode, api_key, seed, and mode-specific backends

**Public API:**
- `ds.init(mode, api_key=None, seed=None)` - Initialize session
- `ds.is_initialized() -> bool` - Check initialization state
- `ds.get_session() -> Session` - Get current session (raises if not initialized)
- `ds.reset()` - Reset session (for testing)

### D1.4: Configuration Dataclasses (`core/config.py`)

**Design Choices:**
- Use `@dataclass(frozen=True)` for immutability
- All configs should be serializable to JSON/dict for transport
- Validation in `__post_init__` methods
- Type hints for all fields

**Classes to implement:**

1. `ParallelConfig`
   - `data_parallel: int` (default 1)
   - `tensor_parallel: int` (default 1)
   - `pipeline_parallel: int` (default 1)
   - `sequence_parallel: int` (default 1)
   - `allreduce_op: str` (default "ring")
   - Property: `total_workers -> int` (DP × TP × PP)
   - Validation: all degrees ≥ 1

2. `Requirements`
   - `min_gpu_memory_gb: Optional[float]`
   - `gpu_types: Optional[List[str]]`
   - `regions: Optional[List[str]]`
   - `max_workers: Optional[int]`

3. `JobConfig`
   - `timeout_hours: float` (default 24.0)
   - `packages: List[str]` (default [])
   - `environment: Dict[str, str]` (default {})

### D1.5: Execution Modes (`core/modes.py`)

**Mode Enum:**
```
Mode.LOCAL              - Single process, simulated
Mode.LOCAL_DISTRIBUTED  - Multi-process, real communication
Mode.LOCAL_WORKERS      - Real worker daemons locally
Mode.SANDBOX            - Cloud infrastructure, limited scale
Mode.PRODUCTION         - Full cloud infrastructure
```

**Mode Backends:**
- Each mode has an associated backend class that implements mode-specific behavior
- `ModeBackend` abstract base class with methods:
  - `initialize(session)`
  - `shutdown()`
  - `is_cloud() -> bool`
  - `requires_api_key() -> bool`

**Design Choice:**
- Modes should be swappable at initialization only
- Backend selection happens in `Session.__init__` based on mode
- Local modes should work fully offline

### D1.6: Exception Hierarchy (`core/exceptions.py`)

**Base Exception:**
- `DisTensorError` - Base for all disTensor exceptions

**Category Exceptions:**
- `ConfigurationError` - Invalid configuration
- `SessionError` - Session-related errors (not initialized, already initialized)
- `MeshError` - Mesh query failures
- `JobError` - Job submission/execution failures
- `CommunicationError` - Network/transport failures
- `CheckpointError` - Checkpoint save/load failures
- `ValidationError` - Input validation failures

**Design Choice:**
- All exceptions should include actionable error messages
- Include `details: Dict` field for structured error info
- Exceptions should be serializable for transport

---

## Design Philosophy Alignment

| Principle | How This Plan Addresses It |
|-----------|---------------------------|
| **Technical User Assumption** | Config dataclasses expose all parallelism parameters explicitly |
| **Layered Control** | Mode system provides progression from local dev to production |
| **User Owns Training Loop** | Session is lightweight; doesn't impose training structure |

---

## Dependencies

- **External:** None (pure Python foundation)
- **Internal:** None (this is the foundation)

---

## Testing Strategy

**Note:** As soon as Plan 03.5 exists, prefer running relevant integration/chaos coverage against the Docker sandbox mesh (compose by default; swarm optional) instead of adding more bespoke local test harnesses.

1. **Unit Tests:**
   - Session singleton behavior
   - Config validation and immutability
   - Mode initialization
   - Exception hierarchy

2. **Property Tests:**
   - Config serialization round-trip
   - ParallelConfig.total_workers calculation

3. **Integration Tests:**
   - `ds.init()` → `ds.get_session()` flow
   - Mode switching between tests (using `ds.reset()`)

---

## Open Source Considerations

- Clear docstrings with examples on all public APIs
- Type stubs for editor support
- Changelog setup (CHANGELOG.md with Keep a Changelog format)
- GitHub issue templates for bugs and features
- CI pipeline configuration (GitHub Actions)

---

## Success Criteria

1. `pip install -e .` works from source checkout
2. `import distensor as ds; ds.init(mode="local")` succeeds
3. All config dataclasses are frozen and validated
4. `uv run ruff check` passes with no errors
5. Test coverage > 90% for core module

