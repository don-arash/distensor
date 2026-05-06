# CLAUDE.md

Guidance for Claude Code when working in this repo.

## Project

**disTensor** — decentralized distributed training platform for large-scale ML on heterogeneous consumer compute. Explicit 4D parallelism (DP / TP / PP / SP), PyTorch semantics, driver-mediated execution (user process orchestrates; hub coordinates topology; workers sync directly P2P).

For architecture detail, read `docs/architecture/` (C4-structured: `system-design/context.rst` → `overview.rst` → subsystem pages). **Do not duplicate that content here.**

## Common Commands

### Dev setup
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # install uv
uv pip install -e ".[dev]"
make dev                                          # sync deps + generate protos
```

### Code quality
```bash
make lint         # ruff
make format       # ruff format
make proto        # regenerate from .proto
make clean        # wipe generated proto + caches
make test         # full absltest suite
```

Run a single test: `python tests/<path>/test_<thing>.py` or
`uv run python -m unittest discover -t . -s tests -p 'test_*.py' -v`.

### Sandbox (Docker)
```bash
make sandbox-up                                   # 1 coord + 8 workers + runner
make sandbox-scenario SCENARIO=<name>             # dp_only | tp_only | dp_tp_pp | user_loop_dp | user_loop_3d
make sandbox-down
make sandbox-cloud-{up,down,logs,migrate,seed}    # sandbox + full cloud stack
make sandbox-cloud-scenario SCENARIO=<name>
make sandbox-console                              # console pointed at sandbox cloud API
```

### Cloud control plane
```bash
make cloud-up                                     # Postgres + Redis + MinIO + Prometheus
make cloud-db-migrate MSG='...'                   # new Alembic migration
make cloud-db-upgrade / cloud-db-downgrade
make cloud-api                                    # FastAPI :8000 (dev)
make cloud-hub                                    # gRPC hub :50051
```

### Services (CLI)
```bash
distensor-hub --port 50051 --host 0.0.0.0
distensor-node --hub localhost:50051 --device cuda:0
distensor-node-daemon --hub localhost:50051
```

### Provider node app
```bash
make install-node-app
distensor-server {run,start,stop,restart,status,setup,logs}
distensor                                         # TUI dashboard
make package-macos                                # .pkg installer
```

### Console (web UI)
```bash
make console-install / console-dev / console-build
```
Vite dev server on :5173, proxies `/api` → :8000.

### Docs (Sphinx)
```bash
make docs-build / docs-serve / docs-ui
```

### Versioning
```bash
make bump-{patch,minor,major,pre}                 # commitizen
make changelog
make hooks-install                                # commit-msg hook (conventional commits)
```

### Role-specific installs
`make install-{trainer,worker,worker-cuda,worker-mlx,cloud,dev,sandbox,node-app}`

## Directory Notes

Most of the tree is self-explanatory from `ls`. Non-obvious bits:

- `distensor/` — core library (training, hub, node, cloud, comm, sync, nn, optim, etc.). Tests mirror structure in `tests/`.
- `distributions/` — provider node app. **Separate packages**, no dep on `distensor` core. `server/` (supervisor + status endpoint), `tui/` (Textual dashboard), `macos/` (LaunchAgent + installer).
- `ui/` — pnpm monorepo. `apps/console/` is the React SPA; `packages/api-client/` is the shared TS client.
- `plan/` — internal plans. New implementation plans go in `plan/implementation/YYYY-MM-DD-<slug>.md`; design/spec exploration in `plan/thoughts/`; scratch todos in `plan/todos/`. Not shipped.
- `docs/` — user-facing Sphinx site (docs.distensor.com). **Never put internal plans, specs, or `superpowers/` artifacts here** — they cause drift and confuse readers. If a `superpowers:writing-plans` skill or similar tool defaults to `docs/superpowers/plans/`, override the path to `plan/implementation/`.
- `sandbox/` — Docker scenarios + test harness.

## Code Style

### Guardrails
- Production-ready only: no simulations, placeholders, or speculative code.
- Terse. Minimal indirection. No dead code. Single-level try/except.
- Comments: default to none. Write a comment only when *why* is non-obvious.

### Exceptions
- All custom exceptions in `distensor.core.exceptions`, inheriting from `DisTensorError`.
- Use specific types (`ConfigurationError`, `ConnectionError`, `TopologyError`, ...).

### Docstrings & types
- Public modules/classes/functions: Google-style docstrings (Args/Returns/Raises).
- Complete type annotations on public functions. Modern typing (`list`, `dict`, `X | None`). `TypeAlias` for complex types.

### Tests
- `absl-py` (absltest) via pytest. Mirror source layout under `tests/`.
- Test names describe behavior.

### Protobuf / gRPC
- `make proto` after `.proto` changes. Generated files (`*_pb2*.py`) are gitignored and excluded from linting.
- Translate types via `distensor.comm.converters`.
- Adding a service: define in `.proto` → `make proto` → implement in `distensor.hub` or `distensor.node` → add client wrapper in `distensor.comm.clients`.

## Architecture Documentation Rules

- **C4 zoom hierarchy.** `architecture/system-design/context.rst` = outermost (actors + external systems). `overview.rst` = container zoom (Hub, Cloud, Mesh). Subsystem pages (control-plane, data-plane, training-stack, worker-nodes, supporting-systems) = component zoom. Each page picks **one** zoom level.
- **One source of truth per fact.** Ports, service names, proto methods, wire formats live on one page. Everywhere else links. Restating is the #1 cause of doc drift.
- **ADRs for load-bearing decisions.** `docs/architecture/decisions/`, copy `template.md`, number sequentially, ≤ 2 pages. Immutable once accepted — supersede with a new ADR rather than editing.
- **ADR triggers:** alters a load-bearing invariant (driver-mediated execution, explicit sharding, hub/cloud split, immutable ExecutionPlan, hybrid registry); changes a wire protocol or stored schema; shifts responsibility between Hub / Cloud / Worker / Trainer; breaks public API.
- **Diagrams update in the same PR as the code.** The PR template's "Architecture impact" section enforces this.
- **No aspirational APIs.** Every snippet, signature, and field name in docs must match real source. Document what exists.

## Execution Modes

`local` (single process) · `local_distributed` (multi-process, local sockets) · `local_workers` (in-process sim) · `sandbox` (Docker) · `cloud` (full infra). Set via `ds.init(mode=...)`.

## Tech Stack

Python 3.10+ · PyTorch 2.0+ · gRPC/protobuf · FastAPI/Uvicorn · PostgreSQL (SQLAlchemy + Alembic + asyncpg) · Redis · Prometheus + OpenTelemetry · absl-py/pytest · Ruff (line length 100) · React + Vite + TS (pnpm) · Textual (TUI) · uv + pnpm · Hatchling · Docker Compose · Sphinx + MyST · safetensors.

## Production Notes

1. **Hub state:** in-memory for standalone; `HybridNodeRegistry` (Redis + Postgres) via `distensor.cloud` for production.
2. **Two planes:** Hub gRPC `:50051` = orchestration source of truth. Cloud API HTTP `:8000` = dashboards / SDK / billing, non-critical path.
3. **TP** is on the critical path — needs NVLink/InfiniBand for good perf.
4. **1F1B** reduces but does not eliminate pipeline bubble.
5. **ZeRO-3** available for parameter sharding.
6. **Auth:** API keys with role scopes (User, Provider, Admin); gRPC interceptors handle auth + metering.
