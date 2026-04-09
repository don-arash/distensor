# Add OpenTelemetry tracing to cloud observability

**Priority:** Medium
**Component:** `distensor/cloud/observability/`
**Labels:** `feature`, `observability`, `cloud`

## Problem

CLAUDE.md lists "OpenTelemetry" in the technology stack and "OpenTelemetry tracing" in the cloud observability description. The `cloud/observability/` package contains logging (`logging.py`), Prometheus metrics (`metrics.py`), and operational utilities (`operations.py`) — but **zero tracing code**. There are no imports of `opentelemetry` anywhere in the package.

## Context

The observability stack is currently:
- **Logging**: Structured JSON via `configure_logging()` / `get_logger()`
- **Metrics**: Prometheus counters/histograms via `MetricsMiddleware`
- **Tracing**: Missing entirely

For a distributed system with gRPC hub, HTTP API, and P2P worker communication, distributed tracing is essential for debugging latency issues across the control plane and understanding request flow through the system.

## Requirements

### Core

- `distensor/cloud/observability/tracing.py`:
  - `init_tracing(service_name, endpoint)` — configure OTel `TracerProvider` with OTLP exporter
  - `get_tracer(name)` — return a configured tracer
  - Support console exporter for dev, OTLP for production
- FastAPI integration: instrument incoming HTTP requests (auto-create spans)
- gRPC integration: instrument hub gRPC server and client calls

### Spans to create

- HTTP API: automatic per-request spans (FastAPI middleware or OTel instrumentation)
- gRPC Hub services: per-RPC spans with method name, worker ID, job ID
- Training orchestration: per-step spans with microbatch count, DP rank
- Checkpoint operations: per-save/load spans with shard info

### Context propagation

- HTTP → gRPC: trace context propagated from API calls to hub RPCs
- Hub → Worker: trace context in gRPC metadata for worker commands
- Worker → Worker: trace context in P2P transfers (optional, lower priority)

## Acceptance criteria

- [ ] `cloud/observability/tracing.py` exists with `init_tracing()` and `get_tracer()`
- [ ] FastAPI app instrumented (spans appear for API requests)
- [ ] gRPC hub server instrumented (spans appear for RPCs)
- [ ] Traces export to OTLP endpoint when configured
- [ ] Console exporter works in dev mode
- [ ] `cloud/observability/__init__.py` exports tracing utilities
- [ ] Docker compose includes Jaeger or OTel Collector for local dev
- [ ] Trace context propagates from HTTP API through to hub gRPC calls

## Files to touch

- `distensor/cloud/observability/tracing.py` — new
- `distensor/cloud/observability/__init__.py` — export
- `distensor/cloud/api/app.py` — instrument FastAPI
- `distensor/hub/server.py` — instrument gRPC
- `docker/docker-compose.cloud.yml` — add Jaeger/OTel Collector
- `pyproject.toml` — add `opentelemetry-*` dependencies to cloud extras

## References

- OpenTelemetry Python SDK: `opentelemetry-sdk`, `opentelemetry-api`
- Auto-instrumentation: `opentelemetry-instrumentation-fastapi`, `opentelemetry-instrumentation-grpc`
- OTLP exporter: `opentelemetry-exporter-otlp`
- Existing Prometheus metrics: `distensor/cloud/observability/metrics.py`
