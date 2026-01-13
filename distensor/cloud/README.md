# disTensor Cloud

Production cloud control plane for the disTensor compute marketplace.

## Overview

This module transforms the open-source disTensor training framework into a production cloud service. It provides:

- **Persistent Storage**: PostgreSQL for durable state, Redis for ephemeral data
- **Multi-tenant Services**: Authentication, authorization, and isolation
- **HTTP API**: FastAPI-based dashboards and integrations
- **gRPC Enhancements**: Auth and metering interceptors
- **Observability**: Prometheus metrics and structured logging

## Hub ↔ Cloud Separation

The disTensor production deployment has two co-located services with distinct responsibilities:

| Component | Protocol | Role | Critical Path? |
|-----------|----------|------|----------------|
| **Hub** (`distensor.hub`) | gRPC :50051 | Worker orchestration, version validation, training control | Yes |
| **Cloud** (`distensor.cloud`) | HTTP :8000 | Dashboards, SDK, allocations, billing | No |

**Key principle**: The Hub is the **single source of truth** for worker state.

### Data Flow Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     PRODUCTION DATA FLOW                             │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│   Workers ──────► Hub (gRPC :50051)                                 │
│                    │                                                 │
│                    ├─► RegisterNode (with version validation)       │
│                    │    └─► Redis: worker:{id} (hash)               │
│                    │    └─► Postgres: Worker row (durable)          │
│                    │                                                 │
│                    └─► HeartbeatNode (HOT PATH)                     │
│                         └─► Redis only: O(1) update                 │
│                                                                      │
│                         ┌─────────────────────────────────────┐     │
│                         │          REDIS                       │     │
│                         │  worker:{id} → endpoint, status      │     │
│                         │  workers:active → Set of node_ids    │     │
│                         │  heartbeat:{id} → TTL auto-expiry    │     │
│                         └─────────────────────────────────────┘     │
│                                      │                               │
│                                      ▼ (read)                        │
│   UI/SDK ────────► Cloud API (HTTP :8000)                           │
│                    │                                                 │
│                    ├─► GET /workers ──► Redis (status, endpoint)    │
│                    │                 ──► Postgres (provider, trust) │
│                    │                                                 │
│                    └─► Runs, Allocations, Usage ──► Postgres        │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### Storage Responsibilities

| Storage | Data | Purpose |
|---------|------|---------|
| **Redis** | endpoint, status, heartbeat, region | O(1) lookups for millions of workers |
| **Postgres** | provider_id, trust_score, capabilities | Durable records, billing, audit |

### Separation Benefits

- **Failure isolation**: If the HTTP API goes down, training continues
- **Independent scaling**: Different traffic patterns (gRPC real-time vs HTTP bursty)
- **Clean auth models**: Worker credentials vs user/provider API keys
- **Performance**: Heartbeats hit Redis only (no database writes on critical path)

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         UI Layer                              │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐  │
│  │ Admin Dashboard│  │Trainer Dashboard│  │  Provider App  │  │
│  └───────┬────────┘  └───────┬────────┘  └───────┬────────┘  │
└──────────┼───────────────────┼───────────────────┼───────────┘
           │                   │                   │
           ▼                   ▼                   ▼
┌──────────────────────────────────────────────────────────────┐
│                   HTTP API (FastAPI)                          │
│          /runs | /workers | /allocations | /usage            │
└──────────────────────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────────┐
│                   Cloud Services                              │
│  AuthService │ RunService │ AllocationService │ Accounting   │
└──────────────────────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────────┐
│                   Storage Layer                               │
│        PostgreSQL (durable) │ Redis (ephemeral)               │
└──────────────────────────────────────────────────────────────┘
```

## Quick Start

### Development with Docker

```bash
# Start all services
docker compose -f docker-compose.cloud.yml up -d

# Run migrations
cd distensor/cloud/db
alembic upgrade head

# Start the API (outside Docker for development)
python -m distensor.cloud.api.main --reload
```

### Configuration

Set environment variables or use `CloudConfig`:

```python
from distensor.cloud.config import CloudConfigBuilder

config = CloudConfigBuilder.from_env()
# Or manually:
config = CloudConfig(
    database_url="postgresql://user:pass@localhost:5432/distensor",
    redis_url="redis://localhost:6379/0",
    environment="dev",
)
```

## Module Structure

```
distensor/cloud/
├── __init__.py           # Package exports
├── config.py             # CloudConfig settings
├── db/
│   ├── base.py           # SQLAlchemy base, session management
│   ├── models.py         # User, Provider, Worker, Run, Allocation, etc.
│   └── migrations/       # Alembic migrations
├── cache/
│   └── redis_client.py   # Redis wrapper for heartbeats, leases, worker state
├── services/
│   ├── auth.py           # API key and run credentials
│   ├── worker_registry.py # Worker queries (reads from Redis + Postgres)
│   ├── allocation.py     # Matchmaking and leasing
│   ├── run.py            # Run lifecycle management
│   ├── accounting.py     # Usage tracking (ledger)
│   └── telemetry.py      # Metrics and logs ingestion
├── api/
│   ├── main.py           # FastAPI application factory
│   ├── deps.py           # Dependency injection
│   ├── schemas.py        # Pydantic models
│   ├── websocket.py      # Real-time updates
│   └── routers/          # API endpoints (workers is READ-ONLY)
├── grpc/
│   └── interceptor.py    # AuthInterceptor, MeteringInterceptor
├── registry/
│   ├── hybrid.py         # HybridNodeRegistry (Redis + Postgres) ← Hub uses this
│   ├── nodes.py          # PostgresNodeRegistry (Postgres-only, legacy)
│   └── runs.py           # PostgresRunRegistry
└── observability/
    ├── metrics.py        # Prometheus metrics
    ├── logging.py        # Structured JSON logging
    └── operations.py     # Admin operations (revoke, drain, audit)
```

## Storage Schema

### Redis (Ephemeral Worker State)

Active worker state is stored in Redis for O(1) lookups:

| Key Pattern | Type | Data |
|-------------|------|------|
| `worker:{node_id}` | Hash | endpoint, p2p_endpoint, status, region, gpu_type, etc. |
| `workers:active` | Set | All active node_ids |
| `workers:by_region:{region}` | Set | Node_ids in a region |
| `workers:by_backend:{backend}` | Set | Node_ids by compute backend |
| `workers:by_status:{status}` | Set | Node_ids by status (idle/busy) |
| `heartbeat:{node_id}` | String (TTL) | Last heartbeat timestamp (auto-expires) |

### PostgreSQL (Durable Records)

The cloud uses PostgreSQL for persistent data:

- **users**: Trainer accounts
- **providers**: Compute provider accounts
- **workers**: Durable worker records (provider_id, trust_score, capabilities)
- **runs**: Training job records
- **allocations**: Run↔Worker leases
- **ledger_events**: Append-only usage tracking
- **api_keys**: Authentication tokens

Run migrations:
```bash
cd distensor/cloud/db
alembic upgrade head
```

## API Endpoints

### Trainer Endpoints
- `POST /runs` - Create a run
- `GET /runs` - List runs
- `GET /runs/{id}` - Run details
- `PATCH /runs/{id}/progress` - Update progress
- `POST /runs/{id}/cancel` - Cancel run

### Provider Endpoints (Read-Only for Workers)
- `GET /workers` - List workers for provider
- `GET /workers/{id}` - Worker details
- `DELETE /workers/{id}` - Remove worker from fleet (provider-initiated)

> **Note**: Worker registration and heartbeats are handled by the Hub gRPC service.
> Workers must call `MeshService.RegisterNode` and `MeshService.HeartbeatNode`.

### Admin Endpoints
- `GET /admin/providers` - List providers
- `GET /admin/workers` - List all workers
- `POST /admin/workers/{id}/revoke` - Revoke worker
- `GET /admin/runs/{id}/audit` - Export audit trail

### WebSocket
- `WS /ws/runs/{id}` - Real-time run updates

## Authentication

MVP uses API keys:

```python
from distensor.cloud.services.auth import AuthService

auth = AuthService(session, redis)

# Create API key for user
raw_key, api_key = auth.create_api_key(
    owner_id=user_id,
    owner_type="user",
    name="My API Key",
    scopes=["runs:write", "runs:read"],
)

# Validate API key
result = auth.validate_api_key(raw_key)
if result.success:
    print(f"User: {result.user_id}")
```

## Metrics

Prometheus metrics available at `/metrics`:

- `distensor_http_requests_total` - HTTP request counts
- `distensor_http_request_duration_seconds` - Request latency
- `distensor_allocations_requested_total` - Allocation attempts
- `distensor_workers_total` - Registered workers
- `distensor_runs_active` - Active runs

## Operational Procedures

The OperationsService provides day-one required operations:

```python
from distensor.cloud.observability import OperationsService

ops = OperationsService(session, redis, accounting)

# Revoke a worker immediately
result = ops.revoke_worker("node-123", reason="Suspected fraud")

# Drain allocations gracefully
count = ops.drain_run_allocations(run_id, reason="Run cancelled")

# Export audit trail for disputes
audit = ops.export_audit_trail(run_id)

# Check system health
health = ops.check_system_health()
```

## License

Apache 2.0
