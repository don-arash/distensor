# disTensor Cloud

Production cloud control plane for the disTensor compute marketplace.

## Overview

This module transforms the open-source disTensor training framework into a production cloud service. It provides:

- **Persistent Storage**: PostgreSQL for durable state, Redis for ephemeral data
- **Multi-tenant Services**: Authentication, authorization, and isolation
- **HTTP API**: FastAPI-based dashboards and integrations
- **gRPC Enhancements**: Auth and metering interceptors
- **Observability**: Prometheus metrics and structured logging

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
│   └── redis_client.py   # Redis wrapper for heartbeats, leases, pub/sub
├── services/
│   ├── auth.py           # API key and run credentials
│   ├── worker_registry.py # Worker registration and health
│   ├── allocation.py     # Matchmaking and leasing
│   ├── run.py            # Run lifecycle management
│   ├── accounting.py     # Usage tracking (ledger)
│   └── telemetry.py      # Metrics and logs ingestion
├── api/
│   ├── main.py           # FastAPI application factory
│   ├── deps.py           # Dependency injection
│   ├── schemas.py        # Pydantic models
│   ├── websocket.py      # Real-time updates
│   └── routers/          # API endpoints
├── grpc/
│   └── interceptor.py    # AuthInterceptor, MeteringInterceptor
├── registry/
│   ├── nodes.py          # PostgresNodeRegistry
│   └── runs.py           # PostgresRunRegistry
└── observability/
    ├── metrics.py        # Prometheus metrics
    ├── logging.py        # Structured JSON logging
    └── operations.py     # Admin operations (revoke, drain, audit)
```

## Database Schema

The cloud uses PostgreSQL with these core tables:

- **users**: Trainer accounts
- **providers**: Compute provider accounts
- **workers**: Registered compute nodes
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

### Provider Endpoints
- `POST /workers` - Register worker
- `GET /workers` - List workers
- `POST /workers/{id}/heartbeat` - Heartbeat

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
