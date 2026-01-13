.PHONY: help proto test lint format clean install install-dev install-sandbox install-trainer install-worker install-cloud dev sandbox-up sandbox-down sandbox-logs sandbox-test sandbox-scenario sandbox-cloud-up sandbox-cloud-down sandbox-cloud-logs sandbox-cloud-scenario cloud-up cloud-down cloud-logs cloud-db-migrate cloud-db-upgrade cloud-db-downgrade cloud-api cloud-hub ui-install ui-dev ui-build

.DEFAULT_GOAL := help

# Show available targets
help:
	@echo "disTensor Development Makefile"
	@echo ""
	@echo "Development:"
	@echo "  make dev              Full dev setup (sync deps + generate protos)"
	@echo "  make proto            Regenerate protobuf Python files"
	@echo "  make test             Run all tests"
	@echo "  make lint             Run linting"
	@echo "  make format           Format code"
	@echo "  make clean            Clean generated/cache files"
	@echo ""
	@echo "Installation (role-specific extras):"
	@echo "  make install          Install base package only"
	@echo "  make install-dev      Install with dev deps (linting, testing)"
	@echo "  make install-sandbox  Install with sandbox deps (docker)"
	@echo "  make install-trainer  Install with trainer SDK deps (minimal)"
	@echo "  make install-worker   Install with worker/daemon deps (telemetry)"
	@echo "  make install-cloud    Install with cloud/hub deps (HTTP, DB, metrics)"
	@echo ""
	@echo "Cloud Control Plane (Docker-based services):"
	@echo "  make cloud-up         Start Postgres, Redis, MinIO, Prometheus"
	@echo "  make cloud-down       Stop cloud infrastructure"
	@echo "  make cloud-logs       View cloud service logs"
	@echo "  make cloud-db-migrate Create new migration (MSG='description')"
	@echo "  make cloud-db-upgrade Apply pending migrations"
	@echo "  make cloud-db-downgrade Rollback last migration"
	@echo "  make cloud-api        Run HTTP API server (dev mode)"
	@echo "  make cloud-hub        Run gRPC Hub server"
	@echo ""
	@echo "UI (React dashboards):"
	@echo "  make ui-install       Install UI dependencies with pnpm"
	@echo "  make ui-dev           Run all dashboards in dev mode"
	@echo "  make ui-build         Build all dashboards for production"
	@echo ""
	@echo "Sandbox (standalone, Docker-based local cluster):"
	@echo "  make sandbox-up       Start standalone coordinator + 8 workers"
	@echo "  make sandbox-down     Stop and cleanup"
	@echo "  make sandbox-logs     View logs"
	@echo "  make sandbox-scenario Run scenario (SCENARIO=dp_only|tp_only|dp_tp_pp)"
	@echo ""
	@echo "Sandbox with Cloud (uses cloud control plane):"
	@echo "  make sandbox-cloud-up   Start cloud hub + 8 workers + API"
	@echo "  make sandbox-cloud-down Stop sandbox cloud"
	@echo "  make sandbox-cloud-logs View sandbox cloud logs"
	@echo "  make sandbox-cloud-scenario Run scenario against cloud"

# Generate protobuf Python files from .proto sources
proto:
	uv run python scripts/gen_proto.py

# Run all tests (absltest)
test:
	uv run python -m unittest discover -t . -s tests -p 'test_*.py' -v

# Run linting
lint:
	uv run ruff check distensor tests sandbox

# Format code
format:
	uv run ruff format distensor tests sandbox

# Clean generated and cache files
clean:
	rm -f distensor/proto/*_pb2.py distensor/proto/*_pb2.pyi
	rm -f distensor/proto/*_pb2_grpc.py distensor/proto/*_pb2_grpc.pyi
	rm -rf .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

# ============================================================================
# Installation targets for different roles
# ============================================================================

# Install base package only
install:
	uv pip install -e .

# Install with dev dependencies (linting, testing)
install-dev:
	uv pip install -e ".[dev]"

# Install with sandbox dependencies (docker)
install-sandbox:
	uv pip install -e ".[sandbox]"

# Install with trainer SDK dependencies (minimal, for end users)
install-trainer:
	uv pip install -e ".[trainer]"

# Install with worker/node daemon dependencies (telemetry)
install-worker:
	uv pip install -e ".[worker]"

# Install with cloud/hub dependencies (HTTP API, DB, metrics, tracing)
install-cloud:
	uv pip install -e ".[cloud]"

# ============================================================================
# Development setup
# ============================================================================

# Full development setup (sync all extras: dev, cloud, worker, sandbox + generate protos)
dev:
	uv sync --all-extras
	$(MAKE) proto

# Sandbox - 8 workers in 2x2x2 topology (2 DP x 2 TP x 2 PP)
#
# make sandbox-up       # Start coordinator + 8 workers + runner
# make sandbox-logs     # View logs
# make sandbox-scenario # Run a training scenario (SCENARIO=dp_only|tp_only|dp_tp_pp)
# make sandbox-down     # Stop and cleanup

SCENARIO ?= dp_only

sandbox-up:
	docker compose -p distensor -f sandbox/docker-compose.yml up -d --build

sandbox-down:
	docker compose -p distensor -f sandbox/docker-compose.yml down -v --remove-orphans

sandbox-logs:
	docker compose -p distensor -f sandbox/docker-compose.yml logs -f

sandbox-test:
	docker compose -p distensor -f sandbox/docker-compose.yml exec runner python -m sandbox.runner --scenario $(SCENARIO)

sandbox-scenario:
	docker compose -p distensor -f sandbox/docker-compose.yml exec runner python -m sandbox.runner --scenario $(SCENARIO)

# ============================================================================
# Sandbox with Cloud Control Plane
# ============================================================================

# Start sandbox with cloud infrastructure (Postgres, Redis, Hub, API, workers)
sandbox-cloud-up:
	docker compose -p distensor-cloud -f sandbox/docker-compose.cloud.yml up -d --build
	@echo "Waiting for services to be healthy..."
	@sleep 5
	@echo ""
	@echo "Sandbox with Cloud is up!"
	@echo "  Hub (gRPC):    localhost:50051"
	@echo "  API (HTTP):    localhost:8000"
	@echo "  Postgres:      localhost:5432"
	@echo "  Redis:         localhost:6379"
	@echo "  MinIO:         localhost:9000 (console: localhost:9001)"
	@echo ""
	@echo "Run scenarios with: make sandbox-cloud-scenario SCENARIO=dp_only"

# Stop sandbox with cloud
sandbox-cloud-down:
	docker compose -p distensor-cloud -f sandbox/docker-compose.cloud.yml down -v --remove-orphans

# View sandbox cloud logs
sandbox-cloud-logs:
	docker compose -p distensor-cloud -f sandbox/docker-compose.cloud.yml logs -f

# Run scenario against cloud hub
sandbox-cloud-scenario:
	docker compose -p distensor-cloud -f sandbox/docker-compose.cloud.yml exec runner python -m sandbox.runner --scenario $(SCENARIO)

# Run database migrations for sandbox cloud
sandbox-cloud-migrate:
	docker compose -p distensor-cloud -f sandbox/docker-compose.cloud.yml exec api sh -c "cd /app/distensor/cloud/db && alembic upgrade head"

# ============================================================================
# Cloud Control Plane (Postgres, Redis, MinIO, API, Hub)
# ============================================================================

# Load environment variables from .env if present
-include .env
export

# Migration message for new migrations
MSG ?= auto

# Start cloud infrastructure (Postgres, Redis, MinIO, Prometheus)
cloud-up:
	docker compose -f docker-compose.cloud.yml up -d postgres redis minio minio-setup prometheus
	@echo "Waiting for services to be healthy..."
	@sleep 3
	@echo "Cloud infrastructure is up!"
	@echo "  Postgres: localhost:5432"
	@echo "  Redis:    localhost:6379"
	@echo "  MinIO:    localhost:9000 (console: localhost:9001)"
	@echo "  Prometheus: localhost:9090"

# Stop cloud infrastructure
cloud-down:
	docker compose -f docker-compose.cloud.yml down -v --remove-orphans

# View cloud service logs
cloud-logs:
	docker compose -f docker-compose.cloud.yml logs -f

# Create a new Alembic migration
cloud-db-migrate:
	cd distensor/cloud/db && alembic revision --autogenerate -m "$(MSG)"

# Apply pending migrations
cloud-db-upgrade:
	cd distensor/cloud/db && alembic upgrade head

# Rollback last migration
cloud-db-downgrade:
	cd distensor/cloud/db && alembic downgrade -1

# Run HTTP API server in development mode
cloud-api:
	uv run python -m distensor.cloud.api.main --reload

# Run gRPC Hub server
cloud-hub:
	uv run python -m distensor.hub

# ============================================================================
# UI (React dashboards with pnpm)
# ============================================================================

# Install UI dependencies
ui-install:
	cd ui && pnpm install

# Run all dashboards in dev mode
ui-dev:
	cd ui && pnpm dev

# Build all dashboards for production
ui-build:
	cd ui && pnpm build

# Run individual dashboards
ui-trainer:
	cd ui && pnpm dev:trainer

ui-admin:
	cd ui && pnpm dev:admin

ui-provider:
	cd ui && pnpm dev:provider
