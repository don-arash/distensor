.PHONY: help
.PHONY: proto test lint format clean dev
.PHONY: install install-dev install-sandbox install-trainer install-worker install-cloud
.PHONY: cloud-up cloud-down cloud-logs cloud-db-migrate cloud-db-upgrade cloud-db-downgrade cloud-api cloud-hub
.PHONY: ui-install ui-dev ui-build ui-trainer ui-admin ui-provider ui-landing
.PHONY: docs-build docs-serve docs-ui
.PHONY: sandbox-up sandbox-down sandbox-logs sandbox-scenario
.PHONY: sandbox-cloud-up sandbox-cloud-down sandbox-cloud-logs sandbox-cloud-scenario sandbox-cloud-migrate

.DEFAULT_GOAL := help

# ============================================================================
# Help
# ============================================================================

help:
	@echo "disTensor Development Makefile"
	@echo ""
	@echo "Development:"
	@echo "  make dev              Full dev setup (sync deps + generate protos)"
	@echo "  make proto            Regenerate protobuf Python files"
	@echo "  make test             Run all tests"
	@echo "  make lint             Run linting (auto-fix with make format)"
	@echo "  make format           Format code (auto-fix)"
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
	@echo "  make ui-trainer       Run trainer dashboard only"
	@echo "  make ui-admin         Run admin dashboard only"
	@echo "  make ui-provider      Run provider app only"
	@echo "  make ui-landing       Run landing page only"
	@echo "  make ui-build         Build all dashboards for production (includes docs)"
	@echo ""
	@echo "Docs (Sphinx):"
	@echo "  make docs-build       Build Sphinx docs to docs/_build/html"
	@echo "  make docs-serve       Build and serve docs locally (port 8080)"
	@echo "  make docs-ui          Build docs and copy into UI apps"
	@echo ""
	@echo "Sandbox (standalone, Docker-based local cluster):"
	@echo "  make sandbox-up       Start standalone coordinator + 8 workers"
	@echo "  make sandbox-down     Stop and cleanup"
	@echo "  make sandbox-logs     View logs"
	@echo "  make sandbox-scenario Run scenario (SCENARIO=dp_only|tp_only|dp_tp_pp)"
	@echo ""
	@echo "Sandbox with Cloud (uses cloud control plane):"
	@echo "  make sandbox-cloud-up      Start cloud hub + 8 workers + API"
	@echo "  make sandbox-cloud-down    Stop sandbox cloud"
	@echo "  make sandbox-cloud-logs    View sandbox cloud logs"
	@echo "  make sandbox-cloud-scenario Run scenario against cloud"
	@echo "  make sandbox-cloud-migrate  Run DB migrations in sandbox"
	@echo ""
	@echo "CI/CD (see Makefile.ci):"
	@echo "  make -f Makefile.ci help    Show CI/CD targets"

# ============================================================================
# Core Development
# ============================================================================

dev:
	uv sync --all-extras
	$(MAKE) proto

proto:
	uv run python scripts/gen_proto.py

test:
	uv run python -m pytest tests/ -v --tb=short

lint:
	uv run ruff check distensor tests sandbox

format:
	uv run ruff check --fix distensor tests sandbox
	uv run ruff format distensor tests sandbox

clean:
	rm -f distensor/proto/*_pb2.py distensor/proto/*_pb2.pyi
	rm -f distensor/proto/*_pb2_grpc.py distensor/proto/*_pb2_grpc.pyi
	rm -rf .ruff_cache .pytest_cache .mypy_cache
	rm -rf dist *.egg-info
	rm -rf docs/_build
	rm -rf ui/apps/trainer-dashboard/public/docs
	rm -rf ui/apps/admin-dashboard/public/docs
	rm -rf ui/apps/provider-app/public/docs
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

# ============================================================================
# Installation (role-specific extras)
# ============================================================================

install:
	uv pip install -e .

install-dev:
	uv pip install -e ".[dev]"

install-sandbox:
	uv pip install -e ".[sandbox]"

install-trainer:
	uv pip install -e ".[trainer]"

install-worker:
	uv pip install -e ".[worker]"

install-cloud:
	uv pip install -e ".[cloud]"

# ============================================================================
# Cloud Control Plane
# ============================================================================

-include .env
export

MSG ?= auto

cloud-up:
	docker compose -f docker-compose.cloud.yml up -d postgres redis minio minio-setup prometheus
	@echo "Waiting for services to be healthy..."
	@sleep 3
	@echo "Cloud infrastructure is up!"
	@echo "  Postgres: localhost:5432"
	@echo "  Redis:    localhost:6379"
	@echo "  MinIO:    localhost:9000 (console: localhost:9001)"
	@echo "  Prometheus: localhost:9090"

cloud-down:
	docker compose -f docker-compose.cloud.yml down -v --remove-orphans

cloud-logs:
	docker compose -f docker-compose.cloud.yml logs -f

cloud-db-migrate:
	cd distensor/cloud/db && alembic revision --autogenerate -m "$(MSG)"

cloud-db-upgrade:
	cd distensor/cloud/db && alembic upgrade head

cloud-db-downgrade:
	cd distensor/cloud/db && alembic downgrade -1

cloud-api:
	uv run python -m distensor.cloud.api.main --reload

cloud-hub:
	uv run python -m distensor.hub

# ============================================================================
# UI (React dashboards)
# ============================================================================

ui-install:
	cd ui && pnpm install

ui-dev: ui-install
	cd ui && pnpm dev

ui-trainer: ui-install
	cd ui && pnpm dev:trainer

ui-admin: ui-install
	cd ui && pnpm dev:admin

ui-provider: ui-install
	cd ui && pnpm dev:provider

ui-landing: ui-install
	cd ui && pnpm dev:landing

ui-build: ui-install docs-ui
	cd ui && pnpm build

# ============================================================================
# Docs (Sphinx)
# ============================================================================

docs-build:
	uv run python -m sphinx -b html docs docs/_build/html

docs-serve: docs-build
	@echo "Serving docs at http://localhost:8080"
	cd docs/_build/html && python -m http.server 8080

docs-ui: docs-build
	rm -rf ui/apps/trainer-dashboard/public/docs
	rm -rf ui/apps/admin-dashboard/public/docs
	rm -rf ui/apps/provider-app/public/docs
	mkdir -p ui/apps/trainer-dashboard/public/docs
	mkdir -p ui/apps/admin-dashboard/public/docs
	mkdir -p ui/apps/provider-app/public/docs
	cp -R docs/_build/html/. ui/apps/trainer-dashboard/public/docs
	cp -R docs/_build/html/. ui/apps/admin-dashboard/public/docs
	cp -R docs/_build/html/. ui/apps/provider-app/public/docs

# ============================================================================
# Sandbox (standalone local cluster)
# ============================================================================

SCENARIO ?= dp_only

sandbox-up:
	docker compose -p distensor -f sandbox/docker-compose.yml up -d --build

sandbox-down:
	docker compose -p distensor -f sandbox/docker-compose.yml down -v --remove-orphans

sandbox-logs:
	docker compose -p distensor -f sandbox/docker-compose.yml logs -f

sandbox-scenario:
	docker compose -p distensor -f sandbox/docker-compose.yml exec runner python -m sandbox.runner --scenario $(SCENARIO)

# ============================================================================
# Sandbox with Cloud Control Plane
# ============================================================================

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

sandbox-cloud-down:
	docker compose -p distensor-cloud -f sandbox/docker-compose.cloud.yml down -v --remove-orphans

sandbox-cloud-logs:
	docker compose -p distensor-cloud -f sandbox/docker-compose.cloud.yml logs -f

sandbox-cloud-scenario:
	docker compose -p distensor-cloud -f sandbox/docker-compose.cloud.yml exec runner python -m sandbox.runner --scenario $(SCENARIO)

sandbox-cloud-migrate:
	docker compose -p distensor-cloud -f sandbox/docker-compose.cloud.yml exec api sh -c "cd /app/distensor/cloud/db && alembic upgrade head"
