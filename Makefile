.PHONY: help proto test lint format clean install install-dev install-sandbox install-trainer install-worker install-cloud dev sandbox-up sandbox-down sandbox-logs sandbox-test sandbox-scenario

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
	@echo "Sandbox (Docker-based local cluster):"
	@echo "  make sandbox-up       Start coordinator + 8 workers"
	@echo "  make sandbox-down     Stop and cleanup"
	@echo "  make sandbox-logs     View logs"
	@echo "  make sandbox-scenario Run scenario (SCENARIO=dp_only|tp_only|dp_tp_pp)"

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

# Full development setup (sync all dev dependencies + generate protos)
dev:
	uv sync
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
