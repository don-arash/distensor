.PHONY: proto test lint format clean dev sandbox-up sandbox-down sandbox-logs sandbox-test sandbox-scenario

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

# Full development setup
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
