.PHONY: proto test lint format clean dev sandbox-up sandbox-down sandbox-scale sandbox-logs sandbox-test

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

# Sandbox mesh emulator commands

# make sandbox-up      # Start coordinator + 2 workers
# make sandbox-scale   # Start coordinator + 4 workers
# make sandbox-logs    # View logs
# make sandbox-down    # Stop and cleanup

# # Run tests
# make test                          # All tests (skips Docker tests)
# SANDBOX_RUNNING=1 make sandbox-test  # With Docker sandbox

sandbox-up:
	docker compose -p distensor_sandbox -f sandbox/docker-compose.yml up -d --build

sandbox-down:
	docker compose -p distensor_sandbox -f sandbox/docker-compose.yml down -v --remove-orphans

sandbox-scale:
	docker compose -p distensor_sandbox -f sandbox/docker-compose.yml up -d --build --scale worker=4

sandbox-logs:
	docker compose -p distensor_sandbox -f sandbox/docker-compose.yml logs -f

sandbox-test:
	uv run python -m unittest discover -t . -s tests/sandbox -p 'test_*.py' -v
