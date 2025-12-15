.PHONY: proto test lint format clean dev

# Generate protobuf Python files from .proto sources
proto:
	uv run python scripts/gen_proto.py

# Run all tests (absltest)
test:
	uv run python -m unittest discover -s tests -p 'test_*.py' -v

# Run linting
lint:
	uv run ruff check distensor tests

# Format code
format:
	uv run ruff format distensor tests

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
