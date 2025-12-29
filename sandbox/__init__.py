"""Sandbox for distributed training integration testing.

Provides Docker-based distributed training simulation with:
- Coordinator (Hub) + N workers in configurable topology
- Full gRPC services with P2P communication
- Network shaping and fault injection
- Uses production modules (Trainer, DistributedModel, etc.)

Usage:
    From host machine:
    ```bash
    # Start mesh with all workers
    docker compose -f sandbox/docker-compose.yml up -d

    # Run a scenario
    docker compose exec runner python -m sandbox.runner --scenario dp_only

    # View logs
    docker compose logs -f runner
    ```

    From within runner container:
    ```python
    from sandbox.orchestrator import SandboxOrchestrator
    from distensor.core.config import ParallelConfig

    orch = SandboxOrchestrator("coordinator:50051", "/checkpoints")
    config = ParallelConfig(data_parallel=2, tensor_parallel=1, pipeline_parallel=1)
    result = orch.run_training(config, epochs=2)
    ```
"""

__all__ = [
    "MeshHarness",
    "SandboxOrchestrator",
    "ToyTransformer",
    "build_stage_mapping",
    "build_tp_spec",
]


def __getattr__(name: str):
    """Lazy import to avoid loading dependencies in containers."""
    if name == "MeshHarness":
        from sandbox.harness import MeshHarness

        return MeshHarness

    if name == "SandboxOrchestrator":
        from sandbox.orchestrator import SandboxOrchestrator

        return SandboxOrchestrator

    if name == "ToyTransformer":
        from sandbox.models import ToyTransformer

        return ToyTransformer

    if name == "build_stage_mapping":
        from sandbox.models import build_stage_mapping

        return build_stage_mapping

    if name == "build_tp_spec":
        from sandbox.models import build_tp_spec

        return build_tp_spec

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
