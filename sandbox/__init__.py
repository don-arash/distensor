"""Sandbox mesh emulator for integration testing (dev-only).

Provides Docker-based distributed training simulation with:
- Coordinator + 8 workers in 2x2x2 (DP x TP x PP) topology
- Full gRPC services with P2P communication
- Network shaping and fault injection
- Data pipeline integration
- Weight distribution testing
- Checkpoint save/load testing

Note: Harness classes (MeshHarness, CheckpointHarness) require the 'docker' package
and are only used when running tests from outside the containers. The coordinator
and worker servers do not need these imports.
"""

__all__ = [
    "CheckpointHarness",
    "CheckpointVerificationResult",
    "FaultInjectionResult",
    "MeshHarness",
    "TrainingHarness",
    "compare_model_weights",
    "create_test_distributed_model",
    "run_checkpoint_integration_tests",
    "verify_checkpoint",
]


def __getattr__(name: str):
    """Lazy import to avoid loading docker/test dependencies in containers."""
    if name == "MeshHarness":
        from sandbox.harness import MeshHarness

        return MeshHarness

    if name == "TrainingHarness":
        from sandbox.training_harness import TrainingHarness

        return TrainingHarness

    if name in (
        "CheckpointHarness",
        "CheckpointVerificationResult",
        "FaultInjectionResult",
        "compare_model_weights",
        "create_test_distributed_model",
        "run_checkpoint_integration_tests",
        "verify_checkpoint",
    ):
        from sandbox import checkpoint_harness

        return getattr(checkpoint_harness, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
