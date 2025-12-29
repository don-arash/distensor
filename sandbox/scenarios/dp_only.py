"""DP-only training scenario.

Runs training with data parallelism only (2 DP replicas).
Each worker processes different data batches and gradients are synchronized.
"""

from __future__ import annotations

import logging

from distensor.core.config import ParallelConfig
from sandbox.orchestrator import SandboxOrchestrator

logger = logging.getLogger(__name__)


def run(hub_endpoint: str, checkpoint_dir: str) -> None:
    """Run DP-only training scenario.

    Configuration: DP=2, TP=1, PP=1 (2 workers total)

    Each worker:
    - Has a full copy of the model
    - Processes different micro-batches
    - Gradients are AllReduced across DP replicas

    Args:
        hub_endpoint: Hub gRPC endpoint.
        checkpoint_dir: Directory for checkpoint storage.
    """
    logger.info("=== DP-Only Scenario ===")

    orch = SandboxOrchestrator(hub_endpoint, checkpoint_dir)

    config = ParallelConfig(
        data_parallel=2,
        tensor_parallel=1,
        pipeline_parallel=1,
    )

    result = orch.run_training(
        config,
        epochs=2,
        global_batch_size=32,
        micro_batch_size=8,
        total_samples=256,
        checkpoint_every=1,
        scenario_name="dp_only",
    )

    # Verify training completed
    assert result.total_steps > 0, "No training steps completed"
    logger.info(f"Completed {result.total_steps} steps")

    # Verify checkpoint
    assert orch.verify_checkpoint("dp_only"), "Checkpoint verification failed"

    logger.info(
        f"DP-only scenario complete: "
        f"loss {result.loss_history[0]:.4f} -> {result.final_loss:.4f}"
    )

