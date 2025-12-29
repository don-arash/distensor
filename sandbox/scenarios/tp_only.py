"""TP-only training scenario.

Runs training with tensor parallelism only (2 TP ranks).
Model weights are sharded across workers.
"""

from __future__ import annotations

import logging

from distensor.core.config import ParallelConfig
from sandbox.orchestrator import SandboxOrchestrator

logger = logging.getLogger(__name__)


def run(hub_endpoint: str, checkpoint_dir: str) -> None:
    """Run TP-only training scenario.

    Configuration: DP=1, TP=2, PP=1 (2 workers total)

    Each worker:
    - Has a shard of the model weights
    - Processes the same micro-batch
    - AllReduce for TP sync during forward/backward

    Args:
        hub_endpoint: Hub gRPC endpoint.
        checkpoint_dir: Directory for checkpoint storage.
    """
    logger.info("=== TP-Only Scenario ===")

    orch = SandboxOrchestrator(hub_endpoint, checkpoint_dir)

    config = ParallelConfig(
        data_parallel=1,
        tensor_parallel=2,
        pipeline_parallel=1,
    )

    result = orch.run_training(
        config,
        epochs=2,
        global_batch_size=16,  # Smaller since no DP
        micro_batch_size=8,
        total_samples=128,
        checkpoint_every=1,
        scenario_name="tp_only",
    )

    # Verify training completed
    assert result.total_steps > 0, "No training steps completed"
    logger.info(f"Completed {result.total_steps} steps")

    # Verify checkpoint
    assert orch.verify_checkpoint("tp_only"), "Checkpoint verification failed"

    logger.info(
        f"TP-only scenario complete: "
        f"loss {result.loss_history[0]:.4f} -> {result.final_loss:.4f}"
    )

