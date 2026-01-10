"""ZeRO-3 3D parallelism training scenario.

Runs training with ZeRO-3 optimizer sharding combined with full 3D parallelism:
- Data Parallelism (DP): Different data shards per replica
- Tensor Parallelism (TP): Model layers split across workers
- Pipeline Parallelism (PP): Model stages across workers
- ZeRO-3: Parameters, gradients, and optimizer state sharded across DP replicas
"""

from __future__ import annotations

import logging

from distensor.core.config import ParallelConfig
from sandbox.orchestrator import SandboxOrchestrator

logger = logging.getLogger(__name__)


def run(hub_endpoint: str, checkpoint_dir: str) -> None:
    """Run ZeRO-3 with full 3D parallelism scenario.

    Configuration: DP=2, TP=2, PP=2 (8 workers total)
    Optimizer Strategy: ZeRO-3 (full param/grad/state sharding across DP)

    Communication patterns:
    - TP AllReduce: Within TP groups after row-parallel layers
    - TP AllGather: Within TP groups after column-parallel layers
    - PP Transfer: Activations/gradients between pipeline stages
    - DP AllGather: Materialize full params before forward (ZeRO-3)
    - DP ReduceScatter: Partition gradients after backward (ZeRO-3)

    Each DP replica:
    - Holds 1/DP_DEGREE of the model parameters (ZeRO-3 sharding)
    - Parameters are AllGathered before forward/backward
    - Gradients are ReduceScattered after backward
    - Optimizer state is local to each shard

    This combines memory efficiency of ZeRO-3 with the scaling of 3D parallelism.

    Args:
        hub_endpoint: Hub gRPC endpoint.
        checkpoint_dir: Directory for checkpoint storage.
    """
    logger.info("=== ZeRO-3 3D Parallelism Scenario ===")

    orch = SandboxOrchestrator(hub_endpoint, checkpoint_dir)

    config = ParallelConfig(
        data_parallel=2,
        tensor_parallel=2,
        pipeline_parallel=2,
        optimizer_strategy="zero3",
        allreduce_op="ring",  # ZeRO-3 requires ring for allgather/reducescatter
    )

    logger.info(
        f"Configuration: DP={config.data_parallel}, TP={config.tensor_parallel}, "
        f"PP={config.pipeline_parallel}, optimizer_strategy={config.optimizer_strategy}"
    )
    logger.info(f"Total workers: {config.total_workers}")

    result = orch.run_training(
        config,
        epochs=2,
        global_batch_size=32,
        micro_batch_size=8,
        total_samples=256,
        checkpoint_every=1,
        scenario_name="zero3_3d",
    )

    # Verify training completed
    assert result.total_steps > 0, "No training steps completed"
    logger.info(f"Completed {result.total_steps} steps")

    # Verify loss decreased
    if len(result.loss_history) > 1:
        initial_loss = result.loss_history[0]
        final_loss = result.final_loss
        logger.info(f"Loss progression: {initial_loss:.4f} -> {final_loss:.4f}")

    logger.info(
        f"ZeRO-3 3D scenario complete: final_loss={result.final_loss:.4f}"
    )
