"""Full 3D parallelism scenario (DP + TP + PP).

Runs training with all three parallelism dimensions active.
"""

from __future__ import annotations

import logging

from distensor.core.config import ParallelConfig
from sandbox.orchestrator import SandboxOrchestrator

logger = logging.getLogger(__name__)


def run(hub_endpoint: str, checkpoint_dir: str) -> None:
    """Run full 3D parallelism training scenario.

    Configuration: DP=2, TP=2, PP=2 (8 workers total)

    Worker layout (DP_rank, TP_rank, PP_stage):
    - Workers 0-3: PP stage 0 (embed + first layers)
    - Workers 4-7: PP stage 1 (last layers + head)

    Communication patterns:
    - DP: AllReduce gradients across DP replicas
    - TP: AllReduce within TP groups during forward/backward
    - PP: P2P activation/gradient transfer between stages

    Args:
        hub_endpoint: Hub gRPC endpoint.
        checkpoint_dir: Directory for checkpoint storage.
    """
    logger.info("=== DP+TP+PP Scenario ===")

    orch = SandboxOrchestrator(
        hub_endpoint,
        checkpoint_dir,
        num_layers=4,  # More layers for PP=2
    )

    config = ParallelConfig(
        data_parallel=2,
        tensor_parallel=2,
        pipeline_parallel=2,
    )

    result = orch.run_training(
        config,
        epochs=2,
        global_batch_size=64,
        micro_batch_size=8,
        total_samples=256,
        checkpoint_every=1,
        scenario_name="dp_tp_pp",
    )

    # Verify training completed
    assert result.total_steps > 0, "No training steps completed"
    logger.info(f"Completed {result.total_steps} steps")

    # Loss must vary across steps. Audit scenario: a stubbed trainer that
    # reports the same loss every step would pass the "total_steps > 0"
    # assertion silently; this one catches that failure mode. The check
    # is "more than one distinct value", not "monotone decreasing", so
    # it is robust to legitimate noise in early training.
    distinct_losses = len({round(loss, 8) for loss in result.loss_history})
    assert distinct_losses > 1, (
        f"Loss did not vary across {len(result.loss_history)} steps — "
        f"every step reported the same value. This is the signature of "
        f"a stubbed forward/backward pass or a silent optimizer no-op."
    )

    # Verify checkpoint (manifest, shard files present, torch-loadable,
    # SHA-256 matches disk bytes, distinct (dp,tp,pp) rank coordinates).
    assert orch.verify_checkpoint("dp_tp_pp"), "Checkpoint verification failed"

    logger.info(
        f"DP+TP+PP scenario complete: "
        f"loss {result.loss_history[0]:.4f} -> {result.final_loss:.4f}, "
        f"workers={config.total_workers}, "
        f"distinct_losses={distinct_losses}/{len(result.loss_history)}"
    )
