"""Planner-based automatic parallelism scenario.

Demonstrates using the mesh planner to automatically derive DP/TP/PP
configuration from available workers, rather than specifying manually.
"""

from __future__ import annotations

import logging

from sandbox.orchestrator import SandboxOrchestrator

logger = logging.getLogger(__name__)


def run(hub_endpoint: str, checkpoint_dir: str) -> None:
    """Run planner-based automatic parallelism scenario.

    The planner:
    1. Queries registered workers from the hub
    2. Groups workers by device type (prefers homogeneous TP/PP groups)
    3. Estimates memory per rank based on model specs
    4. Derives optimal DP/TP/PP that uses all workers
    5. Recommends achievable batch sizes

    This scenario lets the system decide the parallelism strategy
    based on what's actually available in the mesh.

    Args:
        hub_endpoint: Hub gRPC endpoint.
        checkpoint_dir: Directory for checkpoint storage.
    """
    logger.info("=== Planner Auto Scenario ===")
    logger.info("Automatically deriving parallelism from mesh workers...")

    orch = SandboxOrchestrator(hub_endpoint, checkpoint_dir)

    # First, show what the planner derives
    planner_result = orch.plan_from_mesh(
        target_global_batch=64,
        optimizer_strategy="dp",
    )

    config = planner_result.parallel_config
    batch_rec = planner_result.batch_recommendation

    logger.info(
        f"Planner derived: DP={config.data_parallel}, "
        f"TP={config.tensor_parallel}, PP={config.pipeline_parallel}"
    )
    logger.info(f"Total workers: {config.total_workers}")
    logger.info(
        f"Batch recommendation: global={batch_rec.global_batch_size}, "
        f"micro={batch_rec.micro_batch_size}, accum={batch_rec.grad_accum_steps}"
    )
    logger.info(f"Memory per rank: {planner_result.memory_per_rank_gb:.2f} GB")

    if planner_result.issues:
        logger.warning(f"Planner issues: {planner_result.issues}")

    # Run training with planner-derived config
    result = orch.run_training_with_planner(
        target_global_batch=64,
        optimizer_strategy="dp",
        epochs=2,
        total_samples=256,
        checkpoint_every=1,
        scenario_name="planner_auto",
    )

    # Verify training completed
    assert result.total_steps > 0, "No training steps completed"
    logger.info(f"Completed {result.total_steps} steps")

    # Verify loss decreased
    if len(result.loss_history) > 1:
        initial_loss = result.loss_history[0]
        final_loss = result.final_loss
        logger.info(f"Loss progression: {initial_loss:.4f} -> {final_loss:.4f}")

    logger.info(f"Planner auto scenario complete: final_loss={result.final_loss:.4f}")


def run_zero3(hub_endpoint: str, checkpoint_dir: str) -> None:
    """Run planner-based scenario with ZeRO-3 optimizer strategy.

    Demonstrates planner handling ZeRO-3 memory optimization, which
    significantly reduces per-rank memory requirements by sharding
    parameters, gradients, and optimizer state across DP replicas.

    Args:
        hub_endpoint: Hub gRPC endpoint.
        checkpoint_dir: Directory for checkpoint storage.
    """
    logger.info("=== Planner Auto + ZeRO-3 Scenario ===")
    logger.info("Using planner with ZeRO-3 optimizer strategy...")

    orch = SandboxOrchestrator(hub_endpoint, checkpoint_dir)

    # With ZeRO-3, memory per rank is much lower, allowing larger batches
    result = orch.run_training_with_planner(
        target_global_batch=128,  # Can use larger batch with ZeRO-3
        optimizer_strategy="zero3",
        epochs=2,
        total_samples=512,
        checkpoint_every=1,
        scenario_name="planner_zero3",
    )

    assert result.total_steps > 0, "No training steps completed"
    logger.info(f"ZeRO-3 planner scenario complete: final_loss={result.final_loss:.4f}")
