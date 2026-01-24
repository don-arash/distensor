"""Distributed optimizer step orchestration (SyncGradients + OptimizerStepCommand)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TYPE_CHECKING

from distensor.proto import JobId, OptimizerStepCommand, PipelineCommand, ReductionOp, SyncGradients

if TYPE_CHECKING:
    from collections.abc import Mapping

    from distensor.comm import ClientManager


def distributed_optimizer_step(
    client_managers: Mapping[str, ClientManager],
    *,
    current_step: int,
    job_id: str,
    grad_clip: float,
    allreduce_algorithm: str = "ring",
    optimizer_strategy: str = "dp",
) -> float:
    """Execute distributed optimizer step across workers.

    Steps:
    1. SyncGradients with reduction_op=MEAN (DP AllReduce or ZeRO ReduceScatter).
    2. OptimizerStepCommand with optional gradient clipping and zero_grad_after.

    Args:
        client_managers: Map of worker_id to ClientManager.
        current_step: Current training step.
        job_id: Job identifier.
        grad_clip: Gradient clipping norm (0 = no clipping).
        allreduce_algorithm: Algorithm for collective ops (e.g., "ring", "tree").
        optimizer_strategy: Optimizer strategy ("dp", "zero1", "zero2", "zero3").

    Returns:
        Maximum gradient norm reported by workers.

    Example:
        >>> from distensor.training.optimizer_step import distributed_optimizer_step
        >>> # client_managers is a mapping of worker_id -> ClientManager
        >>> max_norm = distributed_optimizer_step(
        ...     client_managers,
        ...     current_step=0,
        ...     job_id="job-123",
        ...     grad_clip=1.0,
        ... )
    """
    max_grad_norm = 0.0
    sync_id = f"grad_sync_{current_step + 1}"

    sync_cmd = PipelineCommand(
        sync=SyncGradients(
            sync_id=sync_id,
            reduction_op=ReductionOp.REDUCTION_OP_MEAN,
            param_names=[],
            job_id=JobId(uuid=job_id),
            allreduce_algorithm=allreduce_algorithm,
            optimizer_strategy=optimizer_strategy,
        )
    )

    def run_sync(manager: ClientManager) -> float:
        results = list(manager.worker.execute_command(iter([sync_cmd])))
        return max((r.grad_norm for r in results), default=0.0)

    with ThreadPoolExecutor(max_workers=len(client_managers)) as executor:
        futures = [executor.submit(run_sync, m) for m in client_managers.values()]
        for fut in as_completed(futures):
            max_grad_norm = max(max_grad_norm, fut.result())

    opt_cmd = PipelineCommand(
        optimizer_step=OptimizerStepCommand(
            job_id=JobId(uuid=job_id),
            step=current_step + 1,
            gradient_clip_norm=grad_clip if grad_clip > 0 else 0.0,
            zero_grad_after=True,
        )
    )

    def run_opt(manager: ClientManager) -> float:
        results = list(manager.worker.execute_command(iter([opt_cmd])))
        return max((r.grad_norm for r in results), default=0.0)

    with ThreadPoolExecutor(max_workers=len(client_managers)) as executor:
        futures = [executor.submit(run_opt, m) for m in client_managers.values()]
        for fut in as_completed(futures):
            max_grad_norm = max(max_grad_norm, fut.result())

    return max_grad_norm


__all__ = ["distributed_optimizer_step"]
