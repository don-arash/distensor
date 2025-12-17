"""Attribution tracking for distributed training results.

This module provides the Attribution dataclass for tracking provenance
of training results - which workers, stages, and data produced each result.
Essential for debugging distributed training issues.

Example:
    Analyzing attribution:

    >>> attr = result.attribution
    >>> print(f"DP replicas used: {attr.dp_replicas_used}")
    >>> print(f"Bottleneck stage: {attr.get_bottleneck_stage()}")
    >>> print(f"Stage balance: {attr.get_stage_balance():.2%}")
    >>> print(f"All workers: {attr.get_all_workers()}")
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Attribution:
    """Attribution of training results to workers and stages.

    Tracks which workers participated in each pipeline stage, timing per stage,
    and data shard assignments. Used for debugging and "blame analysis" when
    results are unexpected.

    Attributes:
        dp_replicas_used: Which data parallel replicas participated.
        workers_by_stage: Mapping from stage ID to list of worker UUIDs.
        stage_forward_times_ms: Forward pass time per stage in milliseconds.
        stage_backward_times_ms: Backward pass time per stage in milliseconds.
        micro_batch_workers: Per micro-batch stage-to-worker mapping.
    """

    dp_replicas_used: tuple[int, ...] = field(default_factory=tuple)
    workers_by_stage: dict[int, tuple[str, ...]] = field(default_factory=dict)
    stage_forward_times_ms: dict[int, float] = field(default_factory=dict)
    stage_backward_times_ms: dict[int, float] = field(default_factory=dict)
    micro_batch_workers: tuple[dict[int, str], ...] = field(default_factory=tuple)

    def get_bottleneck_stage(self) -> int | None:
        """Find the stage with the longest total execution time.

        Returns:
            Stage ID of the bottleneck, or None if no stage data.
        """
        if not self.stage_forward_times_ms and not self.stage_backward_times_ms:
            return None

        all_stages = set(self.stage_forward_times_ms.keys()) | set(
            self.stage_backward_times_ms.keys()
        )
        if not all_stages:
            return None

        stage_totals = {}
        for stage in all_stages:
            fwd = self.stage_forward_times_ms.get(stage, 0.0)
            bwd = self.stage_backward_times_ms.get(stage, 0.0)
            stage_totals[stage] = fwd + bwd

        return max(stage_totals, key=stage_totals.get)  # type: ignore[arg-type]

    def get_all_workers(self) -> set[str]:
        """Get all worker UUIDs that participated in this result.

        Returns:
            Set of worker UUID strings.
        """
        workers: set[str] = set()
        for worker_list in self.workers_by_stage.values():
            workers.update(worker_list)
        for mb_mapping in self.micro_batch_workers:
            workers.update(mb_mapping.values())
        return workers

    def get_stage_balance(self) -> float:
        """Compute stage balance as min/max stage time ratio.

        A value of 1.0 means perfect balance; lower values indicate imbalance.

        Returns:
            Balance ratio between 0.0 and 1.0, or 1.0 if insufficient data.
        """
        all_stages = set(self.stage_forward_times_ms.keys()) | set(
            self.stage_backward_times_ms.keys()
        )
        if len(all_stages) < 2:
            return 1.0

        stage_totals = []
        for stage in all_stages:
            fwd = self.stage_forward_times_ms.get(stage, 0.0)
            bwd = self.stage_backward_times_ms.get(stage, 0.0)
            stage_totals.append(fwd + bwd)

        max_time = max(stage_totals)
        min_time = min(stage_totals)

        if max_time <= 0:
            return 1.0
        return min_time / max_time

    def get_worker_times(self) -> dict[str, float]:
        """Aggregate total time per worker across all stages.

        Returns:
            Dictionary mapping worker UUID to total time in milliseconds.
        """
        worker_times: dict[str, float] = {}

        for stage, workers in self.workers_by_stage.items():
            fwd = self.stage_forward_times_ms.get(stage, 0.0)
            bwd = self.stage_backward_times_ms.get(stage, 0.0)
            stage_time = fwd + bwd

            # Distribute stage time equally among workers at that stage
            if workers:
                time_per_worker = stage_time / len(workers)
                for worker in workers:
                    worker_times[worker] = worker_times.get(worker, 0.0) + time_per_worker

        return worker_times

    def get_slowest_worker(self) -> str | None:
        """Find the worker with the highest total execution time.

        Returns:
            Worker UUID of the slowest worker, or None if no worker data.
        """
        worker_times = self.get_worker_times()
        if not worker_times:
            return None
        return max(worker_times, key=worker_times.get)  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict for UI forwarding."""
        return {
            "dp_replicas_used": list(self.dp_replicas_used),
            "workers_by_stage": {str(k): list(v) for k, v in self.workers_by_stage.items()},
            "stage_forward_times_ms": {str(k): v for k, v in self.stage_forward_times_ms.items()},
            "stage_backward_times_ms": {str(k): v for k, v in self.stage_backward_times_ms.items()},
            "micro_batch_workers": [
                {str(k): v for k, v in mb.items()} for mb in self.micro_batch_workers
            ],
            "bottleneck_stage": self.get_bottleneck_stage(),
            "stage_balance": self.get_stage_balance(),
            "all_workers": list(self.get_all_workers()),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Attribution":
        """Create Attribution from a dictionary.

        Args:
            d: Dictionary from previous to_dict() call.

        Returns:
            Attribution instance.
        """
        workers_by_stage_raw = d.get("workers_by_stage", {})
        workers_by_stage = {int(k): tuple(v) for k, v in workers_by_stage_raw.items()}

        fwd_times_raw = d.get("stage_forward_times_ms", {})
        fwd_times = {int(k): float(v) for k, v in fwd_times_raw.items()}

        bwd_times_raw = d.get("stage_backward_times_ms", {})
        bwd_times = {int(k): float(v) for k, v in bwd_times_raw.items()}

        mb_workers_raw = d.get("micro_batch_workers", [])
        mb_workers = tuple({int(k): v for k, v in mb.items()} for mb in mb_workers_raw)

        return cls(
            dp_replicas_used=tuple(d.get("dp_replicas_used", [])),
            workers_by_stage=workers_by_stage,
            stage_forward_times_ms=fwd_times,
            stage_backward_times_ms=bwd_times,
            micro_batch_workers=mb_workers,
        )
