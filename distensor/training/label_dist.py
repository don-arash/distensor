"""Label distribution to last-stage workers.

Handles streaming labels to workers at the final pipeline stage
so they can compute loss locally without round-tripping to coordinator.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from distensor.core.exceptions import CommunicationError
from distensor.data.streaming import serialize_tensor

if TYPE_CHECKING:
    import torch

    from distensor.comm import ClientManager
    from distensor.hub.registry.topology import TopologyAssignment

logger = logging.getLogger(__name__)


@dataclass
class LabelSendResult:
    """Result from sending labels to a worker.

    Attributes:
        worker_id: Target worker ID.
        micro_batch_id: Micro-batch ID.
        success: Whether send succeeded.
        error: Error message if failed.
        latency_ms: Send latency in milliseconds.

    Example:
        >>> from distensor.training.label_dist import LabelSendResult
        >>> result = LabelSendResult(worker_id="w1", micro_batch_id=0, success=True)
        >>> result.success
        True
    """

    worker_id: str
    micro_batch_id: int
    success: bool = True
    error: str = ""
    latency_ms: float = 0.0


@dataclass
class LabelDistStats:
    """Statistics for label distribution.

    Attributes:
        total_sends: Total number of label sends.
        successful_sends: Number of successful sends.
        failed_sends: Number of failed sends.
        total_bytes: Total bytes sent.
        avg_latency_ms: Average latency in milliseconds.

    Example:
        >>> from distensor.training.label_dist import LabelDistStats
        >>> stats = LabelDistStats(total_sends=2, successful_sends=2, total_latency_ms=10.0)
        >>> stats.avg_latency_ms
        5.0
    """

    total_sends: int = 0
    successful_sends: int = 0
    failed_sends: int = 0
    total_bytes: int = 0
    total_latency_ms: float = 0.0

    @property
    def avg_latency_ms(self) -> float:
        """Get average latency in milliseconds.

        Example:
            >>> from distensor.training.label_dist import LabelDistStats
            >>> stats = LabelDistStats(successful_sends=1, total_latency_ms=12.0)
            >>> stats.avg_latency_ms
            12.0
        """
        if self.successful_sends == 0:
            return 0.0
        return self.total_latency_ms / self.successful_sends


class LabelDistributor:
    """Distributes labels to last-stage workers for loss computation.

    Instead of computing loss on the coordinator and sending grad_output
    back to workers, this sends labels directly to last-stage workers
    so they can compute loss locally.

    Args:
        topology: Topology assignment with worker positions.
        client_managers: Dict mapping worker_id to ClientManager.
        job_id: Job ID for labeling requests.

    Example:
        >>> distributor = LabelDistributor(
        ...     topology=topology,
        ...     client_managers=worker_clients,
        ...     job_id="job-123",
        ... )
        >>> # Send labels before forward pass reaches last stage
        >>> distributor.send_labels(micro_batch_id=0, labels=labels)
    """

    def __init__(
        self,
        topology: TopologyAssignment,
        client_managers: dict[str, ClientManager],
        job_id: str,
    ) -> None:
        self._topology = topology
        self._client_managers = client_managers
        self._job_id = job_id
        self._stats = LabelDistStats()

        # Identify last-stage workers
        self._last_stage = topology.pp_degree - 1
        self._last_stage_workers = self._get_last_stage_workers()

        logger.info(
            f"LabelDistributor initialized: last_stage={self._last_stage}, "
            f"workers={self._last_stage_workers}"
        )

    def _get_last_stage_workers(self) -> list[str]:
        """Get list of worker IDs at the last pipeline stage."""
        workers = []
        for pos in self._topology.positions:
            if pos.pp_stage == self._last_stage:
                workers.append(pos.node_id)
        return workers

    def _get_workers_for_dp_rank(self, dp_rank: int) -> list[str]:
        """Get last-stage workers for a specific DP rank."""
        workers = []
        for pos in self._topology.positions:
            if pos.pp_stage == self._last_stage and pos.dp_rank == dp_rank:
                workers.append(pos.node_id)
        return workers

    @property
    def stats(self) -> LabelDistStats:
        """Get distribution statistics.

        Example:
            >>> from distensor.training.label_dist import LabelDistributor
            >>> distributor = LabelDistributor(topology, worker_clients, job_id="job-123")
            >>> isinstance(distributor.stats, type(distributor._stats))
            True
        """
        return self._stats

    @property
    def last_stage_workers(self) -> list[str]:
        """Get list of last-stage worker IDs.

        Example:
            >>> from distensor.training.label_dist import LabelDistributor
            >>> distributor = LabelDistributor(topology, worker_clients, job_id="job-123")
            >>> isinstance(distributor.last_stage_workers, list)
            True
        """
        return list(self._last_stage_workers)

    def send_labels(
        self,
        micro_batch_id: int,
        labels: torch.Tensor,
        dp_rank: int | None = None,
    ) -> list[LabelSendResult]:
        """Send labels to last-stage workers.

        Labels are serialized and sent to all last-stage workers (or just
        those at the specified DP rank) so they can compute loss when the
        forward pass arrives.

        Args:
            micro_batch_id: Micro-batch ID to associate labels with.
            labels: Label tensor.
            dp_rank: Optional DP rank to target (sends to all if None).

        Returns:
            List of send results for each worker.

        Example:
            >>> from distensor.training.label_dist import LabelDistributor
            >>> results = LabelDistributor(topology, worker_clients, job_id="job-123").send_labels(
            ...     micro_batch_id=0,
            ...     labels=labels,
            ... )
            >>> isinstance(results, list)
            True
        """
        import time

        # Determine target workers
        if dp_rank is not None:
            target_workers = self._get_workers_for_dp_rank(dp_rank)
        else:
            target_workers = self._last_stage_workers

        if not target_workers:
            logger.warning(f"No last-stage workers found for dp_rank={dp_rank}")
            return []

        # Serialize labels
        label_bytes = serialize_tensor(labels)
        self._stats.total_bytes += len(label_bytes) * len(target_workers)

        results: list[LabelSendResult] = []

        for worker_id in target_workers:
            start_time = time.time()
            self._stats.total_sends += 1

            try:
                manager = self._client_managers.get(worker_id)
                if manager is None:
                    raise CommunicationError(
                        f"No client manager for worker {worker_id}",
                        {"worker_id": worker_id},
                    )

                # Use the worker client to set labels
                # The compute service has set_labels method
                manager.worker.set_labels(
                    job_id=self._job_id,
                    micro_batch_id=micro_batch_id,
                    labels=label_bytes,
                )

                latency_ms = (time.time() - start_time) * 1000
                self._stats.successful_sends += 1
                self._stats.total_latency_ms += latency_ms

                results.append(
                    LabelSendResult(
                        worker_id=worker_id,
                        micro_batch_id=micro_batch_id,
                        success=True,
                        latency_ms=latency_ms,
                    )
                )

                logger.debug(
                    f"Sent labels to {worker_id}: micro_batch={micro_batch_id}, "
                    f"size={len(label_bytes)}, latency={latency_ms:.1f}ms"
                )

            except Exception as e:
                latency_ms = (time.time() - start_time) * 1000
                self._stats.failed_sends += 1

                results.append(
                    LabelSendResult(
                        worker_id=worker_id,
                        micro_batch_id=micro_batch_id,
                        success=False,
                        error=str(e),
                        latency_ms=latency_ms,
                    )
                )

                logger.warning(f"Failed to send labels to {worker_id}: {e}")

        return results

    def send_labels_async(
        self,
        micro_batch_id: int,
        labels: torch.Tensor,
        dp_rank: int | None = None,
    ) -> None:
        """Send labels asynchronously (fire-and-forget).

        Same as send_labels but doesn't wait for completion or return results.
        Useful when labels can be sent in parallel with other operations.

        Args:
            micro_batch_id: Micro-batch ID to associate labels with.
            labels: Label tensor.
            dp_rank: Optional DP rank to target.

        Example:
            >>> from distensor.training.label_dist import LabelDistributor
            >>> LabelDistributor(topology, worker_clients, job_id="job-123").send_labels_async(
            ...     micro_batch_id=0,
            ...     labels=labels,
            ... )
        """
        import threading

        thread = threading.Thread(
            target=self.send_labels,
            args=(micro_batch_id, labels, dp_rank),
            daemon=True,
        )
        thread.start()

    def reset_stats(self) -> None:
        """Reset distribution statistics.

        Example:
            >>> from distensor.training.label_dist import LabelDistributor
            >>> distributor = LabelDistributor(topology, worker_clients, job_id="job-123")
            >>> distributor.reset_stats()
        """
        self._stats = LabelDistStats()
