"""Pipeline schedule execution for distributed training.

Implements pipeline parallel schedules (1F1B, GPipe) that coordinate
forward and backward passes across workers at different pipeline stages.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from distensor.core.exceptions import CommunicationError
from distensor.data.streaming import serialize_tensor
from distensor.training.loss import LossConfig  # noqa: TC001

if TYPE_CHECKING:
    import torch

    from distensor.comm import BackwardResult, ClientManager, ForwardResult
    from distensor.hub.registry.topology import TopologyAssignment
    from distensor.nn.sharding import TensorParallelSpec
    from distensor.node.config import TPSyncConfig

logger = logging.getLogger(__name__)


class ScheduleType(Enum):
    """Pipeline schedule types."""

    GPIPE = "gpipe"  # All forwards, then all backwards
    ONE_F_ONE_B = "1f1b"  # Interleaved forward/backward
    INTERLEAVED = "interleaved"  # Interleaved 1F1B with multiple chunks


@dataclass
class MicroBatchResult:
    """Result from executing a micro-batch.

    Attributes:
        micro_batch_id: Micro-batch identifier.
        loss: Loss value (from last stage).
        grad_norm: Gradient norm.
        forward_time_ms: Forward pass time in milliseconds.
        backward_time_ms: Backward pass time in milliseconds.
        success: Whether execution succeeded.
        error: Error message if failed.
        stage_times: Per-stage timing breakdown.
    """

    micro_batch_id: int
    loss: float = 0.0
    grad_norm: float = 0.0
    forward_time_ms: float = 0.0
    backward_time_ms: float = 0.0
    success: bool = True
    error: str = ""
    stage_times: dict[int, dict[str, float]] = field(default_factory=dict)


@dataclass
class SchedulerStats:
    """Statistics for pipeline scheduler.

    Attributes:
        total_micro_batches: Total micro-batches executed.
        successful_micro_batches: Successful executions.
        failed_micro_batches: Failed executions.
        total_forward_ms: Total forward time.
        total_backward_ms: Total backward time.
        bubble_time_ms: Estimated pipeline bubble time.
    """

    total_micro_batches: int = 0
    successful_micro_batches: int = 0
    failed_micro_batches: int = 0
    total_forward_ms: float = 0.0
    total_backward_ms: float = 0.0
    bubble_time_ms: float = 0.0

    @property
    def avg_forward_ms(self) -> float:
        """Average forward time per micro-batch."""
        if self.successful_micro_batches == 0:
            return 0.0
        return self.total_forward_ms / self.successful_micro_batches

    @property
    def avg_backward_ms(self) -> float:
        """Average backward time per micro-batch."""
        if self.successful_micro_batches == 0:
            return 0.0
        return self.total_backward_ms / self.successful_micro_batches


class PipelineScheduler:
    """Executes pipeline parallel schedules across workers.

    Coordinates forward and backward passes across pipeline stages,
    handling activation transfers between stages and loss computation
    at the final stage.

    Args:
        topology: Topology assignment with worker positions.
        client_managers: Dict mapping worker_id to ClientManager.
        job_id: Job ID for requests.
        schedule_type: Pipeline schedule type (default: 1F1B).

    Example:
        >>> scheduler = PipelineScheduler(
        ...     topology=topology,
        ...     client_managers=worker_clients,
        ...     job_id="job-123",
        ...     schedule_type="1f1b",
        ... )
        >>> results = scheduler.execute_forward_backward(
        ...     micro_batches=[batch1, batch2],
        ...     labels=[labels1, labels2],
        ... )
    """

    def __init__(
        self,
        topology: TopologyAssignment,
        client_managers: dict[str, ClientManager],
        job_id: str,
        schedule_type: str | ScheduleType = ScheduleType.ONE_F_ONE_B,
    ) -> None:
        self._topology = topology
        self._client_managers = client_managers
        self._job_id = job_id
        self._schedule_type = (
            ScheduleType(schedule_type) if isinstance(schedule_type, str) else schedule_type
        )
        self._stats = SchedulerStats()

        # Build stage-to-workers mapping
        self._workers_by_stage: dict[int, list[str]] = {}
        for pos in topology.positions:
            stage = pos.pp_stage
            if stage not in self._workers_by_stage:
                self._workers_by_stage[stage] = []
            self._workers_by_stage[stage].append(pos.node_id)

        self._num_stages = topology.pp_degree

        logger.info(
            f"PipelineScheduler initialized: stages={self._num_stages}, "
            f"schedule={self._schedule_type.value}, "
            f"workers_per_stage={[len(self._workers_by_stage.get(s, [])) for s in range(self._num_stages)]}"
        )

    @property
    def stats(self) -> SchedulerStats:
        """Get scheduler statistics."""
        return self._stats

    @property
    def num_stages(self) -> int:
        """Get number of pipeline stages."""
        return self._num_stages

    def _get_workers_at_stage(self, stage: int) -> list[str]:
        """Get worker IDs at a specific stage."""
        return self._workers_by_stage.get(stage, [])

    def _execute_forward_on_stage(
        self,
        stage: int,
        activations: bytes,
        labels: bytes | None,
        micro_batch_id: int,
        loss_config: LossConfig | None = None,
    ) -> dict[str, Any]:
        """Execute forward pass on all workers at a stage.

        Args:
            stage: Pipeline stage.
            activations: Serialized input activations.
            labels: Serialized labels (only for last stage).
            micro_batch_id: Micro-batch identifier.
            loss_config: Loss configuration (only for last stage).

        Returns:
            Dict with output_data, loss, success, and timing.
        """
        workers = self._get_workers_at_stage(stage)
        if not workers:
            return {"success": False, "error": f"No workers at stage {stage}"}

        source_stage = stage - 1 if stage > 0 else -1
        is_last_stage = stage == self._num_stages - 1

        # Convert LossConfig to proto if provided (last stage only)
        loss_config_proto = None
        if loss_config is not None and is_last_stage:
            import json

            from distensor.proto import LossConfigProto

            loss_config_proto = LossConfigProto(
                loss_type=loss_config.loss_type,
                label_smoothing=loss_config.label_smoothing,
                reduction=loss_config.reduction,
                ignore_index=loss_config.ignore_index,
            )
            if loss_config.class_weights:
                loss_config_proto.class_weights.extend(loss_config.class_weights)
            if loss_config.custom_params:
                loss_config_proto.custom_params_json = json.dumps(loss_config.custom_params)

        # Execute on all workers at this stage (DP/TP replicas)
        # Use the first successful output for pipeline transfer (replicas should be equivalent).
        first_output: bytes | None = None
        first_loss: float = 0.0
        max_elapsed_ms = 0.0

        for worker_id in workers:
            manager = self._client_managers.get(worker_id)
            if manager is None:
                return {"success": False, "error": f"No client for worker {worker_id}"}

            try:
                start = time.time()
                result: ForwardResult = manager.worker.execute_forward(
                    activations=activations,
                    micro_batch_id=micro_batch_id,
                    source_stage=source_stage,
                    target_stage=stage,
                    job_id=self._job_id,
                    labels=labels if is_last_stage else None,
                    loss_config=loss_config_proto,
                )
                elapsed_ms = (time.time() - start) * 1000
                max_elapsed_ms = max(max_elapsed_ms, elapsed_ms)

                if not result.success:
                    return {"success": False, "error": result.error}

                if first_output is None:
                    first_output = result.output_data
                    first_loss = result.loss

            except CommunicationError as e:
                logger.error(f"Forward error on {worker_id}: {e}")
                return {"success": False, "error": str(e)}

        return {
            "success": True,
            "output_data": first_output or b"",
            "loss": first_loss,
            "time_ms": max_elapsed_ms,
        }

    def _execute_backward_on_stage(
        self,
        stage: int,
        gradients: bytes,
        micro_batch_id: int,
    ) -> dict[str, Any]:
        """Execute backward pass on all workers at a stage.

        Args:
            stage: Pipeline stage.
            gradients: Serialized gradient tensor.
            micro_batch_id: Micro-batch identifier.

        Returns:
            Dict with output_data, success, and timing.
        """
        workers = self._get_workers_at_stage(stage)
        if not workers:
            return {"success": False, "error": f"No workers at stage {stage}"}

        source_stage = stage + 1 if stage < self._num_stages - 1 else -1

        first_output: bytes | None = None
        max_elapsed_ms = 0.0

        for worker_id in workers:
            manager = self._client_managers.get(worker_id)
            if manager is None:
                return {"success": False, "error": f"No client for worker {worker_id}"}

            try:
                start = time.time()
                result: BackwardResult = manager.worker.execute_backward(
                    gradients=gradients,
                    micro_batch_id=micro_batch_id,
                    source_stage=source_stage,
                    target_stage=stage,
                    job_id=self._job_id,
                )
                elapsed_ms = (time.time() - start) * 1000
                max_elapsed_ms = max(max_elapsed_ms, elapsed_ms)

                if not result.success:
                    return {"success": False, "error": result.error}

                if first_output is None:
                    first_output = result.output_data

            except CommunicationError as e:
                logger.error(f"Backward error on {worker_id}: {e}")
                return {"success": False, "error": str(e)}

        return {"success": True, "output_data": first_output or b"", "time_ms": max_elapsed_ms}

    def execute_forward_backward(
        self,
        micro_batches: list[torch.Tensor],
        labels: list[torch.Tensor],
        loss_config: LossConfig | None = None,
    ) -> list[MicroBatchResult]:
        """Execute forward and backward passes for micro-batches.

        Runs the configured pipeline schedule (GPipe or 1F1B) across
        all pipeline stages.

        Args:
            micro_batches: List of input tensors (one per micro-batch).
            labels: List of label tensors (one per micro-batch).
            loss_config: Loss function configuration for the last stage.

        Returns:
            List of results for each micro-batch.
        """
        if len(micro_batches) != len(labels):
            raise ValueError(
                f"micro_batches ({len(micro_batches)}) and labels ({len(labels)}) "
                "must have same length"
            )

        if self._schedule_type == ScheduleType.GPIPE:
            return self._execute_gpipe(micro_batches, labels, loss_config)
        else:
            return self._execute_1f1b(micro_batches, labels, loss_config)

    def _execute_gpipe(
        self,
        micro_batches: list[torch.Tensor],
        labels: list[torch.Tensor],
        loss_config: LossConfig | None = None,
    ) -> list[MicroBatchResult]:
        """Execute GPipe schedule: all forwards, then all backwards.

        Args:
            micro_batches: Input tensors.
            labels: Label tensors.
            loss_config: Loss function configuration.

        Returns:
            Results for each micro-batch.
        """
        num_micro_batches = len(micro_batches)
        results: list[MicroBatchResult] = []

        # Storage for intermediate activations
        stage_outputs: dict[int, dict[int, bytes]] = {}  # stage -> {mb_id -> data}
        losses: dict[int, float] = {}

        # Forward pass: all micro-batches through all stages
        for mb_id in range(num_micro_batches):
            forward_start = time.time()
            stage_times: dict[int, dict[str, float]] = {}

            # Serialize input
            activations = serialize_tensor(micro_batches[mb_id])
            label_bytes = serialize_tensor(labels[mb_id])

            for stage in range(self._num_stages):
                is_last = stage == self._num_stages - 1

                result = self._execute_forward_on_stage(
                    stage=stage,
                    activations=activations,
                    labels=label_bytes if is_last else None,
                    micro_batch_id=mb_id,
                    loss_config=loss_config if is_last else None,
                )

                if not result.get("success", False):
                    results.append(
                        MicroBatchResult(
                            micro_batch_id=mb_id,
                            success=False,
                            error=result.get("error", "Forward failed"),
                        )
                    )
                    break

                stage_times[stage] = {"forward_ms": result.get("time_ms", 0.0)}

                # Save output for backward pass
                if stage not in stage_outputs:
                    stage_outputs[stage] = {}
                stage_outputs[stage][mb_id] = result.get("output_data", b"")

                # Use output as next stage input
                activations = result.get("output_data", b"")

                if is_last:
                    losses[mb_id] = result.get("loss", 0.0)

            forward_time_ms = (time.time() - forward_start) * 1000

            # Create partial result (backward times added later)
            results.append(
                MicroBatchResult(
                    micro_batch_id=mb_id,
                    loss=losses.get(mb_id, 0.0),
                    forward_time_ms=forward_time_ms,
                    success=True,
                    stage_times=stage_times,
                )
            )

        # Backward pass: all micro-batches through all stages (reverse)
        for mb_id in range(num_micro_batches):
            backward_start = time.time()

            # Start with empty gradients (loss.backward() already called on last stage)
            gradients = b""

            for stage in range(self._num_stages - 1, -1, -1):
                result = self._execute_backward_on_stage(
                    stage=stage,
                    gradients=gradients,
                    micro_batch_id=mb_id,
                )

                if not result.get("success", False):
                    results[mb_id].success = False
                    results[mb_id].error = result.get("error", "Backward failed")
                    break

                if stage in results[mb_id].stage_times:
                    results[mb_id].stage_times[stage]["backward_ms"] = result.get("time_ms", 0.0)

                gradients = result.get("output_data", b"")
                results[mb_id].grad_norm = max(
                    results[mb_id].grad_norm, result.get("grad_norm", 0.0)
                )

            results[mb_id].backward_time_ms = (time.time() - backward_start) * 1000

        # Update stats
        for r in results:
            self._stats.total_micro_batches += 1
            if r.success:
                self._stats.successful_micro_batches += 1
                self._stats.total_forward_ms += r.forward_time_ms
                self._stats.total_backward_ms += r.backward_time_ms
            else:
                self._stats.failed_micro_batches += 1

        return results

    def _execute_1f1b(
        self,
        micro_batches: list[torch.Tensor],
        labels: list[torch.Tensor],
        loss_config: LossConfig | None = None,
    ) -> list[MicroBatchResult]:
        """Execute 1F1B schedule: interleaved forward/backward.

        More memory-efficient than GPipe as activations are freed earlier.

        Args:
            micro_batches: Input tensors.
            labels: Label tensors.
            loss_config: Loss function configuration.

        Returns:
            Results for each micro-batch.
        """
        num_micro_batches = len(micro_batches)
        num_stages = self._num_stages

        # For simplicity, fall back to GPipe for small batch counts
        # Full 1F1B requires careful scheduling
        if num_micro_batches < num_stages:
            return self._execute_gpipe(micro_batches, labels, loss_config)

        results: list[MicroBatchResult] = [
            MicroBatchResult(micro_batch_id=i) for i in range(num_micro_batches)
        ]

        # Track activations per stage per micro-batch
        activations: dict[int, dict[int, bytes]] = {}  # stage -> {mb_id -> data}
        losses: dict[int, float] = {}

        # Warmup phase: fill the pipeline
        warmup_batches = min(num_stages, num_micro_batches)

        for mb_id in range(warmup_batches):
            input_data = serialize_tensor(micro_batches[mb_id])
            label_bytes = serialize_tensor(labels[mb_id])

            for stage in range(num_stages):
                is_last = stage == num_stages - 1

                result = self._execute_forward_on_stage(
                    stage=stage,
                    activations=input_data,
                    labels=label_bytes if is_last else None,
                    micro_batch_id=mb_id,
                    loss_config=loss_config if is_last else None,
                )

                if not result.get("success", False):
                    results[mb_id].success = False
                    results[mb_id].error = result.get("error", "Forward failed")
                    break

                # Save activations
                if stage not in activations:
                    activations[stage] = {}
                activations[stage][mb_id] = result.get("output_data", b"")

                input_data = result.get("output_data", b"")

                if is_last:
                    losses[mb_id] = result.get("loss", 0.0)
                    results[mb_id].loss = losses[mb_id]

        # Steady state: 1F1B
        forward_mb = warmup_batches
        backward_mb = 0

        while backward_mb < num_micro_batches:
            # Forward one micro-batch if we have more
            if forward_mb < num_micro_batches:
                input_data = serialize_tensor(micro_batches[forward_mb])
                label_bytes = serialize_tensor(labels[forward_mb])

                for stage in range(num_stages):
                    is_last = stage == num_stages - 1

                    result = self._execute_forward_on_stage(
                        stage=stage,
                        activations=input_data,
                        labels=label_bytes if is_last else None,
                        micro_batch_id=forward_mb,
                        loss_config=loss_config if is_last else None,
                    )

                    if not result.get("success", False):
                        results[forward_mb].success = False
                        break

                    if stage not in activations:
                        activations[stage] = {}
                    activations[stage][forward_mb] = result.get("output_data", b"")
                    input_data = result.get("output_data", b"")

                    if is_last:
                        losses[forward_mb] = result.get("loss", 0.0)
                        results[forward_mb].loss = losses[forward_mb]

                forward_mb += 1

            # Backward one micro-batch
            gradients = b""
            for stage in range(num_stages - 1, -1, -1):
                result = self._execute_backward_on_stage(
                    stage=stage,
                    gradients=gradients,
                    micro_batch_id=backward_mb,
                )

                if not result.get("success", False):
                    results[backward_mb].success = False
                    break

                gradients = result.get("output_data", b"")
                results[backward_mb].grad_norm = max(
                    results[backward_mb].grad_norm, result.get("grad_norm", 0.0)
                )

                # Free activations
                if stage in activations and backward_mb in activations[stage]:
                    del activations[stage][backward_mb]

            backward_mb += 1

        # Update stats
        for r in results:
            self._stats.total_micro_batches += 1
            if r.success:
                self._stats.successful_micro_batches += 1
                self._stats.total_forward_ms += r.forward_time_ms
                self._stats.total_backward_ms += r.backward_time_ms
            else:
                self._stats.failed_micro_batches += 1

        return results

    def reset_stats(self) -> None:
        """Reset scheduler statistics."""
        self._stats = SchedulerStats()

    def get_tp_sync_patterns(
        self,
        tensor_parallel_spec: TensorParallelSpec | None,
    ) -> list[str]:
        """Extract sync point patterns from TensorParallelSpec.

        Uses detect_tp_sync_points() to find layer patterns that require
        TP AllReduce (row-parallel layers with Shard dim=1).

        Args:
            tensor_parallel_spec: TensorParallelSpec from DistributedModel.

        Returns:
            List of layer name patterns requiring TP sync.
        """
        if tensor_parallel_spec is None:
            return []

        from distensor.sync.tp_sync import detect_tp_sync_points

        sync_points = detect_tp_sync_points(tensor_parallel_spec)
        return [point.layer_name for point in sync_points]

    def build_tp_sync_config_for_worker(
        self,
        worker_id: str,
        tensor_parallel_spec: TensorParallelSpec | None,
    ) -> TPSyncConfig | None:
        """Build TPSyncConfig for a specific worker.

        Generates configuration with the worker's TP rank, peer endpoints,
        and sync point patterns derived from TensorParallelSpec.

        Args:
            worker_id: ID of the worker to build config for.
            tensor_parallel_spec: TensorParallelSpec from DistributedModel.

        Returns:
            TPSyncConfig for the worker, or None if TP is disabled.
        """
        from distensor.node.config import TPSyncConfig

        # Find this worker's position
        worker_position = None
        for pos in self._topology.positions:
            if pos.node_id == worker_id:
                worker_position = pos
                break

        if worker_position is None:
            logger.warning(f"Worker {worker_id} not found in topology")
            return None

        # Check if TP is enabled
        if self._topology.tp_degree <= 1:
            return TPSyncConfig(enabled=False)

        # Get sync patterns
        sync_patterns = self.get_tp_sync_patterns(tensor_parallel_spec)

        # Build peer endpoints for all workers in the same TP group
        # (same dp_rank and pp_stage, different tp_rank)
        peer_endpoints: dict[int, str] = {}
        for pos in self._topology.positions:
            if (
                pos.dp_rank == worker_position.dp_rank
                and pos.pp_stage == worker_position.pp_stage
                and pos.tp_rank != worker_position.tp_rank
            ):
                # Get endpoint from client manager
                manager = self._client_managers.get(pos.node_id)
                if manager:
                    peer_endpoints[pos.tp_rank] = manager.config.endpoint

        return TPSyncConfig(
            enabled=True,
            tp_rank=worker_position.tp_rank,
            tp_degree=self._topology.tp_degree,
            dp_rank=worker_position.dp_rank,
            pp_stage=worker_position.pp_stage,
            sync_point_patterns=sync_patterns,
            peer_endpoints=peer_endpoints,
        )
