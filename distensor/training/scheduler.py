"""Pipeline schedule execution for distributed training.

Implements pipeline parallel schedules (1F1B, GPipe) that coordinate
forward and backward passes across workers at different pipeline stages.

The scheduler is scoped to a single dp_rank and routes activations/gradients
per tp_rank across PP stage boundaries for TP-sharded models.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from distensor.core.exceptions import CommunicationError, ConfigurationError
from distensor.data.streaming import serialize_tensor
from distensor.training.loss import LossConfig  # noqa: TC001

if TYPE_CHECKING:
    import torch

    from distensor.comm import BackwardResult, ClientManager, ForwardResult
    from distensor.hub.registry.topology import TopologyAssignment

logger = logging.getLogger(__name__)


class ScheduleType(Enum):
    """Pipeline schedule types.

    Example:
        >>> from distensor.training.scheduler import ScheduleType
        >>> ScheduleType.ONE_F_ONE_B.value
        '1f1b'
    """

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

    Example:
        >>> from distensor.training.scheduler import MicroBatchResult
        >>> result = MicroBatchResult(micro_batch_id=0, loss=1.0)
        >>> result.success
        True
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

    Example:
        >>> from distensor.training.scheduler import SchedulerStats
        >>> stats = SchedulerStats(successful_micro_batches=2, total_forward_ms=10.0)
        >>> stats.avg_forward_ms
        5.0
    """

    total_micro_batches: int = 0
    successful_micro_batches: int = 0
    failed_micro_batches: int = 0
    total_forward_ms: float = 0.0
    total_backward_ms: float = 0.0
    bubble_time_ms: float = 0.0

    @property
    def avg_forward_ms(self) -> float:
        """Average forward time per micro-batch.

        Example:
            >>> from distensor.training.scheduler import SchedulerStats
            >>> stats = SchedulerStats(successful_micro_batches=2, total_forward_ms=6.0)
            >>> stats.avg_forward_ms
            3.0
        """
        if self.successful_micro_batches == 0:
            return 0.0
        return self.total_forward_ms / self.successful_micro_batches

    @property
    def avg_backward_ms(self) -> float:
        """Average backward time per micro-batch.

        Example:
            >>> from distensor.training.scheduler import SchedulerStats
            >>> stats = SchedulerStats(successful_micro_batches=1, total_backward_ms=4.0)
            >>> stats.avg_backward_ms
            4.0
        """
        if self.successful_micro_batches == 0:
            return 0.0
        return self.total_backward_ms / self.successful_micro_batches


class PipelineScheduler:
    """Executes pipeline parallel schedules across workers.

    Coordinates forward and backward passes across pipeline stages,
    handling activation transfers between stages and loss computation
    at the final stage.

    The scheduler is scoped to a single dp_rank. For TP-sharded models,
    activations/gradients are routed per tp_rank across PP stage boundaries:
    - Stage 0: input is replicated to all TP ranks
    - Stage >0: each tp_rank receives its corresponding activation shard
    - Last stage: requires replicated outputs across TP ranks for loss

    Args:
        topology: Topology assignment with worker positions.
        client_managers: Dict mapping worker_id to ClientManager.
        job_id: Job ID for requests.
        dp_rank: Data parallel rank this scheduler operates for.
        schedule_type: Pipeline schedule type (default: 1F1B).

    Example:
        >>> scheduler = PipelineScheduler(
        ...     topology=topology,
        ...     client_managers=worker_clients,
        ...     job_id="job-123",
        ...     dp_rank=0,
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
        dp_rank: int = 0,
        schedule_type: str | ScheduleType = ScheduleType.ONE_F_ONE_B,
    ) -> None:
        self._topology = topology
        self._client_managers = client_managers
        self._job_id = job_id
        self._dp_rank = dp_rank
        self._schedule_type = (
            ScheduleType(schedule_type) if isinstance(schedule_type, str) else schedule_type
        )
        self._stats = SchedulerStats()

        self._num_stages = topology.pp_degree
        self._tp_degree = topology.tp_degree

        # Build worker lookup keyed by (pp_stage, tp_rank) for this dp_rank only
        # This ensures we never accidentally mix workers from different dp_ranks
        self._workers: dict[tuple[int, int], str] = {}  # (pp_stage, tp_rank) -> worker_id
        for pos in topology.positions:
            if pos.dp_rank == dp_rank:
                key = (pos.pp_stage, pos.tp_rank)
                self._workers[key] = pos.node_id

        # Validate we have all expected workers
        for stage in range(self._num_stages):
            for tp_rank in range(self._tp_degree):
                if (stage, tp_rank) not in self._workers:
                    raise ConfigurationError(
                        f"Missing worker for dp_rank={dp_rank}, pp_stage={stage}, tp_rank={tp_rank}",
                        {"dp_rank": dp_rank, "pp_stage": stage, "tp_rank": tp_rank},
                    )

        logger.info(
            f"PipelineScheduler initialized: dp_rank={dp_rank}, stages={self._num_stages}, "
            f"tp_degree={self._tp_degree}, schedule={self._schedule_type.value}"
        )

    @property
    def stats(self) -> SchedulerStats:
        """Get scheduler statistics.

        Example:
            >>> from distensor.training.scheduler import PipelineScheduler
            >>> scheduler = PipelineScheduler(topology, worker_clients, job_id="job-123")
            >>> isinstance(scheduler.stats, object)
            True
        """
        return self._stats

    @property
    def num_stages(self) -> int:
        """Get number of pipeline stages.

        Example:
            >>> from distensor.training.scheduler import PipelineScheduler
            >>> scheduler = PipelineScheduler(topology, worker_clients, job_id="job-123")
            >>> scheduler.num_stages >= 1
            True
        """
        return self._num_stages

    @property
    def tp_degree(self) -> int:
        """Get tensor parallel degree.

        Example:
            >>> from distensor.training.scheduler import PipelineScheduler
            >>> scheduler = PipelineScheduler(topology, worker_clients, job_id="job-123")
            >>> scheduler.tp_degree >= 1
            True
        """
        return self._tp_degree

    @property
    def dp_rank(self) -> int:
        """Get the data parallel rank this scheduler operates for.

        Example:
            >>> from distensor.training.scheduler import PipelineScheduler
            >>> scheduler = PipelineScheduler(topology, worker_clients, job_id="job-123", dp_rank=0)
            >>> scheduler.dp_rank
            0
        """
        return self._dp_rank

    def _get_worker(self, pp_stage: int, tp_rank: int) -> str:
        """Get worker ID for a specific (pp_stage, tp_rank) in this dp_rank."""
        return self._workers[(pp_stage, tp_rank)]

    def _get_manager(self, pp_stage: int, tp_rank: int) -> ClientManager:
        """Get ClientManager for a specific (pp_stage, tp_rank)."""
        worker_id = self._get_worker(pp_stage, tp_rank)
        manager = self._client_managers.get(worker_id)
        if manager is None:
            raise ConfigurationError(
                f"No client manager for worker {worker_id}",
                {"worker_id": worker_id, "pp_stage": pp_stage, "tp_rank": tp_rank},
            )
        return manager

    def _execute_forward_on_stage(
        self,
        stage: int,
        activations_by_tp: dict[int, bytes],
        labels: bytes | None,
        micro_batch_id: int,
        loss_config: LossConfig | None = None,
        named_inputs_by_tp: dict[int, dict[str, bytes]] | None = None,
    ) -> dict[str, Any]:
        """Execute forward pass on all TP workers at a stage.

        For TP-sharded models:
        - Stage 0: input is replicated (activations_by_tp may have same data for all)
        - Stage >0: each tp_rank gets its corresponding activation shard
        - Last stage: validates replicated outputs across TP ranks

        Args:
            stage: Pipeline stage.
            activations_by_tp: Dict mapping tp_rank -> serialized activations.
            labels: Serialized labels (only for last stage).
            micro_batch_id: Micro-batch identifier.
            loss_config: Loss configuration (only for last stage).
            named_inputs_by_tp: Optional dict mapping tp_rank -> dict[key, bytes].
                For Phase 2 dict input transport. Takes precedence over activations_by_tp.

        Returns:
            Dict with outputs_by_tp (dict[int, bytes]), loss, success, and timing.
        """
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

        # Execute on all TP workers at this stage IN PARALLEL
        # This is critical for AllGather to work - all TP ranks must execute simultaneously
        outputs_by_tp: dict[int, bytes] = {}
        losses_by_tp: dict[int, float] = {}
        errors: list[str] = []
        max_elapsed_ms = 0.0

        def execute_on_tp_rank(tp_rank: int) -> tuple[int, ForwardResult | None, float, str]:
            """Execute forward on a single TP rank. Returns (tp_rank, result, elapsed_ms, error).

            Example:
                >>> isinstance(tp_rank, int)
                True
            """
            activations = activations_by_tp.get(tp_rank, b"")
            named_inputs = (
                named_inputs_by_tp.get(tp_rank) if named_inputs_by_tp is not None else None
            )
            manager = self._get_manager(stage, tp_rank)
            worker_id = self._get_worker(stage, tp_rank)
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
                    named_inputs=named_inputs,
                )
                elapsed_ms = (time.time() - start) * 1000
                if not result.success:
                    return (tp_rank, None, elapsed_ms, f"{worker_id}: {result.error}")
                return (tp_rank, result, elapsed_ms, "")
            except CommunicationError as e:
                logger.error(f"Forward error on {worker_id}: {e}")
                return (tp_rank, None, 0.0, str(e))

        # Execute all TP ranks concurrently
        with ThreadPoolExecutor(max_workers=self._tp_degree) as executor:
            futures = {
                executor.submit(execute_on_tp_rank, tp_rank): tp_rank
                for tp_rank in range(self._tp_degree)
            }
            for future in as_completed(futures):
                tp_rank, result, elapsed_ms, error = future.result()
                max_elapsed_ms = max(max_elapsed_ms, elapsed_ms)
                if error:
                    errors.append(error)
                elif result is not None:
                    outputs_by_tp[tp_rank] = result.output_data
                    if is_last_stage:
                        losses_by_tp[tp_rank] = result.loss

        if errors:
            return {"success": False, "error": "; ".join(errors)}

        # For last stage with TP > 1, validate replicated loss invariant
        final_loss = 0.0
        if is_last_stage and self._tp_degree > 1:
            loss_values = list(losses_by_tp.values())
            # Allow small numerical differences (1e-5 relative tolerance)
            ref_loss = loss_values[0]
            for tp_rank, loss_val in losses_by_tp.items():
                if abs(loss_val - ref_loss) > 1e-5 * max(abs(ref_loss), 1.0):
                    raise ConfigurationError(
                        f"Last stage loss differs across TP ranks: tp_rank={tp_rank} "
                        f"has loss={loss_val:.6f} vs tp_rank=0 loss={ref_loss:.6f}. "
                        "This indicates the last stage output is not replicated. "
                        "Ensure the last layer triggers a TP AllReduce sync (row-parallel "
                        "with Shard(dim=1)) before loss computation.",
                        {"losses_by_tp": losses_by_tp},
                    )
            final_loss = ref_loss
        elif is_last_stage:
            final_loss = losses_by_tp.get(0, 0.0)

        return {
            "success": True,
            "outputs_by_tp": outputs_by_tp,
            "loss": final_loss,
            "time_ms": max_elapsed_ms,
        }

    def _execute_backward_on_stage(
        self,
        stage: int,
        gradients_by_tp: dict[int, bytes],
        micro_batch_id: int,
    ) -> dict[str, Any]:
        """Execute backward pass on all TP workers at a stage.

        For TP-sharded models, each tp_rank receives its corresponding gradient shard.

        Args:
            stage: Pipeline stage.
            gradients_by_tp: Dict mapping tp_rank -> serialized gradients.
            micro_batch_id: Micro-batch identifier.

        Returns:
            Dict with outputs_by_tp (dict[int, bytes]), success, and timing.
        """
        source_stage = stage + 1 if stage < self._num_stages - 1 else -1

        # Execute on all TP workers at this stage IN PARALLEL
        # This is critical for AllGather/AllReduce to work - all TP ranks must execute simultaneously
        outputs_by_tp: dict[int, bytes] = {}
        errors: list[str] = []
        max_elapsed_ms = 0.0
        total_grad_norm = 0.0

        def execute_on_tp_rank(tp_rank: int) -> tuple[int, BackwardResult | None, float, str]:
            """Execute backward on a single TP rank. Returns (tp_rank, result, elapsed_ms, error).

            Example:
                >>> isinstance(tp_rank, int)
                True
            """
            gradients = gradients_by_tp.get(tp_rank, b"")
            manager = self._get_manager(stage, tp_rank)
            worker_id = self._get_worker(stage, tp_rank)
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
                if not result.success:
                    return (tp_rank, None, elapsed_ms, f"{worker_id}: {result.error}")
                return (tp_rank, result, elapsed_ms, "")
            except CommunicationError as e:
                logger.error(f"Backward error on {worker_id}: {e}")
                return (tp_rank, None, 0.0, str(e))

        # Execute all TP ranks concurrently
        with ThreadPoolExecutor(max_workers=self._tp_degree) as executor:
            futures = {
                executor.submit(execute_on_tp_rank, tp_rank): tp_rank
                for tp_rank in range(self._tp_degree)
            }
            for future in as_completed(futures):
                tp_rank, result, elapsed_ms, error = future.result()
                max_elapsed_ms = max(max_elapsed_ms, elapsed_ms)
                if error:
                    errors.append(error)
                elif result is not None:
                    outputs_by_tp[tp_rank] = result.output_data
                    total_grad_norm = max(total_grad_norm, getattr(result, "grad_norm", 0.0))

        if errors:
            return {"success": False, "error": "; ".join(errors)}

        return {
            "success": True,
            "outputs_by_tp": outputs_by_tp,
            "grad_norm": total_grad_norm,
            "time_ms": max_elapsed_ms,
        }

    def execute_forward_backward(
        self,
        micro_batches: list[torch.Tensor] | list[dict[str, torch.Tensor]],
        labels: list[torch.Tensor],
        loss_config: LossConfig | None = None,
    ) -> list[MicroBatchResult]:
        """Execute forward and backward passes for micro-batches.

        Runs the configured pipeline schedule (GPipe or 1F1B) across
        all pipeline stages.

        Args:
            micro_batches: List of input tensors or dicts (one per micro-batch).
                For dict inputs (Phase 2), each dict is serialized as named_inputs.
            labels: List of label tensors (one per micro-batch).
            loss_config: Loss function configuration for the last stage.

        Returns:
            List of results for each micro-batch.

        Example:
            >>> from distensor.training.scheduler import PipelineScheduler
            >>> scheduler = PipelineScheduler(topology, worker_clients, job_id="job-123")
            >>> results = scheduler.execute_forward_backward(micro_batches, labels)
            >>> isinstance(results, list)
            True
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
        micro_batches: list[torch.Tensor] | list[dict[str, torch.Tensor]],
        labels: list[torch.Tensor],
        loss_config: LossConfig | None = None,
    ) -> list[MicroBatchResult]:
        """Execute GPipe schedule: all forwards, then all backwards.

        For TP-sharded models:
        - Stage 0: replicate input to all TP ranks
        - Stage >0: route outputs_by_tp from previous stage to matching tp_rank

        Args:
            micro_batches: Input tensors or dicts (Phase 2 dict transport).
            labels: Label tensors.
            loss_config: Loss function configuration.

        Returns:
            Results for each micro-batch.
        """
        from distensor.data.streaming import serialize_tensor_dict

        num_micro_batches = len(micro_batches)
        results: list[MicroBatchResult] = []

        # Storage for intermediate activations per stage, mb, tp_rank
        # stage_outputs[stage][mb_id] = dict[tp_rank, bytes]
        stage_outputs: dict[int, dict[int, dict[int, bytes]]] = {}
        losses: dict[int, float] = {}

        # Forward pass: all micro-batches through all stages
        for mb_id in range(num_micro_batches):
            forward_start = time.time()
            stage_times: dict[int, dict[str, float]] = {}

            mb_input = micro_batches[mb_id]
            label_bytes = serialize_tensor(labels[mb_id])

            # Detect if this is a dict input (Phase 2)
            is_dict_input = isinstance(mb_input, dict)

            if is_dict_input:
                # Phase 2: serialize as named_inputs
                named_inputs_bytes = serialize_tensor_dict(mb_input)  # type: ignore[arg-type]
                # Stage 0: replicate named_inputs to all TP ranks
                named_inputs_by_tp = dict.fromkeys(range(self._tp_degree), named_inputs_bytes)
                activations_by_tp: dict[int, bytes] = {}  # Not used for dict input
            else:
                # Legacy: single tensor
                input_bytes = serialize_tensor(mb_input)
                # Stage 0: replicate input to all TP ranks
                activations_by_tp = dict.fromkeys(range(self._tp_degree), input_bytes)
                named_inputs_by_tp = None

            for stage in range(self._num_stages):
                is_last = stage == self._num_stages - 1

                # For stage 0 with dict input, pass named_inputs_by_tp
                stage_named_inputs = named_inputs_by_tp if stage == 0 else None

                result = self._execute_forward_on_stage(
                    stage=stage,
                    activations_by_tp=activations_by_tp,
                    labels=label_bytes if is_last else None,
                    micro_batch_id=mb_id,
                    loss_config=loss_config if is_last else None,
                    named_inputs_by_tp=stage_named_inputs,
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

                outputs_by_tp = result.get("outputs_by_tp", {})
                if len(outputs_by_tp) != self._tp_degree:
                    logger.warning(
                        f"GPipe forward stage {stage} mb {mb_id}: expected {self._tp_degree} "
                        f"TP outputs, got {len(outputs_by_tp)}"
                    )

                # Save outputs for backward pass
                if stage not in stage_outputs:
                    stage_outputs[stage] = {}
                stage_outputs[stage][mb_id] = outputs_by_tp

                # Use outputs as next stage inputs (routed per tp_rank)
                activations_by_tp = result.get("outputs_by_tp", {})

                if is_last:
                    losses[mb_id] = result.get("loss", 0.0)
            else:
                # Only add success result if we didn't break
                forward_time_ms = (time.time() - forward_start) * 1000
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
            if not results[mb_id].success:
                continue

            backward_start = time.time()

            # Start with empty gradients (loss.backward() already called on last stage)
            gradients_by_tp = dict.fromkeys(range(self._tp_degree), b"")

            for stage in range(self._num_stages - 1, -1, -1):
                result = self._execute_backward_on_stage(
                    stage=stage,
                    gradients_by_tp=gradients_by_tp,
                    micro_batch_id=mb_id,
                )

                if not result.get("success", False):
                    results[mb_id].success = False
                    results[mb_id].error = result.get("error", "Backward failed")
                    # Clean up remaining activations for this micro-batch
                    for s in range(stage, -1, -1):
                        if s in stage_outputs and mb_id in stage_outputs[s]:
                            del stage_outputs[s][mb_id]
                    break

                if stage in results[mb_id].stage_times:
                    results[mb_id].stage_times[stage]["backward_ms"] = result.get("time_ms", 0.0)

                gradients_by_tp = result.get("outputs_by_tp", {})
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
        micro_batches: list[torch.Tensor] | list[dict[str, torch.Tensor]],
        labels: list[torch.Tensor],
        loss_config: LossConfig | None = None,
    ) -> list[MicroBatchResult]:
        """Execute 1F1B schedule: interleaved forward/backward.

        More memory-efficient than GPipe as activations are freed earlier.
        Supports TP-sharded models with per-tp_rank activation routing.

        Args:
            micro_batches: Input tensors or dicts (Phase 2 dict transport).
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
            logger.warning(
                f"1F1B requires num_micro_batches >= num_stages "
                f"({num_micro_batches} < {num_stages}), falling back to GPipe"
            )
            return self._execute_gpipe(micro_batches, labels, loss_config)

        results: list[MicroBatchResult] = [
            MicroBatchResult(micro_batch_id=i) for i in range(num_micro_batches)
        ]

        # Track activations per stage per micro-batch (TP-sharded)
        # activations[stage][mb_id] = dict[tp_rank, bytes]
        activations: dict[int, dict[int, dict[int, bytes]]] = {}
        losses: dict[int, float] = {}

        from distensor.data.streaming import serialize_tensor_dict

        # Warmup phase: fill the pipeline
        warmup_batches = min(num_stages, num_micro_batches)

        for mb_id in range(warmup_batches):
            mb_input = micro_batches[mb_id]
            label_bytes = serialize_tensor(labels[mb_id])
            is_dict_input = isinstance(mb_input, dict)

            if is_dict_input:
                named_inputs_bytes = serialize_tensor_dict(mb_input)  # type: ignore[arg-type]
                named_inputs_by_tp = dict.fromkeys(range(self._tp_degree), named_inputs_bytes)
                activations_by_tp: dict[int, bytes] = {}
            else:
                input_bytes = serialize_tensor(mb_input)
                activations_by_tp = dict.fromkeys(range(self._tp_degree), input_bytes)
                named_inputs_by_tp = None

            for stage in range(num_stages):
                is_last = stage == num_stages - 1
                stage_named_inputs = named_inputs_by_tp if stage == 0 else None

                result = self._execute_forward_on_stage(
                    stage=stage,
                    activations_by_tp=activations_by_tp,
                    labels=label_bytes if is_last else None,
                    micro_batch_id=mb_id,
                    loss_config=loss_config if is_last else None,
                    named_inputs_by_tp=stage_named_inputs,
                )

                if not result.get("success", False):
                    results[mb_id].success = False
                    results[mb_id].error = result.get("error", "Forward failed")
                    break

                outputs_by_tp = result.get("outputs_by_tp", {})
                if len(outputs_by_tp) != self._tp_degree:
                    logger.warning(
                        f"1F1B warmup forward stage {stage} mb {mb_id}: expected "
                        f"{self._tp_degree} TP outputs, got {len(outputs_by_tp)}"
                    )

                # Save activations
                if stage not in activations:
                    activations[stage] = {}
                activations[stage][mb_id] = outputs_by_tp

                activations_by_tp = result.get("outputs_by_tp", {})

                if is_last:
                    losses[mb_id] = result.get("loss", 0.0)
                    results[mb_id].loss = losses[mb_id]

        # Steady state: 1F1B
        forward_mb = warmup_batches
        backward_mb = 0

        while backward_mb < num_micro_batches:
            # Forward one micro-batch if we have more
            if forward_mb < num_micro_batches:
                mb_input = micro_batches[forward_mb]
                label_bytes = serialize_tensor(labels[forward_mb])
                is_dict_input = isinstance(mb_input, dict)

                if is_dict_input:
                    named_inputs_bytes = serialize_tensor_dict(mb_input)  # type: ignore[arg-type]
                    named_inputs_by_tp = dict.fromkeys(range(self._tp_degree), named_inputs_bytes)
                    activations_by_tp = {}
                else:
                    input_bytes = serialize_tensor(mb_input)
                    activations_by_tp = dict.fromkeys(range(self._tp_degree), input_bytes)
                    named_inputs_by_tp = None

                for stage in range(num_stages):
                    is_last = stage == num_stages - 1
                    stage_named_inputs = named_inputs_by_tp if stage == 0 else None

                    result = self._execute_forward_on_stage(
                        stage=stage,
                        activations_by_tp=activations_by_tp,
                        labels=label_bytes if is_last else None,
                        micro_batch_id=forward_mb,
                        loss_config=loss_config if is_last else None,
                        named_inputs_by_tp=stage_named_inputs,
                    )

                    if not result.get("success", False):
                        results[forward_mb].success = False
                        break

                    outputs_by_tp = result.get("outputs_by_tp", {})
                    if len(outputs_by_tp) != self._tp_degree:
                        logger.warning(
                            f"1F1B steady forward stage {stage} mb {forward_mb}: expected "
                            f"{self._tp_degree} TP outputs, got {len(outputs_by_tp)}"
                        )

                    if stage not in activations:
                        activations[stage] = {}
                    activations[stage][forward_mb] = outputs_by_tp
                    activations_by_tp = outputs_by_tp

                    if is_last:
                        losses[forward_mb] = result.get("loss", 0.0)
                        results[forward_mb].loss = losses[forward_mb]

                forward_mb += 1

            # Backward one micro-batch
            gradients_by_tp = dict.fromkeys(range(self._tp_degree), b"")
            for stage in range(num_stages - 1, -1, -1):
                result = self._execute_backward_on_stage(
                    stage=stage,
                    gradients_by_tp=gradients_by_tp,
                    micro_batch_id=backward_mb,
                )

                if not result.get("success", False):
                    results[backward_mb].success = False
                    # Clean up remaining activations for this micro-batch
                    for s in range(stage, -1, -1):
                        if s in activations and backward_mb in activations[s]:
                            del activations[s][backward_mb]
                    break

                gradients_by_tp = result.get("outputs_by_tp", {})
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
        """Reset scheduler statistics.

        Example:
            >>> from distensor.training.scheduler import PipelineScheduler
            >>> scheduler = PipelineScheduler(topology, worker_clients, job_id="job-123")
            >>> scheduler.reset_stats()
        """
        self._stats = SchedulerStats()
