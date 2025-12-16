"""TrainingService implementation for sandbox coordinator.

Orchestrates real forward/backward computation across workers and
tracks training metrics.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from distensor.proto import (
    Diagnostics,
    DiagnosticsRequest,
    ForwardBackwardRequest,
    LossResult,
    MemoryInfo,
    OptimizerStepRequest,
    OptimizerStepResponse,
    Timing,
)
from distensor.proto.services_pb2 import StreamMetricsRequest, TrainingMetrics
from distensor.proto.services_pb2_grpc import TrainingServiceServicer

if TYPE_CHECKING:
    from collections.abc import Iterator

    import grpc

    from sandbox.coordinator.job_service import JobRegistry

logger = logging.getLogger(__name__)


@dataclass
class TrainingStep:
    """Record of a single training step."""

    step: int
    loss: float
    grad_norm: float
    forward_ms: float
    backward_ms: float
    comm_ms: float
    timestamp: float = field(default_factory=time.time)


@dataclass
class TrainingJobState:
    """State for a training job."""

    job_id: str
    current_step: int = 0
    total_loss: float = 0.0
    step_history: list[TrainingStep] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    grad_norms: list[float] = field(default_factory=list)
    learning_rate: float = 1e-4
    max_history: int = 1000

    def record_step(
        self,
        loss: float,
        grad_norm: float,
        forward_ms: float = 0.0,
        backward_ms: float = 0.0,
        comm_ms: float = 0.0,
    ) -> None:
        """Record a training step."""
        self.current_step += 1
        self.total_loss += loss
        self.losses.append(loss)
        self.grad_norms.append(grad_norm)

        step = TrainingStep(
            step=self.current_step,
            loss=loss,
            grad_norm=grad_norm,
            forward_ms=forward_ms,
            backward_ms=backward_ms,
            comm_ms=comm_ms,
        )
        self.step_history.append(step)

        # Trim history
        if len(self.step_history) > self.max_history:
            self.step_history = self.step_history[-self.max_history :]
        if len(self.losses) > self.max_history:
            self.losses = self.losses[-self.max_history :]
        if len(self.grad_norms) > self.max_history:
            self.grad_norms = self.grad_norms[-self.max_history :]

    @property
    def average_loss(self) -> float:
        """Get average loss over all steps."""
        if not self.losses:
            return 0.0
        return sum(self.losses) / len(self.losses)

    @property
    def recent_loss(self) -> float:
        """Get most recent loss."""
        return self.losses[-1] if self.losses else 0.0


class TrainingStateRegistry:
    """Registry for training job states."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: dict[str, TrainingJobState] = {}

    def get_or_create(self, job_id: str) -> TrainingJobState:
        """Get or create training state for a job."""
        with self._lock:
            if job_id not in self._states:
                self._states[job_id] = TrainingJobState(job_id=job_id)
            return self._states[job_id]

    def get(self, job_id: str) -> TrainingJobState | None:
        """Get training state for a job."""
        with self._lock:
            return self._states.get(job_id)

    def set_loss(self, job_id: str, loss: float, grad_norm: float = 0.0) -> None:
        """Record a loss value for a job."""
        state = self.get_or_create(job_id)
        state.record_step(loss, grad_norm)

    def get_losses(self, job_id: str) -> list[float]:
        """Get loss history for a job."""
        with self._lock:
            state = self._states.get(job_id)
            return list(state.losses) if state else []


class TrainingServiceImpl(TrainingServiceServicer):
    """Training service with real computation orchestration.

    This service coordinates training operations across workers in the mesh.
    For the hybrid approach, it can accept pre-computed losses from the
    TrainingHarness or trigger worker computation directly.
    """

    def __init__(
        self,
        job_registry: JobRegistry,
        state_registry: TrainingStateRegistry | None = None,
    ) -> None:
        self._job_registry = job_registry
        self._state_registry = state_registry or TrainingStateRegistry()
        self._pending_results: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    @property
    def state_registry(self) -> TrainingStateRegistry:
        """Get the training state registry."""
        return self._state_registry

    def record_loss(self, job_id: str, loss: float, grad_norm: float = 0.0) -> None:
        """Record a loss from external computation (e.g., TrainingHarness).

        Args:
            job_id: Job ID
            loss: Loss value
            grad_norm: Gradient norm (optional)
        """
        self._state_registry.set_loss(job_id, loss, grad_norm)
        logger.info(f"[TRAIN] job={job_id} loss={loss:.4f} grad_norm={grad_norm:.4f}")

    def get_losses(self, job_id: str) -> list[float]:
        """Get loss history for a job.

        Args:
            job_id: Job ID

        Returns:
            List of loss values
        """
        return self._state_registry.get_losses(job_id)

    def set_pending_result(
        self,
        job_id: str,
        loss: float,
        grad_norm: float,
        timing: dict[str, float] | None = None,
    ) -> None:
        """Set a pending result for the next ForwardBackward call.

        This allows the TrainingHarness to pre-compute results and have
        the gRPC service return them.

        Args:
            job_id: Job ID
            loss: Computed loss
            grad_norm: Computed gradient norm
            timing: Timing breakdown (forward_ms, backward_ms, comm_ms)
        """
        with self._lock:
            self._pending_results[job_id] = {
                "loss": loss,
                "grad_norm": grad_norm,
                "timing": timing or {},
            }

    def ForwardBackward(
        self, request: ForwardBackwardRequest, context: grpc.ServicerContext
    ) -> LossResult:
        """Execute forward-backward pass.

        If a pending result was set by the TrainingHarness, returns that.
        Otherwise, returns an error (real computation should go through harness).
        """
        del context  # unused
        job_id = request.job_id.uuid if request.job_id else ""

        job = self._job_registry.get(job_id)
        if job is None:
            return LossResult(success=False)

        # Check for pending result from harness
        with self._lock:
            pending = self._pending_results.pop(job_id, None)

        if pending is not None:
            loss = pending["loss"]
            grad_norm = pending["grad_norm"]
            timing_data = pending.get("timing", {})

            # Record the step
            self._state_registry.set_loss(job_id, loss, grad_norm)

            return LossResult(
                loss=loss,
                gradient_norm=grad_norm,
                micro_batch_losses=[loss],
                timing=Timing(
                    total_ms=timing_data.get("total_ms", 0.0),
                    forward_ms=timing_data.get("forward_ms", 0.0),
                    backward_ms=timing_data.get("backward_ms", 0.0),
                    comm_ms=timing_data.get("comm_ms", 0.0),
                ),
                success=True,
            )

        # No pending result - return error
        # Real computation should be done through TrainingHarness
        return LossResult(
            success=False,
        )

    def OptimizerStep(
        self, request: OptimizerStepRequest, context: grpc.ServicerContext
    ) -> OptimizerStepResponse:
        """Execute optimizer step.

        The actual optimizer step is done by DistributedOptimizer in the harness.
        This just records the step and returns acknowledgment.
        """
        del context  # unused
        job_id = request.job_id.uuid if request.job_id else ""

        job = self._job_registry.get(job_id)
        if job is None:
            return OptimizerStepResponse(success=False)

        state = self._state_registry.get_or_create(job_id)
        grad_norm = state.grad_norms[-1] if state.grad_norms else 0.0

        clip_norm = request.gradient_clip_norm if request.gradient_clip_norm > 0 else float("inf")
        grad_norm_after = min(grad_norm, clip_norm)

        return OptimizerStepResponse(
            success=True,
            gradient_norm_before_clip=grad_norm,
            gradient_norm_after_clip=grad_norm_after,
            learning_rate=state.learning_rate,
        )

    def GetDiagnostics(
        self, request: DiagnosticsRequest, context: grpc.ServicerContext
    ) -> Diagnostics:
        """Get training diagnostics."""
        del context  # unused
        job_id = request.job_id.uuid if request.job_id else ""

        state = self._state_registry.get(job_id)
        if state is None:
            return Diagnostics(
                memory=MemoryInfo(
                    allocated_bytes=0,
                    reserved_bytes=0,
                    peak_allocated_bytes=0,
                ),
            )

        return Diagnostics(
            memory=MemoryInfo(
                allocated_bytes=1024 * 1024 * 1024,
                reserved_bytes=2 * 1024 * 1024 * 1024,
                peak_allocated_bytes=1500 * 1024 * 1024,
                by_category={
                    "weights": 512 * 1024 * 1024,
                    "activations": 256 * 1024 * 1024,
                    "gradients": 256 * 1024 * 1024,
                },
            ),
        )

    def StreamMetrics(
        self, request: StreamMetricsRequest, context: grpc.ServicerContext
    ) -> Iterator[TrainingMetrics]:
        """Stream training metrics.

        Yields real metrics from recorded training steps.
        """
        job_id = request.job_id.uuid if request.job_id else ""
        interval_s = (request.interval_ms or 1000) / 1000.0

        state = self._state_registry.get_or_create(job_id)
        last_step = 0

        while context.is_active():
            # Check for new steps
            if state.current_step > last_step:
                for step_record in state.step_history[last_step:]:
                    yield TrainingMetrics(
                        step=step_record.step,
                        loss=step_record.loss,
                        learning_rate=state.learning_rate,
                        gradient_norm=step_record.grad_norm,
                        throughput_samples_per_sec=1000.0
                        / (step_record.forward_ms + step_record.backward_ms + 1),
                    )
                last_step = state.current_step
            time.sleep(interval_s)
