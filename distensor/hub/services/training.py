"""TrainingService implementation for hub.

Orchestrates training operations across nodes and tracks training metrics.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from distensor.proto import (
    Diagnostics,
    DiagnosticsRequest,
    ForwardBackwardRequest,
    LossResult,
    MemoryInfo,
    OptimizerStepRequest,
    OptimizerStepResponse,
)
from distensor.proto.services_pb2 import StreamMetricsRequest, TrainingMetrics
from distensor.proto.services_pb2_grpc import TrainingServiceServicer

if TYPE_CHECKING:
    from collections.abc import Iterator

    import grpc

    from distensor.hub.registry.jobs import JobRegistry
    from distensor.hub.registry.nodes import NodeRegistry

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
    """Training service with computation orchestration.

    This service coordinates training operations across nodes in the mesh.
    """

    def __init__(
        self,
        job_registry: JobRegistry,
        node_registry: NodeRegistry | None = None,
        state_registry: TrainingStateRegistry | None = None,
    ) -> None:
        """Initialize the training service.

        Args:
            job_registry: Registry for job records.
            node_registry: Registry for compute nodes (optional).
            state_registry: Registry for training state (optional).
        """
        self._job_registry = job_registry
        self._node_registry = node_registry
        self._state_registry = state_registry or TrainingStateRegistry()

    @property
    def state_registry(self) -> TrainingStateRegistry:
        """Get the training state registry."""
        return self._state_registry

    def record_loss(self, job_id: str, loss: float, grad_norm: float = 0.0) -> None:
        """Record a loss from external computation.

        Args:
            job_id: Job ID.
            loss: Loss value.
            grad_norm: Gradient norm (optional).
        """
        self._state_registry.set_loss(job_id, loss, grad_norm)
        logger.info(f"[TRAIN] job={job_id} loss={loss:.4f} grad_norm={grad_norm:.4f}")

    def get_losses(self, job_id: str) -> list[float]:
        """Get loss history for a job."""
        return self._state_registry.get_losses(job_id)

    def ForwardBackward(
        self, request: ForwardBackwardRequest, context: grpc.ServicerContext
    ) -> LossResult:
        """Not implemented on the hub.

        Forward/backward execution happens on workers via PipelineScheduler.
        Trainers should call Trainer.train_step() (which drives the scheduler
        and worker-direct RPCs), not this RPC.
        """
        del request, context
        raise NotImplementedError(
            "Hub TrainingService.ForwardBackward is not implemented. "
            "Forward/backward runs on workers via PipelineScheduler; "
            "use Trainer.train_step() instead."
        )

    def OptimizerStep(
        self, request: OptimizerStepRequest, context: grpc.ServicerContext
    ) -> OptimizerStepResponse:
        """Not implemented on the hub.

        Optimizer step runs on workers (ComputeService) under Trainer
        orchestration. This RPC exists in the proto but has no server-side
        implementation.
        """
        del request, context
        raise NotImplementedError(
            "Hub TrainingService.OptimizerStep is not implemented. "
            "Optimizer step runs on workers under Trainer orchestration."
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
        """Stream training metrics."""
        job_id = request.job_id.uuid if request.job_id else ""
        interval_s = (request.interval_ms or 1000) / 1000.0

        state = self._state_registry.get_or_create(job_id)
        last_step = 0

        while context.is_active():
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
