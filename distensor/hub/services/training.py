"""TrainingService implementation for hub.

Orchestrates training operations across nodes and tracks training metrics.
"""

from __future__ import annotations

import concurrent.futures
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import grpc

from distensor.core.exceptions import JobNotFoundError
from distensor.proto import (
    Diagnostics,
    MemoryInfo,
    WorkerDiagnosticsRequest,
    WorkerDiagnosticsResponse,
)
from distensor.proto.services_pb2 import TrainingMetrics
from distensor.proto.services_pb2_grpc import TrainingServiceServicer

if TYPE_CHECKING:
    from collections.abc import Iterator

    from distensor.comm.grpc_client import WorkerClient
    from distensor.hub.registry.jobs import JobRegistry
    from distensor.hub.registry.nodes import NodeRegistry
    from distensor.proto import (
        DiagnosticsRequest,
        ForwardBackwardRequest,
        LossResult,
        OptimizerStepRequest,
        OptimizerStepResponse,
    )
    from distensor.proto.services_pb2 import StreamMetricsRequest

WorkerClientFactory = Callable[[str], "WorkerClient"]

DIAGNOSTICS_PER_WORKER_TIMEOUT_S = 5.0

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


def _aggregate_diagnostics(responses: list[WorkerDiagnosticsResponse]) -> Diagnostics:
    """Sum memory across workers; take the max peak.

    When no worker on the job reports ``peak_allocated_supported`` the
    aggregate peak is left at 0 — the hub cannot invent a peak the
    backends can't measure.
    """
    from distensor.comm.messages import make_version_header

    total_allocated = 0
    total_reserved = 0
    max_peak = 0
    any_peak_supported = False
    for resp in responses:
        total_allocated += resp.memory.allocated_bytes
        total_reserved += resp.memory.reserved_bytes
        if resp.peak_allocated_supported:
            any_peak_supported = True
            if resp.memory.peak_allocated_bytes > max_peak:
                max_peak = resp.memory.peak_allocated_bytes

    memory = MemoryInfo(
        allocated_bytes=total_allocated,
        reserved_bytes=total_reserved,
        peak_allocated_bytes=max_peak if any_peak_supported else 0,
    )
    return Diagnostics(version=make_version_header(), memory=memory)


class TrainingServiceImpl(TrainingServiceServicer):
    """Training service with computation orchestration.

    This service coordinates training operations across nodes in the mesh.
    """

    def __init__(
        self,
        job_registry: JobRegistry,
        node_registry: NodeRegistry | None = None,
        state_registry: TrainingStateRegistry | None = None,
        worker_client_factory: WorkerClientFactory | None = None,
    ) -> None:
        """Initialize the training service.

        Args:
            job_registry: Registry for job records.
            node_registry: Registry for compute nodes. Required for
                ``GetDiagnostics``; other RPCs tolerate ``None``.
            state_registry: Registry for training state (optional).
            worker_client_factory: Maps a node_id to a ``WorkerClient`` used
                by ``GetDiagnostics`` to fan out. When ``None`` a default
                factory is built lazily from ``node_registry`` endpoints.
                Tests inject a stub factory to avoid real workers.
        """
        self._job_registry = job_registry
        self._node_registry = node_registry
        self._state_registry = state_registry or TrainingStateRegistry()
        self._worker_client_factory = worker_client_factory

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

    def _default_worker_client_factory(self, node_id: str) -> WorkerClient:
        """Build a ``WorkerClient`` for ``node_id`` from the node registry.

        Raises ``ValueError`` if the node is unknown. The caller turns this
        into a gRPC FAILED_PRECONDITION so the client sees a structured
        error rather than an opaque UNKNOWN.
        """
        if self._node_registry is None:
            raise ValueError("hub TrainingService has no node_registry wired")
        node = self._node_registry.get(node_id)
        if node is None or not node.endpoint:
            raise ValueError(f"worker {node_id} not in node registry or missing endpoint")

        from distensor.comm.grpc_client import ClientConfig, ClientManager

        manager = ClientManager(
            ClientConfig(
                endpoint=node.endpoint,
                timeout_seconds=DIAGNOSTICS_PER_WORKER_TIMEOUT_S,
                insecure=True,
            )
        )
        return manager.worker

    def _fetch_worker_diagnostics(
        self, node_id: str, request: WorkerDiagnosticsRequest
    ) -> WorkerDiagnosticsResponse:
        factory = self._worker_client_factory or self._default_worker_client_factory
        client = factory(node_id)
        return client.get_diagnostics(request, timeout=DIAGNOSTICS_PER_WORKER_TIMEOUT_S)

    def GetDiagnostics(
        self, request: DiagnosticsRequest, context: grpc.ServicerContext
    ) -> Diagnostics:
        """Fan out to every worker assigned to ``job_id`` and aggregate.

        Aggregation: ``allocated`` and ``reserved`` are summed across the
        DP x TP x PP mesh; ``peak_allocated`` is reported as the maximum
        single-worker peak (the biggest headroom problem). Any worker RPC
        failure is surfaced as INTERNAL — the plan explicitly forbids
        silently skipping slow/dead workers because partial diagnostics
        are worse than none.
        """
        job_id = request.job_id.uuid if request.job_id else ""
        if not job_id:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "GetDiagnostics requires a job_id",
            )

        job = self._job_registry.get(job_id)
        if job is None:
            context.abort(
                grpc.StatusCode.NOT_FOUND,
                f"job {job_id} not found in registry",
            )
        assigned = list(job.assigned_nodes)
        if not assigned:
            raise JobNotFoundError(
                f"job {job_id} has no assigned workers; cannot collect diagnostics",
                {"job_id": job_id},
            )

        worker_request = WorkerDiagnosticsRequest(
            job_id=request.job_id,
            include_gradients=request.include_gradients,
            include_activations=request.include_activations,
            include_weights=request.include_weights,
            include_optimizer_state=request.include_optimizer_state,
            layer_patterns=list(request.layer_patterns),
        )

        responses: list[WorkerDiagnosticsResponse] = []
        errors: list[tuple[str, str]] = []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, len(assigned)),
            thread_name_prefix="hub-diag-",
        ) as pool:
            future_to_node = {
                pool.submit(self._fetch_worker_diagnostics, node_id, worker_request): node_id
                for node_id in assigned
            }
            for future in concurrent.futures.as_completed(future_to_node):
                node_id = future_to_node[future]
                try:
                    responses.append(future.result())
                except Exception as exc:
                    errors.append((node_id, str(exc)))

        if errors:
            detail = "; ".join(f"{nid}: {msg}" for nid, msg in errors)
            context.abort(
                grpc.StatusCode.INTERNAL,
                f"GetDiagnostics failed on {len(errors)}/{len(assigned)} workers: {detail}",
            )

        return _aggregate_diagnostics(responses)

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
