"""TrainingService implementation for sandbox coordinator."""

import random
import time
from collections.abc import Iterator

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
from sandbox.coordinator.job_service import JobRegistry


class TrainingServiceImpl(TrainingServiceServicer):
    def __init__(self, job_registry: JobRegistry) -> None:
        self._job_registry = job_registry

    def ForwardBackward(self, request: ForwardBackwardRequest, context) -> LossResult:
        del context  # unused
        job = self._job_registry.get(request.job_id.uuid)
        if job is None:
            return LossResult(success=False)

        loss = 2.0 / (1.0 + request.step * 0.01) + random.gauss(0, 0.1)
        grad_norm = 1.0 + random.gauss(0, 0.1)

        return LossResult(
            loss=max(0.0, loss),
            gradient_norm=abs(grad_norm),
            micro_batch_losses=[loss + random.gauss(0, 0.05) for _ in range(4)],
            timing=Timing(
                total_ms=100.0 + random.gauss(0, 10),
                forward_ms=40.0 + random.gauss(0, 5),
                backward_ms=50.0 + random.gauss(0, 5),
                comm_ms=10.0 + random.gauss(0, 2),
            ),
            success=True,
        )

    def OptimizerStep(self, request: OptimizerStepRequest, context) -> OptimizerStepResponse:
        del context  # unused
        job = self._job_registry.get(request.job_id.uuid)
        if job is None:
            return OptimizerStepResponse(success=False)

        grad_norm_before = 1.0 + random.gauss(0, 0.1)
        clip_norm = request.gradient_clip_norm if request.gradient_clip_norm > 0 else 1.0
        grad_norm_after = min(grad_norm_before, clip_norm)

        return OptimizerStepResponse(
            success=True,
            gradient_norm_before_clip=abs(grad_norm_before),
            gradient_norm_after_clip=abs(grad_norm_after),
            learning_rate=1e-4,
        )

    def GetDiagnostics(self, request: DiagnosticsRequest, context) -> Diagnostics:
        del request, context  # unused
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
        self, request: StreamMetricsRequest, context
    ) -> Iterator[TrainingMetrics]:
        interval_s = (request.interval_ms or 1000) / 1000.0
        step = 0
        while context.is_active():
            step += 1
            loss = 2.0 / (1.0 + step * 0.01) + random.gauss(0, 0.1)
            yield TrainingMetrics(
                step=step,
                loss=max(0.0, loss),
                learning_rate=1e-4,
                gradient_norm=1.0 + random.gauss(0, 0.1),
                throughput_samples_per_sec=100.0 + random.gauss(0, 10),
            )
            time.sleep(interval_s)

