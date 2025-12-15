"""gRPC client manager and service clients."""

import threading
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field

import grpc

from distensor.comm.messages import PROTOCOL_VERSION, make_version_header
from distensor.comm.retry import RetryConfig, retry_call
from distensor.comm.security import (
    Credentials,
    TLSConfig,
    create_insecure_channel,
    create_secure_channel,
    get_auth_metadata,
)
from distensor.core.exceptions import CommunicationError
from distensor.proto import (
    Availability,
    CheckAvailabilityRequest,
    CostEstimate,
    DeleteCheckpointRequest,
    DeleteCheckpointResponse,
    Diagnostics,
    DiagnosticsRequest,
    EstimateCostRequest,
    FeasibleConfigsResponse,
    ForwardBackwardRequest,
    ListCheckpointsRequest,
    ListCheckpointsResponse,
    LoadCheckpointRequest,
    LoadCheckpointResponse,
    LossResult,
    MeshInfo,
    OptimizerStepRequest,
    OptimizerStepResponse,
    QueryFeasibleConfigsRequest,
    QueryMeshRequest,
    SaveCheckpointRequest,
    SaveCheckpointResponse,
)
from distensor.proto.services_pb2 import (
    CancelJobRequest,
    CancelJobResponse,
    GetJobStatusRequest,
    JobStatus,
    ListJobsRequest,
    ListJobsResponse,
    StreamMetricsRequest,
    SubmitJobRequest,
    SubmitJobResponse,
    TrainingMetrics,
)
from distensor.proto.services_pb2_grpc import (
    CheckpointServiceStub,
    JobServiceStub,
    MeshServiceStub,
    TrainingServiceStub,
)


@dataclass(frozen=True)
class ClientConfig:
    """Configuration for gRPC client connections."""

    endpoint: str
    timeout_seconds: float = 30.0
    max_retries: int = 3
    keepalive_seconds: int = 60
    tls_config: TLSConfig | None = None
    insecure: bool = False


@dataclass
class ClientManager:
    """Manages gRPC channel lifecycle and service stubs."""

    config: ClientConfig
    credentials: Credentials | None = None
    _channel: grpc.Channel | None = field(default=None, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _mesh_stub: MeshServiceStub | None = field(default=None, init=False)
    _job_stub: JobServiceStub | None = field(default=None, init=False)
    _training_stub: TrainingServiceStub | None = field(default=None, init=False)
    _checkpoint_stub: CheckpointServiceStub | None = field(default=None, init=False)

    def _ensure_channel(self) -> grpc.Channel:
        if self._channel is not None:
            return self._channel

        with self._lock:
            if self._channel is not None:
                return self._channel

            if self.config.insecure:
                self._channel = create_insecure_channel(self.config.endpoint)
            else:
                self._channel = create_secure_channel(
                    self.config.endpoint, self.config.tls_config
                )
            return self._channel

    def _get_metadata(self) -> list[tuple[str, str]]:
        metadata = list(get_auth_metadata(self.credentials))
        metadata.append(("x-request-id", str(uuid.uuid4())))
        metadata.append(("x-protocol-version", str(PROTOCOL_VERSION)))
        return metadata

    def _retry_config(self) -> RetryConfig:
        return RetryConfig(max_retries=self.config.max_retries)

    @property
    def mesh(self) -> "MeshClient":
        if self._mesh_stub is None:
            self._mesh_stub = MeshServiceStub(self._ensure_channel())
        return MeshClient(self._mesh_stub, self)

    @property
    def job(self) -> "JobClient":
        if self._job_stub is None:
            self._job_stub = JobServiceStub(self._ensure_channel())
        return JobClient(self._job_stub, self)

    @property
    def training(self) -> "TrainingClient":
        if self._training_stub is None:
            self._training_stub = TrainingServiceStub(self._ensure_channel())
        return TrainingClient(self._training_stub, self)

    @property
    def checkpoint(self) -> "CheckpointClient":
        if self._checkpoint_stub is None:
            self._checkpoint_stub = CheckpointServiceStub(self._ensure_channel())
        return CheckpointClient(self._checkpoint_stub, self)

    def close(self) -> None:
        with self._lock:
            if self._channel is not None:
                self._channel.close()
                self._channel = None
            self._mesh_stub = None
            self._job_stub = None
            self._training_stub = None
            self._checkpoint_stub = None


@dataclass
class MeshClient:
    """Client for MeshService operations."""

    _stub: MeshServiceStub
    _manager: ClientManager

    def query_mesh(self, request: QueryMeshRequest) -> MeshInfo:
        request.version.CopyFrom(make_version_header())

        def call() -> MeshInfo:
            return self._stub.QueryMesh(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config())

    def check_availability(self, request: CheckAvailabilityRequest) -> Availability:
        request.version.CopyFrom(make_version_header())

        def call() -> Availability:
            return self._stub.CheckAvailability(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config())

    def query_feasible_configs(
        self, request: QueryFeasibleConfigsRequest
    ) -> FeasibleConfigsResponse:
        request.version.CopyFrom(make_version_header())

        def call() -> FeasibleConfigsResponse:
            return self._stub.QueryFeasibleConfigs(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config())

    def estimate_cost(self, request: EstimateCostRequest) -> CostEstimate:
        request.version.CopyFrom(make_version_header())

        def call() -> CostEstimate:
            return self._stub.EstimateCost(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config())


@dataclass
class JobClient:
    """Client for JobService operations."""

    _stub: JobServiceStub
    _manager: ClientManager

    def submit_job(self, request: SubmitJobRequest) -> SubmitJobResponse:
        request.version.CopyFrom(make_version_header())

        def call() -> SubmitJobResponse:
            return self._stub.SubmitJob(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config(), idempotent=False)

    def get_job_status(self, request: GetJobStatusRequest) -> JobStatus:
        request.version.CopyFrom(make_version_header())

        def call() -> JobStatus:
            return self._stub.GetJobStatus(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config())

    def cancel_job(self, request: CancelJobRequest) -> CancelJobResponse:
        request.version.CopyFrom(make_version_header())

        def call() -> CancelJobResponse:
            return self._stub.CancelJob(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config(), idempotent=False)

    def list_jobs(self, request: ListJobsRequest) -> ListJobsResponse:
        request.version.CopyFrom(make_version_header())

        def call() -> ListJobsResponse:
            return self._stub.ListJobs(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config())


@dataclass
class TrainingClient:
    """Client for TrainingService operations."""

    _stub: TrainingServiceStub
    _manager: ClientManager

    def forward_backward(self, request: ForwardBackwardRequest) -> LossResult:
        request.version.CopyFrom(make_version_header())

        def call() -> LossResult:
            return self._stub.ForwardBackward(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config(), idempotent=False)

    def optimizer_step(self, request: OptimizerStepRequest) -> OptimizerStepResponse:
        request.version.CopyFrom(make_version_header())

        def call() -> OptimizerStepResponse:
            return self._stub.OptimizerStep(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config(), idempotent=False)

    def get_diagnostics(self, request: DiagnosticsRequest) -> Diagnostics:
        request.version.CopyFrom(make_version_header())

        def call() -> Diagnostics:
            return self._stub.GetDiagnostics(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config())

    def stream_metrics(self, request: StreamMetricsRequest) -> Iterator[TrainingMetrics]:
        request.version.CopyFrom(make_version_header())
        try:
            yield from self._stub.StreamMetrics(
                request,
                metadata=self._manager._get_metadata(),
            )
        except grpc.RpcError as e:
            raise CommunicationError(
                f"Metrics stream error: {e.code().name}",
                {"code": e.code().name, "details": e.details()},
            ) from e


@dataclass
class CheckpointClient:
    """Client for CheckpointService operations."""

    _stub: CheckpointServiceStub
    _manager: ClientManager

    def save_checkpoint(self, request: SaveCheckpointRequest) -> SaveCheckpointResponse:
        request.version.CopyFrom(make_version_header())

        def call() -> SaveCheckpointResponse:
            return self._stub.SaveCheckpoint(
                request,
                timeout=self._manager.config.timeout_seconds * 10,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config(), idempotent=False)

    def load_checkpoint(self, request: LoadCheckpointRequest) -> LoadCheckpointResponse:
        request.version.CopyFrom(make_version_header())

        def call() -> LoadCheckpointResponse:
            return self._stub.LoadCheckpoint(
                request,
                timeout=self._manager.config.timeout_seconds * 10,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config())

    def list_checkpoints(
        self, request: ListCheckpointsRequest
    ) -> ListCheckpointsResponse:
        request.version.CopyFrom(make_version_header())

        def call() -> ListCheckpointsResponse:
            return self._stub.ListCheckpoints(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config())

    def delete_checkpoint(
        self, request: DeleteCheckpointRequest
    ) -> DeleteCheckpointResponse:
        request.version.CopyFrom(make_version_header())

        def call() -> DeleteCheckpointResponse:
            return self._stub.DeleteCheckpoint(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config(), idempotent=False)

