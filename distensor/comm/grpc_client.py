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
    AssignTopologyRequest,
    AssignTopologyResponse,
    Availability,
    CheckAvailabilityRequest,
    CommandResult,
    CostEstimate,
    DeleteCheckpointRequest,
    DeleteCheckpointResponse,
    Diagnostics,
    DiagnosticsRequest,
    EstimateCostRequest,
    FeasibleConfigsResponse,
    ForwardBackwardRequest,
    GetSyncEventsRequest,
    GetSyncEventsResponse,
    GetTopologyRequest,
    HeartbeatNodeRequest,
    HeartbeatNodeResponse,
    HeartbeatRequest,
    HeartbeatResponse,
    ListCheckpointsRequest,
    ListCheckpointsResponse,
    ListNodesRequest,
    ListNodesResponse,
    LoadCheckpointRequest,
    LoadCheckpointResponse,
    LoadCheckpointShardRequest,
    LoadCheckpointShardResponse,
    LoadShardRequest,
    LoadShardResponse,
    LossConfigProto,
    LossResult,
    MeasureTopologyRequest,
    MeasureTopologyResponse,
    MeshInfo,
    OptimizerStepRequest,
    OptimizerStepResponse,
    P2PAck,
    P2PTensorTransfer,
    PipelineCommand,
    QueryFeasibleConfigsRequest,
    QueryMeshRequest,
    RegisterNodeRequest,
    RegisterNodeResponse,
    ReleaseAllocationRequest,
    ReleaseAllocationResponse,
    RequestAllocationRequest,
    RequestAllocationResponse,
    SaveCheckpointRequest,
    SaveCheckpointResponse,
    SaveCheckpointShardRequest,
    SaveCheckpointShardResponse,
    TopologyResponse,
    UnregisterNodeRequest,
    UnregisterNodeResponse,
    WorkerDiagnosticsRequest,
    WorkerDiagnosticsResponse,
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
    P2PServiceStub,
    SyncServiceStub,
    TrainingServiceStub,
    WorkerServiceStub,
)


@dataclass(frozen=True)
class ClientConfig:
    """Configuration for gRPC client connections.

    Example:
        >>> from distensor.comm.grpc_client import ClientConfig
        >>> config = ClientConfig(endpoint="localhost:50051", insecure=True)
        >>> config.endpoint
        'localhost:50051'
    """

    endpoint: str
    timeout_seconds: float = 30.0
    max_retries: int = 3
    keepalive_seconds: int = 60
    tls_config: TLSConfig | None = None
    insecure: bool = False


def client_config_for_hub(
    endpoint: str,
    *,
    timeout_seconds: float = 30.0,
    max_retries: int = 3,
) -> ClientConfig:
    """Build a ClientConfig for talking to a hub, honoring TLS env vars.

    Reads two environment variables:

    - ``DISTENSOR_HUB_TLS`` — when truthy (``1``/``true``/``yes``/``on``)
      the channel is built with TLS instead of insecure plaintext.
    - ``DISTENSOR_HUB_TLS_CA`` — path to a PEM CA bundle. Setting this
      implies ``DISTENSOR_HUB_TLS=1``. Use this for self-signed dev hub
      certs (the public half is shipped via ``/install/hub-ca.pem``).

    When neither is set the channel is insecure, which preserves the
    existing behavior for in-network sandbox runs and local test rigs.
    Use this helper at every hub-client construction site instead of
    instantiating ``ClientConfig`` by hand, so the entire trainer-side
    plus mesh-discovery surface picks up TLS uniformly when the hub is
    fronted by a TLS terminator.
    """
    import os

    use_tls = os.environ.get("DISTENSOR_HUB_TLS", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    ca_path = os.environ.get("DISTENSOR_HUB_TLS_CA")
    if ca_path:
        use_tls = True

    tls_config = None
    if use_tls:
        from pathlib import Path

        from distensor.comm.security import TLSConfig

        tls_config = TLSConfig(root_certs_path=Path(ca_path) if ca_path else None)

    return ClientConfig(
        endpoint=endpoint,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        insecure=tls_config is None,
        tls_config=tls_config,
    )


@dataclass
class ForwardResult:
    """Result from executing a forward pass.

    Attributes:
        success: Whether execution succeeded.
        output_data: Serialized output activations.
        loss: Loss value (if last stage).
        execution_time_ns: Execution time in nanoseconds.
        error: Error message if failed.
    """

    success: bool
    output_data: bytes = b""
    loss: float = 0.0
    execution_time_ns: int = 0
    error: str = ""


@dataclass
class BackwardResult:
    """Result from executing a backward pass.

    Attributes:
        success: Whether execution succeeded.
        output_data: Serialized output gradients.
        execution_time_ns: Execution time in nanoseconds.
        error: Error message if failed.
    """

    success: bool
    output_data: bytes = b""
    execution_time_ns: int = 0
    error: str = ""


@dataclass
class ClientManager:
    """Manages gRPC channel lifecycle and service stubs.

    Provides access to all service clients through properties. Use for coordinator
    services (mesh, job, training, checkpoint, sync) or worker services (worker, p2p).

    Example for coordinator:
        >>> manager = ClientManager(ClientConfig(endpoint="localhost:50051", insecure=True))
        >>> mesh_info = manager.mesh.query_mesh(QueryMeshRequest())
        >>> topology = manager.sync.assign_topology(request)

    Example for worker:
        >>> manager = ClientManager(ClientConfig(endpoint="localhost:50060", insecure=True))
        >>> result = manager.worker.load_model_shard(request)
    """

    config: ClientConfig
    credentials: Credentials | None = None
    _channel: grpc.Channel | None = field(default=None, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _mesh_stub: MeshServiceStub | None = field(default=None, init=False)
    _job_stub: JobServiceStub | None = field(default=None, init=False)
    _training_stub: TrainingServiceStub | None = field(default=None, init=False)
    _checkpoint_stub: CheckpointServiceStub | None = field(default=None, init=False)
    _sync_stub: SyncServiceStub | None = field(default=None, init=False)
    _worker_stub: WorkerServiceStub | None = field(default=None, init=False)
    _p2p_stub: P2PServiceStub | None = field(default=None, init=False)

    def _ensure_channel(self) -> grpc.Channel:
        if self._channel is not None:
            return self._channel

        with self._lock:
            if self._channel is not None:
                return self._channel

            if self.config.insecure:
                self._channel = create_insecure_channel(self.config.endpoint)
            else:
                self._channel = create_secure_channel(self.config.endpoint, self.config.tls_config)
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
        """Get MeshService client for mesh operations."""
        if self._mesh_stub is None:
            self._mesh_stub = MeshServiceStub(self._ensure_channel())
        return MeshClient(self._mesh_stub, self)

    @property
    def job(self) -> "JobClient":
        """Get JobService client for job management."""
        if self._job_stub is None:
            self._job_stub = JobServiceStub(self._ensure_channel())
        return JobClient(self._job_stub, self)

    @property
    def training(self) -> "TrainingClient":
        """Get TrainingService client for training operations."""
        if self._training_stub is None:
            self._training_stub = TrainingServiceStub(self._ensure_channel())
        return TrainingClient(self._training_stub, self)

    @property
    def checkpoint(self) -> "CheckpointClient":
        """Get CheckpointService client for checkpoint operations."""
        if self._checkpoint_stub is None:
            self._checkpoint_stub = CheckpointServiceStub(self._ensure_channel())
        return CheckpointClient(self._checkpoint_stub, self)

    @property
    def sync(self) -> "SyncClient":
        """Get SyncService client for topology and sync operations."""
        if self._sync_stub is None:
            self._sync_stub = SyncServiceStub(self._ensure_channel())
        return SyncClient(self._sync_stub, self)

    @property
    def worker(self) -> "WorkerClient":
        """Get WorkerService client for worker operations."""
        if self._worker_stub is None:
            self._worker_stub = WorkerServiceStub(self._ensure_channel())
        return WorkerClient(self._worker_stub, self)

    @property
    def p2p(self) -> "P2PClient":
        """Get P2PService client for peer-to-peer tensor transfers."""
        if self._p2p_stub is None:
            self._p2p_stub = P2PServiceStub(self._ensure_channel())
        return P2PClient(self._p2p_stub, self)

    def close(self) -> None:
        """Close the channel and clear all stubs."""
        with self._lock:
            if self._channel is not None:
                self._channel.close()
                self._channel = None
            self._mesh_stub = None
            self._job_stub = None
            self._training_stub = None
            self._checkpoint_stub = None
            self._sync_stub = None
            self._worker_stub = None
            self._p2p_stub = None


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

    def register_node(self, request: RegisterNodeRequest) -> RegisterNodeResponse:
        request.version.CopyFrom(make_version_header())

        def call() -> RegisterNodeResponse:
            return self._stub.RegisterNode(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config(), idempotent=False)

    def heartbeat_node(self, request: HeartbeatNodeRequest) -> HeartbeatNodeResponse:
        request.version.CopyFrom(make_version_header())

        def call() -> HeartbeatNodeResponse:
            return self._stub.HeartbeatNode(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config())

    def unregister_node(self, request: UnregisterNodeRequest) -> UnregisterNodeResponse:
        request.version.CopyFrom(make_version_header())

        def call() -> UnregisterNodeResponse:
            return self._stub.UnregisterNode(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config(), idempotent=False)

    def list_nodes(self, request: ListNodesRequest) -> ListNodesResponse:
        request.version.CopyFrom(make_version_header())

        def call() -> ListNodesResponse:
            return self._stub.ListNodes(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config())

    def measure_topology(self, request: MeasureTopologyRequest) -> MeasureTopologyResponse:
        request.version.CopyFrom(make_version_header())

        def call() -> MeasureTopologyResponse:
            return self._stub.MeasureTopology(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config(), idempotent=False)

    def RequestAllocation(self, request: RequestAllocationRequest) -> RequestAllocationResponse:
        """Request worker allocation from the mesh."""
        request.version.CopyFrom(make_version_header())

        def call() -> RequestAllocationResponse:
            return self._stub.RequestAllocation(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config(), idempotent=False)

    def ReleaseAllocation(self, request: ReleaseAllocationRequest) -> ReleaseAllocationResponse:
        """Release worker allocation."""
        request.version.CopyFrom(make_version_header())

        def call() -> ReleaseAllocationResponse:
            return self._stub.ReleaseAllocation(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config(), idempotent=False)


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

    def list_checkpoints(self, request: ListCheckpointsRequest) -> ListCheckpointsResponse:
        request.version.CopyFrom(make_version_header())

        def call() -> ListCheckpointsResponse:
            return self._stub.ListCheckpoints(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config())

    def delete_checkpoint(self, request: DeleteCheckpointRequest) -> DeleteCheckpointResponse:
        request.version.CopyFrom(make_version_header())

        def call() -> DeleteCheckpointResponse:
            return self._stub.DeleteCheckpoint(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config(), idempotent=False)


@dataclass
class SyncClient:
    """Client for SyncService operations (topology management and sync events)."""

    _stub: SyncServiceStub
    _manager: ClientManager

    def assign_topology(self, request: AssignTopologyRequest) -> AssignTopologyResponse:
        """Assign workers to a 4D parallelism topology.

        Args:
            request: Topology assignment request with parallelism config and worker IDs.

        Returns:
            Response with worker position assignments.
        """
        request.version.CopyFrom(make_version_header())

        def call() -> AssignTopologyResponse:
            return self._stub.AssignTopology(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config(), idempotent=False)

    def get_topology(self, request: GetTopologyRequest) -> TopologyResponse:
        """Get the current topology for a job.

        Args:
            request: Request with job ID.

        Returns:
            Response with worker positions and parallelism config.
        """
        request.version.CopyFrom(make_version_header())

        def call() -> TopologyResponse:
            return self._stub.GetTopology(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config())

    def get_sync_events(self, request: GetSyncEventsRequest) -> GetSyncEventsResponse:
        """Get sync events for observability.

        Args:
            request: Request with job ID and optional filters.

        Returns:
            Response with list of sync events.
        """
        request.version.CopyFrom(make_version_header())

        def call() -> GetSyncEventsResponse:
            return self._stub.GetSyncEvents(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config())


@dataclass
class WorkerClient:
    """Client for WorkerService operations (model loading, pipeline execution, checkpoints)."""

    _stub: WorkerServiceStub
    _manager: ClientManager

    def load_model_shard(self, request: LoadShardRequest) -> LoadShardResponse:
        """Load a model shard onto the worker.

        Args:
            request: Request with job ID, stage ID, and model state.

        Returns:
            Response with load status and memory usage.
        """
        request.version.CopyFrom(make_version_header())

        def call() -> LoadShardResponse:
            return self._stub.LoadModelShard(
                request,
                timeout=self._manager.config.timeout_seconds * 2,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config(), idempotent=False)

    def execute_command(self, commands: Iterator[PipelineCommand]) -> Iterator[CommandResult]:
        """Execute pipeline commands (bidirectional streaming).

        Args:
            commands: Iterator of pipeline commands (forward, backward, sync).

        Yields:
            Command execution results.
        """
        try:
            yield from self._stub.ExecuteCommand(
                commands,
                metadata=self._manager._get_metadata(),
            )
        except grpc.RpcError as e:
            raise CommunicationError(
                f"ExecuteCommand stream error: {e.code().name}",
                {"code": e.code().name, "details": e.details()},
            ) from e

    def execute_forward(
        self,
        activations: bytes,
        micro_batch_id: int,
        source_stage: int,
        target_stage: int,
        job_id: str,
        labels: bytes | None = None,
        loss_config: "LossConfigProto | None" = None,
        named_inputs: dict[str, bytes] | None = None,
    ) -> "ForwardResult":
        """Execute a forward pass on this worker.

        Args:
            activations: Serialized input tensor (single tensor input).
            micro_batch_id: Micro-batch identifier.
            source_stage: Source pipeline stage (-1 for input).
            target_stage: Target pipeline stage.
            job_id: Job identifier.
            labels: Optional serialized labels for loss computation (last stage).
            loss_config: Optional loss configuration proto (last stage).
            named_inputs: Optional dict of named tensor inputs (Phase 2 transport).
                When provided, takes precedence over 'activations' for dict-based models.

        Returns:
            ForwardResult with output_data, loss, and timing.
        """
        from distensor.proto import (
            ForwardMicrobatch,
            JobId,
            PipelineCommand,
        )

        fwd = ForwardMicrobatch(
            micro_batch_id=micro_batch_id,
            activations=activations,
            source_stage=source_stage,
            target_stage=target_stage,
            job_id=JobId(uuid=job_id),
        )
        if labels:
            fwd.labels = labels
        if loss_config:
            fwd.loss_config.CopyFrom(loss_config)
        if named_inputs:
            for key, tensor_bytes in named_inputs.items():
                fwd.named_inputs[key] = tensor_bytes

        cmd = PipelineCommand(version=make_version_header(), forward=fwd)

        try:
            responses = list(
                self._stub.ExecuteCommand(
                    iter([cmd]),
                    metadata=self._manager._get_metadata(),
                )
            )
            if responses and responses[0].success:
                return ForwardResult(
                    success=True,
                    output_data=responses[0].output_data,
                    loss=responses[0].loss if responses[0].loss else 0.0,
                    execution_time_ns=responses[0].execution_time.nanos,
                )
            else:
                error = responses[0].error if responses else None
                return ForwardResult(
                    success=False,
                    error=str(error) if error else "No response",
                )
        except grpc.RpcError as e:
            raise CommunicationError(
                f"Forward error: {e.code().name}",
                {"code": e.code().name, "details": e.details()},
            ) from e

    def execute_backward(
        self,
        gradients: bytes,
        micro_batch_id: int,
        source_stage: int,
        target_stage: int,
        job_id: str,
    ) -> "BackwardResult":
        """Execute a backward pass on this worker.

        Args:
            gradients: Serialized gradient tensor.
            micro_batch_id: Micro-batch identifier.
            source_stage: Source pipeline stage.
            target_stage: Target pipeline stage.
            job_id: Job identifier.

        Returns:
            BackwardResult with output gradients and timing.
        """
        from distensor.proto import (
            BackwardMicrobatch,
            JobId,
            PipelineCommand,
        )

        bwd = BackwardMicrobatch(
            micro_batch_id=micro_batch_id,
            gradients=gradients,
            source_stage=source_stage,
            target_stage=target_stage,
            job_id=JobId(uuid=job_id),
        )

        cmd = PipelineCommand(version=make_version_header(), backward=bwd)

        try:
            responses = list(
                self._stub.ExecuteCommand(
                    iter([cmd]),
                    metadata=self._manager._get_metadata(),
                )
            )
            if responses and responses[0].success:
                return BackwardResult(
                    success=True,
                    output_data=responses[0].output_data,
                    execution_time_ns=responses[0].execution_time.nanos,
                )
            else:
                error = responses[0].error if responses else None
                return BackwardResult(
                    success=False,
                    error=str(error) if error else "No response",
                )
        except grpc.RpcError as e:
            raise CommunicationError(
                f"Backward error: {e.code().name}",
                {"code": e.code().name, "details": e.details()},
            ) from e

    def heartbeat(self, request: HeartbeatRequest) -> HeartbeatResponse:
        """Send heartbeat to worker.

        Args:
            request: Heartbeat request.

        Returns:
            Heartbeat response with ack and optional commands.
        """

        def call() -> HeartbeatResponse:
            return self._stub.Heartbeat(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config())

    def stream_heartbeat(self, requests: Iterator[HeartbeatRequest]) -> Iterator[HeartbeatResponse]:
        """Stream heartbeats (bidirectional streaming).

        Args:
            requests: Iterator of heartbeat requests.

        Yields:
            Heartbeat responses.
        """
        try:
            yield from self._stub.StreamHeartbeat(
                requests,
                metadata=self._manager._get_metadata(),
            )
        except grpc.RpcError as e:
            raise CommunicationError(
                f"Heartbeat stream error: {e.code().name}",
                {"code": e.code().name, "details": e.details()},
            ) from e

    def save_checkpoint_shard(
        self, request: SaveCheckpointShardRequest
    ) -> SaveCheckpointShardResponse:
        """Save this worker's checkpoint shard.

        Args:
            request: Request with checkpoint config and destination.

        Returns:
            Response with shard locations.
        """
        request.version.CopyFrom(make_version_header())

        def call() -> SaveCheckpointShardResponse:
            return self._stub.SaveCheckpointShard(
                request,
                timeout=self._manager.config.timeout_seconds * 10,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config(), idempotent=False)

    def load_checkpoint_shard(
        self, request: LoadCheckpointShardRequest
    ) -> LoadCheckpointShardResponse:
        """Load a checkpoint shard into this worker.

        Args:
            request: Request with shard locations.

        Returns:
            Response with load status.
        """
        request.version.CopyFrom(make_version_header())

        def call() -> LoadCheckpointShardResponse:
            return self._stub.LoadCheckpointShard(
                request,
                timeout=self._manager.config.timeout_seconds * 10,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config())

    def get_sync_events(self, request: GetSyncEventsRequest) -> GetSyncEventsResponse:
        """Get sync events from this worker for observability.

        Args:
            request: Request with optional limit and since filter.

        Returns:
            Response with list of sync events.
        """
        request.version.CopyFrom(make_version_header())

        def call() -> GetSyncEventsResponse:
            return self._stub.GetSyncEvents(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config())

    def get_diagnostics(
        self,
        request: WorkerDiagnosticsRequest,
        *,
        timeout: float | None = None,
    ) -> WorkerDiagnosticsResponse:
        """Fetch a memory/compute diagnostics snapshot from this worker.

        Args:
            request: Diagnostics request (job_id, include_* flags).
            timeout: Optional per-call timeout in seconds. Defaults to the
                client's configured ``timeout_seconds``. The hub uses a
                short timeout (~5s) when fanning out.

        Returns:
            WorkerDiagnosticsResponse with MemoryInfo and backend metadata.
        """
        request.version.CopyFrom(make_version_header())
        effective_timeout = timeout if timeout is not None else self._manager.config.timeout_seconds

        def call() -> WorkerDiagnosticsResponse:
            return self._stub.GetDiagnostics(
                request,
                timeout=effective_timeout,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config())


@dataclass
class P2PClient:
    """Client for P2PService operations (direct worker-to-worker tensor transfer)."""

    _stub: P2PServiceStub
    _manager: ClientManager

    def transfer_tensor(self, request: P2PTensorTransfer) -> P2PAck:
        """Transfer a tensor to another worker.

        Args:
            request: Transfer request with tensor data and metadata.

        Returns:
            Acknowledgment with success status.
        """
        request.version.CopyFrom(make_version_header())

        def call() -> P2PAck:
            return self._stub.TransferTensor(
                request,
                timeout=self._manager.config.timeout_seconds,
                metadata=self._manager._get_metadata(),
            )

        return retry_call(call, self._manager._retry_config(), idempotent=False)

    def allreduce_stream(
        self, requests: Iterator[P2PTensorTransfer]
    ) -> Iterator[P2PTensorTransfer]:
        """Bidirectional streaming AllReduce operation.

        Args:
            requests: Iterator of tensor chunks to reduce.

        Yields:
            Reduced tensor chunks.
        """
        try:
            yield from self._stub.AllReduceStream(
                requests,
                metadata=self._manager._get_metadata(),
            )
        except grpc.RpcError as e:
            raise CommunicationError(
                f"AllReduce stream error: {e.code().name}",
                {"code": e.code().name, "details": e.details()},
            ) from e
