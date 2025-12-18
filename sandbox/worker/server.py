"""Worker gRPC server for sandbox mesh with P2P sync support.

Uses distensor.comm for peer-to-peer communication with managed connections.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time
import uuid
from concurrent import futures
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import grpc

if TYPE_CHECKING:
    from collections.abc import Iterator

    import torch

from distensor.comm import (
    ClientConfig,
    ClientManager,
    P2PClient,
    make_version_header,
)
from distensor.proto import (
    Duration,
    Error,
    ErrorCode,
    P2PAck,
    P2PTensorTransfer,
    SyncEvent,
    SyncEventType,
    SyncPhase,
    TensorMetadata,
    Timestamp,
    TransferType,
)
from distensor.proto.checkpoint_pb2 import (
    CheckpointFinalizeRequest,
    CheckpointFinalizeResponse,
    CheckpointPrepareRequest,
    CheckpointPrepareResponse,
    LoadCheckpointShardRequest,
    LoadCheckpointShardResponse,
    SaveCheckpointShardRequest,
    SaveCheckpointShardResponse,
    ShardLocation,
)
from distensor.proto.services_pb2_grpc import (
    P2PServiceServicer,
    WorkerServiceServicer,
    add_P2PServiceServicer_to_server,
    add_WorkerServiceServicer_to_server,
)
from distensor.proto.worker_pb2 import (
    BackwardMicrobatch,
    CommandResult,
    ForwardMicrobatch,
    HeartbeatRequest,
    HeartbeatResponse,
    LoadShardRequest,
    LoadShardResponse,
    PipelineCommand,
    SyncGradients,
    WorkerStatus,
)
from sandbox.worker.model_shard import (
    ModelShard,
    ShardMetadata,
    deserialize_tensor,
    serialize_tensor,
)

# Optional weight loading support
try:
    from distensor.weights import (
        LoadResult,
        WeightLoader,
        WeightsSource,
    )

    WEIGHTS_AVAILABLE = True
except ImportError:
    WEIGHTS_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_PORT = 50052
DEFAULT_P2P_PORT = 50053


def make_timestamp() -> Timestamp:
    """Create current timestamp."""
    now = time.time()
    return Timestamp(seconds=int(now), nanos=int((now % 1) * 1e9))


@dataclass
class WorkerPosition:
    """Worker position in the 4D grid."""

    dp_rank: int = 0
    tp_rank: int = 0
    pp_stage: int = 0


@dataclass
class SyncEventRecord:
    """Record of a sync event for observability."""

    event_type: SyncEventType
    tensor_size_bytes: int
    duration_ms: float
    participants: list[str]
    sync_id: str
    phase: SyncPhase
    micro_batch_id: int = 0
    timestamp: float = field(default_factory=time.time)


class TensorBuffer:
    """Thread-safe buffer for tensor data during sync operations."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._activations: dict[str, bytes] = {}  # sync_id -> tensor data
        self._gradients: dict[str, bytes] = {}
        self._allreduce_chunks: dict[str, list[bytes]] = {}  # sync_id -> list of chunks
        self._conditions: dict[str, threading.Condition] = {}

    def _get_condition(self, key: str) -> threading.Condition:
        with self._lock:
            if key not in self._conditions:
                self._conditions[key] = threading.Condition()
            return self._conditions[key]

    def store_activation(self, sync_id: str, data: bytes) -> None:
        """Store activation data."""
        cond = self._get_condition(f"act_{sync_id}")
        with cond:
            self._activations[sync_id] = data
            cond.notify_all()

    def get_activation(self, sync_id: str, timeout: float = 30.0) -> bytes | None:
        """Get activation data, waiting if necessary."""
        cond = self._get_condition(f"act_{sync_id}")
        with cond:
            if sync_id not in self._activations:
                cond.wait(timeout)
            return self._activations.pop(sync_id, None)

    def store_gradient(self, sync_id: str, data: bytes) -> None:
        """Store gradient data."""
        cond = self._get_condition(f"grad_{sync_id}")
        with cond:
            self._gradients[sync_id] = data
            cond.notify_all()

    def get_gradient(self, sync_id: str, timeout: float = 30.0) -> bytes | None:
        """Get gradient data, waiting if necessary."""
        cond = self._get_condition(f"grad_{sync_id}")
        with cond:
            if sync_id not in self._gradients:
                cond.wait(timeout)
            return self._gradients.pop(sync_id, None)

    def add_allreduce_chunk(self, sync_id: str, data: bytes) -> None:
        """Add a chunk for allreduce."""
        with self._lock:
            if sync_id not in self._allreduce_chunks:
                self._allreduce_chunks[sync_id] = []
            self._allreduce_chunks[sync_id].append(data)

    def get_allreduce_chunks(self, sync_id: str) -> list[bytes]:
        """Get all chunks for allreduce."""
        with self._lock:
            return self._allreduce_chunks.pop(sync_id, [])


class SyncEventLogger:
    """Logger for sync events."""

    def __init__(self, worker_id: str, max_events: int = 1000) -> None:
        self._worker_id = worker_id
        self._lock = threading.Lock()
        self._events: list[SyncEventRecord] = []
        self._max_events = max_events

    def log_event(
        self,
        event_type: SyncEventType,
        tensor_size_bytes: int,
        duration_ms: float,
        participants: list[str],
        sync_id: str,
        phase: SyncPhase = SyncPhase.SYNC_PHASE_FORWARD,
        micro_batch_id: int = 0,
    ) -> None:
        """Log a sync event."""
        record = SyncEventRecord(
            event_type=event_type,
            tensor_size_bytes=tensor_size_bytes,
            duration_ms=duration_ms,
            participants=participants,
            sync_id=sync_id,
            phase=phase,
            micro_batch_id=micro_batch_id,
        )
        with self._lock:
            self._events.append(record)
            if len(self._events) > self._max_events:
                self._events = self._events[-self._max_events :]

        # Get enum name - handle both protobuf int values and Python enums
        try:
            event_name = SyncEventType.Name(event_type)
        except (ValueError, TypeError):
            event_name = str(event_type)

        logger.info(
            f"[SYNC] {event_name} worker={self._worker_id} "
            f"size={tensor_size_bytes}B duration={duration_ms:.2f}ms "
            f"participants={participants}"
        )

    def get_events(self, limit: int = 100) -> list[SyncEvent]:
        """Get recent events as proto messages."""
        with self._lock:
            records = self._events[-limit:]

        events = []
        for r in records:
            events.append(
                SyncEvent(
                    version=make_version_header(),
                    timestamp=Timestamp(
                        seconds=int(r.timestamp), nanos=int((r.timestamp % 1) * 1e9)
                    ),
                    event_type=r.event_type,
                    worker_id=self._worker_id,
                    tensor_size_bytes=r.tensor_size_bytes,
                    duration=Duration(
                        seconds=int(r.duration_ms / 1000),
                        nanos=int((r.duration_ms % 1000) * 1e6),
                    ),
                    participants=r.participants,
                    sync_id=r.sync_id,
                    phase=r.phase,
                    micro_batch_id=r.micro_batch_id,
                )
            )
        return events


class P2PServiceImpl(P2PServiceServicer):
    """P2P service for direct worker-to-worker communication."""

    def __init__(
        self,
        worker_id: str,
        buffer: TensorBuffer,
        event_logger: SyncEventLogger,
    ) -> None:
        self.worker_id = worker_id
        self._buffer = buffer
        self._event_logger = event_logger

    def TransferTensor(self, request: P2PTensorTransfer, context: grpc.ServicerContext) -> P2PAck:
        """Receive a tensor transfer from another worker."""
        del context  # unused
        start = time.time()

        sync_id = request.sync_id
        transfer_type = request.transfer_type
        tensor_data = request.tensor_data
        source = request.source_worker

        if transfer_type == TransferType.TRANSFER_TYPE_ACTIVATION:
            self._buffer.store_activation(sync_id, tensor_data)
            event_type = SyncEventType.SYNC_EVENT_TYPE_PP_RECV
            phase = SyncPhase.SYNC_PHASE_FORWARD
        elif transfer_type == TransferType.TRANSFER_TYPE_GRADIENT:
            self._buffer.store_gradient(sync_id, tensor_data)
            event_type = SyncEventType.SYNC_EVENT_TYPE_PP_RECV
            phase = SyncPhase.SYNC_PHASE_BACKWARD
        elif transfer_type == TransferType.TRANSFER_TYPE_ALLREDUCE:
            self._buffer.add_allreduce_chunk(sync_id, tensor_data)
            event_type = SyncEventType.SYNC_EVENT_TYPE_TP_ALLREDUCE
            phase = SyncPhase.SYNC_PHASE_FORWARD
        else:
            return P2PAck(
                version=make_version_header(),
                sync_id=sync_id,
                success=False,
            )

        elapsed_ms = (time.time() - start) * 1000
        self._event_logger.log_event(
            event_type=event_type,
            tensor_size_bytes=len(tensor_data),
            duration_ms=elapsed_ms,
            participants=[source, self.worker_id],
            sync_id=sync_id,
            phase=phase,
            micro_batch_id=request.micro_batch_id,
        )

        return P2PAck(
            version=make_version_header(),
            sync_id=sync_id,
            success=True,
        )

    def AllReduceStream(
        self, request_iterator: Iterator[P2PTensorTransfer], context: grpc.ServicerContext
    ) -> Iterator[P2PTensorTransfer]:
        """Bidirectional streaming for AllReduce operations."""
        del context  # unused

        for request in request_iterator:
            # Store incoming chunk
            self._buffer.add_allreduce_chunk(request.sync_id, request.tensor_data)

            # Echo back (in real impl, would do reduction)
            yield P2PTensorTransfer(
                version=make_version_header(),
                sync_id=request.sync_id,
                source_worker=self.worker_id,
                target_worker=request.source_worker,
                tensor_data=request.tensor_data,
                metadata=request.metadata,
                transfer_type=TransferType.TRANSFER_TYPE_ALLREDUCE,
            )


class WorkerServiceImpl(WorkerServiceServicer):
    """Worker service with sync support and real model execution."""

    def __init__(
        self,
        worker_id: str,
        gpu_type: str = "A100",
        gpu_memory_gb: float = 40.0,
        buffer: TensorBuffer | None = None,
        event_logger: SyncEventLogger | None = None,
        device: str = "cpu",
    ) -> None:
        self.worker_id = worker_id
        self.gpu_type = gpu_type
        self.gpu_memory_gb = gpu_memory_gb
        self.status = WorkerStatus.WORKER_STATUS_IDLE
        self.position = WorkerPosition()
        self._device = device
        self._buffer = buffer or TensorBuffer()
        self._event_logger = event_logger or SyncEventLogger(worker_id)
        self._peer_channels: dict[str, ClientManager] = {}  # address -> ClientManager for P2P

        # Model shards: job_id -> ModelShard
        self._model_shards: dict[str, ModelShard] = {}

        # Labels for loss computation (set by harness before forward)
        self._current_labels: dict[int, torch.Tensor] = {}  # micro_batch_id -> labels

        # Training metrics
        self._last_loss: float | None = None
        self._last_grad_norms: dict[str, float] = {}

    def set_position(self, dp_rank: int, tp_rank: int, pp_stage: int) -> None:
        """Set worker position in the 4D grid."""
        self.position = WorkerPosition(dp_rank=dp_rank, tp_rank=tp_rank, pp_stage=pp_stage)
        logger.info(f"Worker {self.worker_id} position: dp={dp_rank}, tp={tp_rank}, pp={pp_stage}")

    def get_model_shard(self, job_id: str) -> ModelShard | None:
        """Get the model shard for a job.

        Args:
            job_id: Job ID

        Returns:
            ModelShard or None if not loaded
        """
        return self._model_shards.get(job_id)

    def set_labels(self, micro_batch_id: int, labels: torch.Tensor) -> None:
        """Set labels for a micro-batch (used for loss computation in last stage).

        Args:
            micro_batch_id: Micro-batch ID
            labels: Label tensor
        """
        self._current_labels[micro_batch_id] = labels

    def get_last_loss(self) -> float | None:
        """Get the loss from the last forward pass."""
        return self._last_loss

    def get_last_grad_norms(self) -> dict[str, float]:
        """Get gradient norms from the last backward pass."""
        return self._last_grad_norms.copy()

    def get_gradients(self, job_id: str) -> dict[str, torch.Tensor]:
        """Get all gradients from the model shard.

        Args:
            job_id: Job ID

        Returns:
            Dict of parameter name to gradient tensor
        """
        shard = self._model_shards.get(job_id)
        if shard is None:
            return {}
        return shard.get_gradients()

    def set_gradients(self, job_id: str, gradients: dict[str, torch.Tensor]) -> None:
        """Set gradients on the model shard (after AllReduce).

        Args:
            job_id: Job ID
            gradients: Dict of parameter name to gradient tensor
        """
        shard = self._model_shards.get(job_id)
        if shard is not None:
            shard.set_gradients(gradients)

    def _get_peer_client(self, address: str) -> P2PClient:
        """Get or create a P2PClient for a peer.

        Uses ClientManager from distensor.comm for managed connections.

        Args:
            address: Peer address in format "host:port".

        Returns:
            P2PClient for the peer.
        """
        if address not in self._peer_channels:
            config = ClientConfig(
                endpoint=address,
                timeout_seconds=30.0,
                max_retries=3,
                insecure=True,
            )
            self._peer_channels[address] = ClientManager(config=config)
        return self._peer_channels[address].p2p

    def ExecuteCommand(
        self, request_iterator: Iterator[PipelineCommand], context: grpc.ServicerContext
    ) -> Iterator[CommandResult]:
        """Execute pipeline commands including sync operations."""
        del context  # unused

        for cmd in request_iterator:
            start = time.time()
            result = self._process_command(cmd)
            elapsed = time.time() - start

            yield CommandResult(
                success=result.get("success", True),
                output_data=result.get("output_data", b""),
                output_metadata=result.get("output_metadata"),
                execution_time=Duration(seconds=0, nanos=int(elapsed * 1e9)),
            )

    def _process_command(self, cmd: PipelineCommand) -> dict:
        """Process a single pipeline command."""
        if cmd.HasField("forward"):
            return self._process_forward(cmd.forward)
        elif cmd.HasField("backward"):
            return self._process_backward(cmd.backward)
        elif cmd.HasField("sync"):
            return self._process_sync(cmd.sync)
        elif cmd.HasField("load"):
            # Load activations from storage
            return {"success": True}
        elif cmd.HasField("save"):
            # Save activations to storage
            return {"success": True}
        else:
            return {"success": True}

    def _process_forward(self, fwd: ForwardMicrobatch) -> dict[str, Any]:
        """Process forward microbatch - execute real forward pass.

        Args:
            fwd: ForwardMicrobatch proto message

        Returns:
            Dict with success status, output tensor, and optional loss
        """
        start = time.time()
        sync_id = f"fwd_{fwd.micro_batch_id}_{fwd.source_stage}_{fwd.target_stage}"
        job_id = fwd.job_id.uuid if fwd.HasField("job_id") else "default"

        # Get model shard
        shard = self._model_shards.get(job_id)

        # Deserialize input tensor
        if fwd.activations:
            input_tensor = deserialize_tensor(fwd.activations, self._device)
            self._event_logger.log_event(
                event_type=SyncEventType.SYNC_EVENT_TYPE_PP_RECV,
                tensor_size_bytes=len(fwd.activations),
                duration_ms=0.0,
                participants=[f"stage_{fwd.source_stage}", self.worker_id],
                sync_id=sync_id,
                phase=SyncPhase.SYNC_PHASE_FORWARD,
                micro_batch_id=fwd.micro_batch_id,
            )
        else:
            # No input - error for non-first stage
            return {"success": False, "error": "No input activations"}

        # Execute forward pass if we have a shard
        if shard is not None and shard.module is not None:
            # Get labels if this is the last stage
            labels = self._current_labels.pop(fwd.micro_batch_id, None)

            result = shard.forward(
                input_tensor=input_tensor,
                labels=labels,
                micro_batch_id=fwd.micro_batch_id,
            )

            output_data = serialize_tensor(result.output)

            # Store loss if computed
            if result.loss is not None:
                self._last_loss = result.loss
                logger.info(f"[FORWARD] stage={fwd.target_stage} loss={result.loss:.4f}")
            else:
                logger.info(
                    f"[FORWARD] stage={fwd.target_stage} output_shape={list(result.output.shape)}"
                )

            elapsed_ms = (time.time() - start) * 1000
            return {
                "success": True,
                "output_data": output_data,
                "loss": result.loss,
                "elapsed_ms": elapsed_ms,
            }
        else:
            # No shard - pass through (simulation mode)
            elapsed_ms = (time.time() - start) * 1000
            return {"success": True, "output_data": fwd.activations, "elapsed_ms": elapsed_ms}

    def _process_backward(self, bwd: BackwardMicrobatch) -> dict[str, Any]:
        """Process backward microbatch - execute real backward pass.

        Args:
            bwd: BackwardMicrobatch proto message

        Returns:
            Dict with success status and gradient output
        """
        start = time.time()
        sync_id = f"bwd_{bwd.micro_batch_id}_{bwd.source_stage}_{bwd.target_stage}"
        job_id = bwd.job_id.uuid if bwd.HasField("job_id") else "default"

        # Get model shard
        shard = self._model_shards.get(job_id)

        # Deserialize gradient tensor (if not last stage)
        grad_output = None
        if bwd.gradients:
            grad_output = deserialize_tensor(bwd.gradients, self._device)
            self._event_logger.log_event(
                event_type=SyncEventType.SYNC_EVENT_TYPE_PP_RECV,
                tensor_size_bytes=len(bwd.gradients),
                duration_ms=0.0,
                participants=[f"stage_{bwd.source_stage}", self.worker_id],
                sync_id=sync_id,
                phase=SyncPhase.SYNC_PHASE_BACKWARD,
                micro_batch_id=bwd.micro_batch_id,
            )

        # Execute backward pass if we have a shard
        if shard is not None and shard.module is not None:
            result = shard.backward(
                grad_output=grad_output,
                micro_batch_id=bwd.micro_batch_id,
            )

            # Store gradient norms
            self._last_grad_norms = result.grad_norms

            # Serialize gradient for previous stage
            output_data = b""
            if result.grad_input is not None:
                output_data = serialize_tensor(result.grad_input)

            elapsed_ms = (time.time() - start) * 1000
            logger.info(
                f"[BACKWARD] stage={bwd.target_stage} grad_norms={len(result.grad_norms)} params"
            )
            return {
                "success": True,
                "output_data": output_data,
                "grad_norms": result.grad_norms,
                "elapsed_ms": elapsed_ms,
            }
        else:
            # No shard - pass through (simulation mode)
            elapsed_ms = (time.time() - start) * 1000
            return {"success": True, "output_data": bwd.gradients, "elapsed_ms": elapsed_ms}

    def _process_sync(self, sync: SyncGradients) -> dict[str, Any]:
        """Process gradient sync (DP AllReduce).

        This handles gradient synchronization across DP replicas.
        The actual AllReduce is coordinated by the harness.
        """
        sync_id = sync.sync_id
        job_id = sync.job_id.uuid if sync.HasField("job_id") else "default"
        start = time.time()

        # Get gradients from model shard
        shard = self._model_shards.get(job_id)
        total_grad_bytes = 0

        if shard is not None:
            gradients = shard.get_gradients()
            for grad in gradients.values():
                total_grad_bytes += grad.numel() * grad.element_size()

        elapsed_ms = (time.time() - start) * 1000
        self._event_logger.log_event(
            event_type=SyncEventType.SYNC_EVENT_TYPE_DP_ALLREDUCE,
            tensor_size_bytes=total_grad_bytes,
            duration_ms=elapsed_ms,
            participants=[self.worker_id],  # Updated by harness with all DP workers
            sync_id=sync_id,
            phase=SyncPhase.SYNC_PHASE_BACKWARD,
        )

        return {
            "success": True,
            "grad_bytes": total_grad_bytes,
            "elapsed_ms": elapsed_ms,
        }

    def zero_grad(self, job_id: str) -> None:
        """Zero gradients on the model shard.

        Args:
            job_id: Job ID
        """
        shard = self._model_shards.get(job_id)
        if shard is not None:
            shard.zero_grad()

    def get_parameters(self, job_id: str) -> list[torch.nn.Parameter]:
        """Get parameters from the model shard.

        Args:
            job_id: Job ID

        Returns:
            List of parameters
        """
        shard = self._model_shards.get(job_id)
        if shard is None:
            return []
        return shard.parameters()

    def get_state_dict(self, job_id: str) -> dict[str, Any]:
        """Get the state dict from the model shard.

        Args:
            job_id: Job ID

        Returns:
            State dict
        """
        shard = self._model_shards.get(job_id)
        if shard is None:
            return {}
        return shard.state_dict()

    def load_state_dict(self, job_id: str, state_dict: dict[str, Any]) -> None:
        """Load state dict into the model shard.

        Args:
            job_id: Job ID
            state_dict: State dict to load
        """
        shard = self._model_shards.get(job_id)
        if shard is not None:
            shard.load_state_dict(state_dict)

    def LoadModelShard(
        self, request: LoadShardRequest, context: grpc.ServicerContext
    ) -> LoadShardResponse:
        """Load a model shard onto the worker.

        Supports two modes:
        1. From serialized state dict (model_state bytes)
        2. From WeightsSource (model_path as JSON config) for direct loading

        The second mode is more efficient for large models as the worker
        downloads only its required shards directly from the source.
        """
        del context  # unused
        start = time.time()

        job_id = request.job_id.uuid
        stage_id = request.stage_id
        is_first_stage = request.is_first_stage if hasattr(request, "is_first_stage") else False
        is_last_stage = request.is_last_stage if hasattr(request, "is_last_stage") else False

        # Create model shard with metadata
        metadata = ShardMetadata(
            stage_id=stage_id,
            layer_names=list(request.layer_names),
            is_first_stage=is_first_stage,
            is_last_stage=is_last_stage,
        )
        shard = ModelShard(metadata=metadata, device=self._device)

        # Try to load from WeightsSource if model_path looks like JSON config
        if request.model_path and request.model_path.startswith("{"):
            result = self._load_from_weights_source(
                shard=shard,
                source_config_json=request.model_path,
                stage_id=stage_id,
                job_id=job_id,
            )
            if not result.success:
                return LoadShardResponse(
                    success=False,
                    error_message="; ".join(result.errors),
                )
            memory_used = result.total_bytes
            param_count = result.loaded_params
        elif request.model_state:
            # Load model state from serialized bytes
            try:
                shard.load_from_bytes(request.model_state)
                logger.info(
                    f"Loaded shard for job={job_id} stage={stage_id} "
                    f"params={shard.metadata.param_count}"
                )
            except Exception as e:
                logger.error(f"Failed to load shard: {e}")
                return LoadShardResponse(
                    success=False,
                    error_message=str(e),
                )
            memory_used = shard.metadata.param_bytes
            param_count = shard.metadata.param_count
        else:
            # No weights to load - empty shard
            memory_used = 0
            param_count = 0

        # Store the shard
        self._model_shards[job_id] = shard

        elapsed = time.time() - start

        # Build loaded params info
        loaded_params = {}
        if shard.module is not None:
            for name, param in shard.module.named_parameters():
                loaded_params[name] = TensorMetadata(
                    shape=list(param.shape),
                    dtype=str(param.dtype).split(".")[-1],
                    device=str(param.device),
                    numel=param.numel(),
                    size_bytes=param.numel() * param.element_size(),
                )

        logger.info(
            f"Loaded shard job={job_id} stage={stage_id} "
            f"params={param_count} bytes={memory_used} time={elapsed:.2f}s"
        )

        return LoadShardResponse(
            success=True,
            memory_used_bytes=memory_used,
            load_time=Duration(seconds=int(elapsed), nanos=int((elapsed % 1) * 1e9)),
            loaded_params=loaded_params,
        )

    def _load_from_weights_source(
        self,
        shard: ModelShard,
        source_config_json: str,
        stage_id: int,
        _job_id: str,
    ) -> Any:
        """Load weights directly from a WeightsSource.

        Workers can load weights directly from sources (HuggingFace, S3, GCS)
        without the coordinator having to download and re-transmit.

        Args:
            shard: ModelShard to load into
            source_config_json: JSON-serialized WeightsSource config
            stage_id: Pipeline stage ID (pp_rank)
            job_id: Job identifier

        Returns:
            LoadResult with load statistics
        """
        import json

        if not WEIGHTS_AVAILABLE:
            # Return a simple result-like object
            class SimpleResult:
                def __init__(self) -> None:
                    self.success = False
                    self.errors = ["distensor.weights module not available"]
                    self.total_bytes = 0
                    self.loaded_params = 0

            return SimpleResult()

        try:
            # Parse source config
            config_dict = json.loads(source_config_json)
            source = WeightsSource.from_dict(config_dict)

            # Get parallelism config from source config
            tp_degree = config_dict.get("tp_degree", 1)
            pp_degree = config_dict.get("pp_degree", 1)
            tp_rank = config_dict.get("tp_rank", 0)
            model_type = config_dict.get("model_type", "llama")

            # Create loader for this worker's position
            loader = WeightLoader(
                source=source,
                pp_rank=stage_id,
                tp_rank=tp_rank,
                pp_degree=pp_degree,
                tp_degree=tp_degree,
                model_type=model_type,
            )

            # Load into model shard
            if shard.module is not None:
                result = loader.load_into_model(
                    model=shard.module,
                    strict=False,
                    device=self._device,
                )
                logger.info(
                    f"Loaded from source: {config_dict.get('source_type')} "
                    f"params={result.loaded_params} bytes={result.total_bytes}"
                )
                return result

            # No module - return empty result
            return LoadResult()

        except Exception as e:
            logger.error(f"Failed to load from weights source: {e}")
            result = LoadResult()
            result.errors.append(str(e))
            return result

    def Heartbeat(
        self, request: HeartbeatRequest, context: grpc.ServicerContext
    ) -> HeartbeatResponse:
        """Handle heartbeat."""
        del request, context  # unused
        return HeartbeatResponse(ack=True, commands=[])

    def StreamHeartbeat(
        self, request_iterator: Iterator[HeartbeatRequest], context: grpc.ServicerContext
    ) -> Iterator[HeartbeatResponse]:
        """Stream heartbeats."""
        del context  # unused
        for _ in request_iterator:
            yield HeartbeatResponse(ack=True, commands=[])

    # =========================================================================
    # Checkpoint Operations - Worker saves/loads its own shard
    # =========================================================================

    def SaveCheckpointShard(
        self, request: SaveCheckpointShardRequest, context: grpc.ServicerContext
    ) -> SaveCheckpointShardResponse:
        """Save this worker's model and/or optimizer shard to storage.

        Called by coordinator during distributed checkpoint save. Each worker
        saves only its own portion of the model/optimizer state.

        Args:
            request: SaveCheckpointShardRequest with checkpoint config
            context: gRPC context

        Returns:
            SaveCheckpointShardResponse with shard locations
        """
        import hashlib
        import io

        import torch

        del context  # unused
        start = time.time()

        job_id = request.job_id.uuid if request.HasField("job_id") else "default"
        checkpoint_id = request.checkpoint_id
        dest_path = request.destination_path

        logger.info(f"SaveCheckpointShard job={job_id} checkpoint={checkpoint_id} path={dest_path}")

        model_shard_loc = None
        optimizer_shard_loc = None

        try:
            shard = self._model_shards.get(job_id)
            if shard is None:
                return SaveCheckpointShardResponse(
                    version=make_version_header(),
                    success=False,
                    error=Error(
                        code=ErrorCode.ERROR_CODE_NOT_FOUND,
                        message=f"No model shard found for job {job_id}",
                    ),
                )

            # Save model shard
            if request.save_model and shard.module is not None:
                model_state = shard.module.state_dict()
                buffer = io.BytesIO()
                torch.save(model_state, buffer)
                model_bytes = buffer.getvalue()

                # Write to destination
                model_path = f"{dest_path}/model_{self.worker_id}.pt"
                self._write_checkpoint_file(model_path, model_bytes)

                checksum = hashlib.sha256(model_bytes).hexdigest()
                model_shard_loc = ShardLocation(
                    shard_id=shard.metadata.stage_id,
                    path=model_path,
                    size_bytes=len(model_bytes),
                    checksum=f"sha256:{checksum}",
                    stage_id=shard.metadata.stage_id,
                    dp_rank=0,  # TODO: Get from worker position
                )
                logger.info(f"Saved model shard: {model_path} ({len(model_bytes)} bytes)")

            # Save optimizer shard if requested
            if request.save_optimizer:
                opt_state = shard.get_optimizer_state()
                if opt_state:
                    buffer = io.BytesIO()
                    torch.save(opt_state, buffer)
                    opt_bytes = buffer.getvalue()

                    opt_path = f"{dest_path}/optimizer_{self.worker_id}.pt"
                    self._write_checkpoint_file(opt_path, opt_bytes)

                    checksum = hashlib.sha256(opt_bytes).hexdigest()
                    optimizer_shard_loc = ShardLocation(
                        shard_id=shard.metadata.stage_id,
                        path=opt_path,
                        size_bytes=len(opt_bytes),
                        checksum=f"sha256:{checksum}",
                        stage_id=shard.metadata.stage_id,
                        dp_rank=0,
                    )
                    logger.info(f"Saved optimizer shard: {opt_path} ({len(opt_bytes)} bytes)")

            elapsed = time.time() - start
            return SaveCheckpointShardResponse(
                version=make_version_header(),
                success=True,
                model_shard=model_shard_loc,
                optimizer_shard=optimizer_shard_loc,
                save_duration=Duration(seconds=int(elapsed), nanos=int((elapsed % 1) * 1e9)),
            )

        except Exception as e:
            logger.error(f"SaveCheckpointShard failed: {e}")
            return SaveCheckpointShardResponse(
                version=make_version_header(),
                success=False,
                error=Error(code=ErrorCode.ERROR_CODE_INTERNAL, message=str(e)),
            )

    def LoadCheckpointShard(
        self, request: LoadCheckpointShardRequest, context: grpc.ServicerContext
    ) -> LoadCheckpointShardResponse:
        """Load a checkpoint shard into this worker's model/optimizer.

        Called by coordinator during distributed checkpoint load. Each worker
        loads only its own portion of the model/optimizer state.

        Args:
            request: LoadCheckpointShardRequest with shard locations
            context: gRPC context

        Returns:
            LoadCheckpointShardResponse with load status
        """
        import io

        import torch

        del context  # unused
        start = time.time()

        job_id = request.job_id.uuid if request.HasField("job_id") else "default"
        checkpoint_id = request.checkpoint_id
        strict = request.strict

        logger.info(f"LoadCheckpointShard job={job_id} checkpoint={checkpoint_id}")

        missing_keys: list[str] = []
        unexpected_keys: list[str] = []

        try:
            shard = self._model_shards.get(job_id)
            if shard is None:
                return LoadCheckpointShardResponse(
                    version=make_version_header(),
                    success=False,
                    error=Error(
                        code=ErrorCode.ERROR_CODE_NOT_FOUND,
                        message=f"No model shard found for job {job_id}",
                    ),
                )

            # Load model shard
            if request.HasField("model_shard") and shard.module is not None:
                model_path = request.model_shard.path
                model_bytes = self._read_checkpoint_file(model_path)

                buffer = io.BytesIO(model_bytes)
                model_state = torch.load(buffer, weights_only=True)

                result = shard.module.load_state_dict(model_state, strict=strict)
                if hasattr(result, "missing_keys"):
                    missing_keys.extend(result.missing_keys)
                if hasattr(result, "unexpected_keys"):
                    unexpected_keys.extend(result.unexpected_keys)

                logger.info(f"Loaded model shard from {model_path}")

            # Load optimizer shard
            if request.HasField("optimizer_shard"):
                opt_path = request.optimizer_shard.path
                opt_bytes = self._read_checkpoint_file(opt_path)

                buffer = io.BytesIO(opt_bytes)
                opt_state = torch.load(buffer, weights_only=True)

                shard.set_optimizer_state(opt_state)
                logger.info(f"Loaded optimizer shard from {opt_path}")

            elapsed = time.time() - start
            return LoadCheckpointShardResponse(
                version=make_version_header(),
                success=True,
                missing_keys=missing_keys,
                unexpected_keys=unexpected_keys,
                load_duration=Duration(seconds=int(elapsed), nanos=int((elapsed % 1) * 1e9)),
            )

        except Exception as e:
            logger.error(f"LoadCheckpointShard failed: {e}")
            return LoadCheckpointShardResponse(
                version=make_version_header(),
                success=False,
                error=Error(code=ErrorCode.ERROR_CODE_INTERNAL, message=str(e)),
            )

    def PrepareCheckpoint(
        self, request: CheckpointPrepareRequest, context: grpc.ServicerContext
    ) -> CheckpointPrepareResponse:
        """Prepare for a checkpoint operation.

        Called by coordinator to ensure all workers are ready before saving.
        Workers can flush pending gradients, sync buffers, etc.

        Args:
            request: CheckpointPrepareRequest with checkpoint config
            context: gRPC context

        Returns:
            CheckpointPrepareResponse indicating readiness
        """
        del context  # unused

        checkpoint_id = request.checkpoint_id
        step = request.step
        logger.info(f"PrepareCheckpoint id={checkpoint_id} step={step}")

        # In a real implementation, we would:
        # 1. Finish any pending micro-batches
        # 2. Sync any buffered gradients
        # 3. Ensure model state is consistent

        return CheckpointPrepareResponse(version=make_version_header(), ready=True)

    def FinalizeCheckpoint(
        self, request: CheckpointFinalizeRequest, context: grpc.ServicerContext
    ) -> CheckpointFinalizeResponse:
        """Finalize a checkpoint operation.

        Called by coordinator after all shards are saved. Workers can:
        - Commit: rename temp files to final names, clean up
        - Rollback: delete temp files on failure

        Args:
            request: CheckpointFinalizeRequest with commit/rollback flag
            context: gRPC context

        Returns:
            CheckpointFinalizeResponse indicating success
        """
        del context  # unused

        checkpoint_id = request.checkpoint_id
        commit = request.commit

        logger.info(f"FinalizeCheckpoint id={checkpoint_id} commit={commit}")

        # In a real implementation, we would:
        # - If commit: rename temp files to final, update metadata
        # - If rollback: delete temp files, restore previous state

        return CheckpointFinalizeResponse(version=make_version_header(), success=True)

    def _write_checkpoint_file(self, path: str, data: bytes) -> None:
        """Write checkpoint data to a file.

        In a real implementation, this would support cloud storage (S3, GCS).

        Args:
            path: Destination path
            data: Bytes to write
        """
        from pathlib import Path

        # For local paths, create directory and write
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath.write_bytes(data)

    def _read_checkpoint_file(self, path: str) -> bytes:
        """Read checkpoint data from a file.

        In a real implementation, this would support cloud storage (S3, GCS).

        Args:
            path: Source path

        Returns:
            File contents as bytes
        """
        from pathlib import Path

        return Path(path).read_bytes()


class WorkerServer:
    """Worker server with P2P sync support."""

    def __init__(
        self,
        port: int = DEFAULT_PORT,
        p2p_port: int = DEFAULT_P2P_PORT,
        worker_id: str | None = None,
        gpu_type: str = "A100",
        gpu_memory_gb: float = 40.0,
        coordinator_endpoint: str | None = None,
    ) -> None:
        self.port = port
        self.p2p_port = p2p_port
        self.worker_id = worker_id or str(uuid.uuid4())
        self.gpu_type = gpu_type
        self.gpu_memory_gb = gpu_memory_gb
        self.coordinator_endpoint = coordinator_endpoint

        # Shared buffer and logger
        self._buffer = TensorBuffer()
        self._event_logger = SyncEventLogger(self.worker_id)

        # Worker service
        self._service = WorkerServiceImpl(
            self.worker_id,
            gpu_type,
            gpu_memory_gb,
            buffer=self._buffer,
            event_logger=self._event_logger,
        )

        # P2P service
        self._p2p_service = P2PServiceImpl(
            self.worker_id,
            buffer=self._buffer,
            event_logger=self._event_logger,
        )

        # Main gRPC server (worker service)
        self._server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        add_WorkerServiceServicer_to_server(self._service, self._server)
        self._server.add_insecure_port(f"[::]:{port}")

        # P2P gRPC server
        self._p2p_server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
        add_P2PServiceServicer_to_server(self._p2p_service, self._p2p_server)
        self._p2p_server.add_insecure_port(f"[::]:{p2p_port}")

        self._stop_event = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None

    @property
    def service(self) -> WorkerServiceImpl:
        """Get the worker service."""
        return self._service

    @property
    def event_logger(self) -> SyncEventLogger:
        """Get the event logger."""
        return self._event_logger

    def start(self) -> None:
        """Start both servers."""
        self._server.start()
        self._p2p_server.start()
        logger.info(
            f"Worker {self.worker_id} started on port {self.port}, P2P port {self.p2p_port}"
        )

        if self.coordinator_endpoint:
            self._heartbeat_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
            self._heartbeat_thread.start()

    def _heartbeat_loop(self) -> None:
        """Send periodic heartbeats to coordinator."""
        if not self.coordinator_endpoint:
            return

        while not self._stop_event.is_set():
            try:
                self._send_heartbeat()
            except Exception as e:
                logger.warning(f"Heartbeat failed: {e}")
            self._stop_event.wait(10.0)

    def _send_heartbeat(self) -> None:
        """Send heartbeat to coordinator."""
        logger.debug(f"Sending heartbeat to {self.coordinator_endpoint}")

    def wait_for_termination(self) -> None:
        """Wait for shutdown signal."""
        self._stop_event.wait()

    def stop(self, grace: float = 5.0) -> None:
        """Stop both servers."""
        logger.info(f"Stopping worker {self.worker_id}...")
        self._stop_event.set()
        self._server.stop(grace)
        self._p2p_server.stop(grace)


def main() -> None:
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Sandbox Worker Server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port to listen on")
    parser.add_argument("--p2p-port", type=int, default=DEFAULT_P2P_PORT, help="P2P port for sync")
    parser.add_argument("--worker-id", type=str, default=None, help="Worker ID")
    parser.add_argument(
        "--gpu-type", type=str, default=os.getenv("GPU_TYPE", "A100"), help="GPU type"
    )
    parser.add_argument(
        "--gpu-memory",
        type=float,
        default=float(os.getenv("GPU_MEMORY_GB", "40")),
        help="GPU memory GB",
    )
    parser.add_argument(
        "--coordinator",
        type=str,
        default=os.getenv("COORDINATOR_ENDPOINT"),
        help="Coordinator endpoint",
    )
    args = parser.parse_args()

    server = WorkerServer(
        port=args.port,
        p2p_port=args.p2p_port,
        worker_id=args.worker_id or os.getenv("WORKER_ID"),
        gpu_type=args.gpu_type,
        gpu_memory_gb=args.gpu_memory,
        coordinator_endpoint=args.coordinator,
    )

    def handle_signal(signum, frame):
        del signum, frame  # unused
        server.stop()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    server.start()
    logger.info("Worker ready. Press Ctrl+C to stop.")
    server.wait_for_termination()
    logger.info("Worker stopped.")


if __name__ == "__main__":
    main()
