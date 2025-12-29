"""ComputeService implementation for nodes."""

from __future__ import annotations

import hashlib
import io
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from distensor.comm import make_version_header
from distensor.comm.grpc_client import ClientConfig, ClientManager
from distensor.node.config import DPSyncConfig, OptimizerSpec, ShardMetadata
from distensor.node.shard import ModelShard, deserialize_tensor, serialize_tensor
from distensor.proto import Duration, Error, ErrorCode, TensorMetadata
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
from distensor.proto.services_pb2_grpc import WorkerServiceServicer
from distensor.proto.sync_pb2 import (
    GetSyncEventsRequest,
    GetSyncEventsResponse,
)
from distensor.proto.worker_pb2 import (
    BackwardMicrobatch,
    CommandResult,
    ForwardMicrobatch,
    HeartbeatRequest,
    HeartbeatResponse,
    LoadShardRequest,
    LoadShardResponse,
    OptimizerStepCommand,
    PipelineCommand,
    SyncGradients,
)
from distensor.sync.groups import TPGroup, WorkerPosition
from distensor.sync.tp_sync import TPSyncExecutor
from distensor.training.loss import LossConfig

if TYPE_CHECKING:
    from collections.abc import Iterator

    import grpc

    from distensor.node.server import TensorBuffer
    from distensor.node.services.p2p import SyncEventLogger

logger = logging.getLogger(__name__)


class ComputeServiceImpl(WorkerServiceServicer):
    """gRPC service for compute operations on a node.

    Handles:
    - Model shard loading
    - Forward/backward pass execution
    - Gradient synchronization
    - Checkpoint operations
    """

    def __init__(
        self,
        node_id: str,
        buffer: TensorBuffer,
        shards: dict[str, ModelShard],
        device: str = "cpu",
        event_logger: SyncEventLogger | None = None,
    ) -> None:
        """Initialize compute service.

        Args:
            node_id: Unique identifier for this node.
            buffer: Tensor buffer for P2P communication.
            shards: Shared dict of model shards.
            device: Compute device string.
            event_logger: Shared sync event logger for observability.
        """
        self._node_id = node_id
        self._buffer = buffer
        self._shards = shards
        self._device = device
        self._event_logger = event_logger

        # Labels for loss computation (set externally)
        self._current_labels: dict[int, torch.Tensor] = {}

        # Training metrics
        self._last_loss: float | None = None
        self._last_grad_norms: dict[str, float] = {}

    def set_labels(self, micro_batch_id: int, labels: torch.Tensor) -> None:
        """Set labels for a micro-batch.

        Args:
            micro_batch_id: Micro-batch ID.
            labels: Label tensor.
        """
        self._current_labels[micro_batch_id] = labels

    def get_last_loss(self) -> float | None:
        """Get the loss from the last forward pass."""
        return self._last_loss

    def get_last_grad_norms(self) -> dict[str, float]:
        """Get gradient norms from the last backward pass."""
        return self._last_grad_norms.copy()

    def LoadModelShard(
        self,
        request: LoadShardRequest,
        context: grpc.ServicerContext,
    ) -> LoadShardResponse:
        """Load a model shard onto this node.

        If optimizer_config is provided, creates a local optimizer for this shard.
        If dp_degree > 1, configures DP gradient sync.
        """
        del context
        start = time.time()

        job_id = request.job_id.uuid
        stage_id = request.stage_id

        try:
            metadata = ShardMetadata(
                job_id=job_id,
                stage_id=stage_id,
                layer_names=list(request.layer_names),
                is_first_stage=getattr(request, "is_first_stage", False),
                is_last_stage=getattr(request, "is_last_stage", False),
            )

            # Parse optimizer config if provided
            optimizer_spec = None
            if request.HasField("optimizer_config"):
                optimizer_spec = OptimizerSpec.from_proto(request.optimizer_config)
                logger.info(
                    f"Optimizer config: {optimizer_spec.optimizer_type} "
                    f"lr={optimizer_spec.learning_rate}"
                )

            # Parse DP sync config
            dp_peer_endpoints: dict[int, str] = {}
            if request.HasField("dp_sync_config") and request.dp_sync_config.enabled:
                dp_cfg = request.dp_sync_config
                for dp_rank_str, endpoint in dp_cfg.peer_endpoints.items():
                    dp_rank_key = int(dp_rank_str) if isinstance(dp_rank_str, str) else dp_rank_str
                    dp_peer_endpoints[dp_rank_key] = endpoint

            dp_sync_config = DPSyncConfig(
                dp_rank=request.dp_rank,
                dp_degree=request.dp_degree if request.dp_degree > 0 else 1,
                peer_endpoints=dp_peer_endpoints,
            )
            if dp_sync_config.requires_sync:
                logger.info(
                    f"DP sync enabled: rank={dp_sync_config.dp_rank}/{dp_sync_config.dp_degree}, "
                    f"peers={list(dp_peer_endpoints.keys())}"
                )

            # Parse TP sync config and create executor if enabled
            tp_executor = None
            sync_patterns: list[str] = []
            allgather_patterns: list[str] = []
            if request.HasField("tp_sync_config") and request.tp_sync_config.enabled:
                tp_config = request.tp_sync_config
                sync_patterns = list(tp_config.sync_point_patterns)
                allgather_patterns = list(tp_config.allgather_point_patterns)

                # Create P2P managers for TP peers
                p2p_managers: dict[int, ClientManager] = {}
                for tp_rank_str, endpoint in tp_config.peer_endpoints.items():
                    tp_rank = int(tp_rank_str) if isinstance(tp_rank_str, str) else tp_rank_str
                    try:
                        mgr = ClientManager(ClientConfig(endpoint=endpoint, insecure=True))
                        p2p_managers[tp_rank] = mgr
                    except Exception as e:
                        logger.warning(f"Failed to connect to TP peer {tp_rank} at {endpoint}: {e}")

                # Build TP group
                workers = [
                    WorkerPosition(
                        worker_id=self._node_id,
                        tp_rank=tp_config.tp_rank,
                        dp_rank=tp_config.dp_rank,
                        pp_stage=tp_config.pp_stage,
                    )
                ]
                for tp_rank in p2p_managers:
                    workers.append(
                        WorkerPosition(
                            worker_id=f"tp_{tp_rank}",
                            tp_rank=tp_rank,
                            dp_rank=tp_config.dp_rank,
                            pp_stage=tp_config.pp_stage,
                        )
                    )
                tp_group = TPGroup(
                    dp_rank=tp_config.dp_rank,
                    pp_stage=tp_config.pp_stage,
                    workers=tuple(workers),
                )

                tp_executor = TPSyncExecutor(
                    tp_group=tp_group,
                    p2p_managers=p2p_managers,
                    my_rank=tp_config.tp_rank,
                    tensor_buffer=self._buffer,
                )
                logger.info(
                    f"TP sync enabled: rank={tp_config.tp_rank}/{tp_config.tp_degree}, "
                    f"peers={list(p2p_managers.keys())}, allreduce={sync_patterns}, "
                    f"allgather={allgather_patterns}"
                )

            shard = ModelShard(
                metadata=metadata,
                device=self._device,
                optimizer_spec=optimizer_spec,
                dp_sync_config=dp_sync_config,
                tp_executor=tp_executor,
                sync_point_patterns=sync_patterns,
                allgather_point_patterns=allgather_patterns,
            )

            if request.model_state:
                shard.load_from_bytes(request.model_state)

            self._shards[job_id] = shard

            elapsed = time.time() - start
            has_optimizer = "with optimizer" if shard.has_optimizer else "no optimizer"
            logger.info(
                f"Loaded shard job={job_id} stage={stage_id} "
                f"params={shard.metadata.param_count} ({has_optimizer})"
            )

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

            return LoadShardResponse(
                success=True,
                memory_used_bytes=shard.metadata.param_bytes,
                load_time=Duration(
                    seconds=int(elapsed),
                    nanos=int((elapsed % 1) * 1e9),
                ),
                loaded_params=loaded_params,
            )

        except Exception as e:
            logger.error(f"Failed to load shard: {e}")
            return LoadShardResponse(
                success=False,
                error_message=str(e),
            )

    def ExecuteCommand(
        self,
        request_iterator: Iterator[PipelineCommand],
        context: grpc.ServicerContext,
    ) -> Iterator[CommandResult]:
        """Execute pipeline commands."""
        del context

        for cmd in request_iterator:
            start = time.time()
            result = self._process_command(cmd)
            elapsed = time.time() - start

            # Extract loss and grad_norm from result
            loss = result.get("loss")
            grad_norm = result.get("grad_norm", 0.0)

            # Compute total grad norm if we have individual norms
            grad_norms = result.get("grad_norms", {})
            if grad_norms and not grad_norm:
                grad_norm = sum(n**2 for n in grad_norms.values()) ** 0.5

            yield CommandResult(
                success=result.get("success", True),
                output_data=result.get("output_data", b""),
                output_metadata=result.get("output_metadata"),
                execution_time=Duration(
                    seconds=0,
                    nanos=int(elapsed * 1e9),
                ),
                loss=loss if loss is not None else 0.0,
                grad_norm=grad_norm,
            )

    def _process_command(self, cmd: PipelineCommand) -> dict[str, Any]:
        """Process a single pipeline command."""
        if cmd.HasField("forward"):
            return self._process_forward(cmd.forward)
        elif cmd.HasField("backward"):
            return self._process_backward(cmd.backward)
        elif cmd.HasField("sync"):
            return self._process_sync(cmd.sync)
        elif cmd.HasField("optimizer_step"):
            return self._process_optimizer_step(cmd.optimizer_step)
        elif cmd.HasField("load") or cmd.HasField("save"):
            return {"success": True}
        return {"success": True}

    def _process_forward(self, fwd: ForwardMicrobatch) -> dict[str, Any]:
        """Process forward microbatch.

        Labels can come from two sources:
        1. The proto message (fwd.labels) - preferred, sent inline with forward
        2. Pre-set via set_labels() - legacy path for separate label streaming
        """
        job_id = fwd.job_id.uuid if fwd.HasField("job_id") else "default"
        shard = self._shards.get(job_id)

        if shard is None or shard.module is None:
            # Pass through mode
            return {"success": True, "output_data": fwd.activations}

        if not fwd.activations:
            return {"success": False, "error": "No input activations"}

        input_tensor = deserialize_tensor(fwd.activations, self._device)

        # Get labels - prefer proto message, fall back to pre-set labels
        labels = None
        if fwd.labels:
            # Labels sent inline in the proto message
            labels = deserialize_tensor(fwd.labels, self._device)
            logger.debug(
                f"[FORWARD] stage={fwd.target_stage} using labels from proto, "
                f"shape={list(labels.shape)}"
            )
        else:
            # Fall back to pre-set labels (legacy path)
            labels = self._current_labels.pop(fwd.micro_batch_id, None)
            if labels is not None:
                logger.debug(
                    f"[FORWARD] stage={fwd.target_stage} using pre-set labels, "
                    f"shape={list(labels.shape)}"
                )

        # Extract loss config from proto if present
        loss_config = None
        if fwd.HasField("loss_config") and fwd.loss_config.loss_type:
            import json

            proto_cfg = fwd.loss_config

            # Deserialize custom_params from JSON if present
            custom_params = None
            if proto_cfg.custom_params_json:
                try:
                    custom_params = json.loads(proto_cfg.custom_params_json)
                except json.JSONDecodeError:
                    logger.warning(
                        f"Failed to parse custom_params_json: {proto_cfg.custom_params_json}"
                    )

            loss_config = LossConfig(
                loss_type=proto_cfg.loss_type or "cross_entropy",
                label_smoothing=proto_cfg.label_smoothing,
                reduction=proto_cfg.reduction or "mean",
                class_weights=list(proto_cfg.class_weights) if proto_cfg.class_weights else None,
                ignore_index=proto_cfg.ignore_index,
                custom_params=custom_params,
            )
            logger.debug(f"[FORWARD] using loss_config: {loss_config.loss_type}")

        result = shard.forward(
            input_tensor=input_tensor,
            labels=labels,
            micro_batch_id=fwd.micro_batch_id,
            loss_config=loss_config,
        )

        # Store loss if computed
        if result.loss is not None:
            self._last_loss = result.loss
            logger.info(f"[FORWARD] stage={fwd.target_stage} loss={result.loss:.4f}")
        else:
            logger.info(
                f"[FORWARD] stage={fwd.target_stage} output_shape={list(result.output.shape)}"
            )

        return {
            "success": True,
            "output_data": serialize_tensor(result.output),
            "loss": result.loss,
        }

    def _process_backward(self, bwd: BackwardMicrobatch) -> dict[str, Any]:
        """Process backward microbatch."""
        job_id = bwd.job_id.uuid if bwd.HasField("job_id") else "default"
        shard = self._shards.get(job_id)

        if shard is None or shard.module is None:
            return {"success": True, "output_data": bwd.gradients}

        grad_output = None
        if bwd.gradients:
            grad_output = deserialize_tensor(bwd.gradients, self._device)

        result = shard.backward(
            grad_output=grad_output,
            micro_batch_id=bwd.micro_batch_id,
        )

        # Store gradient norms
        self._last_grad_norms = result.grad_norms

        # Compute total gradient norm
        total_grad_norm = 0.0
        if result.grad_norms:
            total_grad_norm = sum(n**2 for n in result.grad_norms.values()) ** 0.5

        output_data = b""
        if result.grad_input is not None:
            output_data = serialize_tensor(result.grad_input)

        logger.info(
            f"[BACKWARD] stage={bwd.target_stage} grad_norms={len(result.grad_norms)} params, "
            f"total_norm={total_grad_norm:.4f}"
        )

        return {
            "success": True,
            "output_data": output_data,
            "grad_norms": result.grad_norms,
            "grad_norm": total_grad_norm,
        }

    def _process_sync(self, sync: SyncGradients) -> dict[str, Any]:
        """Process gradient sync.

        For DP sync, scales gradients and logs a DP_ALLREDUCE event.
        In a full implementation, this would trigger actual AllReduce across DP replicas.
        Currently simulates the sync by scaling gradients locally.
        """
        from distensor.proto import SyncEventType, SyncPhase

        start_time = time.time()
        job_id = sync.job_id.uuid if sync.HasField("job_id") else "default"
        sync_id = sync.sync_id if sync.sync_id else f"dp_sync_{job_id}"
        shard = self._shards.get(job_id)

        total_grad_bytes = 0
        grad_norm = 0.0
        dp_degree = 1
        dp_peers: list[str] = []

        if shard is not None and shard.module is not None:
            gradients = shard.get_gradients()
            for grad in gradients.values():
                total_grad_bytes += grad.numel() * grad.element_size()
                grad_norm += grad.norm().pow(2).item()
            grad_norm = grad_norm**0.5

            # Scale gradients by DP degree if DP sync is enabled
            if shard._dp_sync_config.requires_sync:
                dp_degree = shard._dp_sync_config.dp_degree
                dp_peers = list(shard._dp_sync_config.peer_endpoints.values())
                shard.scale_gradients(1.0 / dp_degree)
                logger.debug(f"[SYNC] Scaled gradients by 1/{dp_degree}")

        elapsed_ms = (time.time() - start_time) * 1000

        # Log sync event for observability
        if self._event_logger is not None and dp_degree > 1:
            participants = [self._node_id, *dp_peers]
            self._event_logger.log_event(
                event_type=SyncEventType.SYNC_EVENT_TYPE_DP_ALLREDUCE,
                tensor_size_bytes=total_grad_bytes,
                duration_ms=elapsed_ms,
                participants=participants,
                sync_id=sync_id,
                phase=SyncPhase.SYNC_PHASE_BACKWARD,
            )

        return {
            "success": True,
            "grad_bytes": total_grad_bytes,
            "grad_norm": grad_norm,
        }

    def _process_optimizer_step(self, opt_cmd: OptimizerStepCommand) -> dict[str, Any]:
        """Process optimizer step command.

        Applies parameter updates using the shard's local optimizer.
        Should be called AFTER gradient sync for DP correctness.

        Args:
            opt_cmd: OptimizerStepCommand with job_id, step, and clip settings.

        Returns:
            Dict with success, grad_norm, and learning_rate.
        """
        job_id = opt_cmd.job_id.uuid if opt_cmd.HasField("job_id") else "default"
        shard = self._shards.get(job_id)

        if shard is None:
            return {"success": False, "error": f"No shard found for job {job_id}"}

        if not shard.has_optimizer:
            return {
                "success": False,
                "error": "No optimizer configured for this shard. "
                "Send optimizer_config with LoadShardRequest.",
            }

        try:
            # Apply optimizer step
            result = shard.optimizer_step(
                grad_clip_norm=opt_cmd.gradient_clip_norm
                if opt_cmd.gradient_clip_norm > 0
                else None,
                zero_grad_after=opt_cmd.zero_grad_after,
            )

            logger.info(
                f"[OPTIMIZER_STEP] job={job_id} step={opt_cmd.step} "
                f"grad_norm={result.grad_norm_before_clip:.4f} lr={result.learning_rate:.2e}"
            )

            return {
                "success": True,
                "grad_norm": result.grad_norm_before_clip,
                "grad_norm_after_clip": result.grad_norm_after_clip,
                "learning_rate": result.learning_rate,
                "step_count": result.step_count,
            }

        except Exception as e:
            logger.error(f"Optimizer step failed: {e}")
            return {"success": False, "error": str(e)}

    def Heartbeat(
        self,
        request: HeartbeatRequest,
        context: grpc.ServicerContext,
    ) -> HeartbeatResponse:
        """Handle heartbeat."""
        del request, context
        return HeartbeatResponse(ack=True, commands=[])

    def StreamHeartbeat(
        self,
        request_iterator: Iterator[HeartbeatRequest],
        context: grpc.ServicerContext,
    ) -> Iterator[HeartbeatResponse]:
        """Stream heartbeats."""
        del context
        for _ in request_iterator:
            yield HeartbeatResponse(ack=True, commands=[])

    # =========================================================================
    # Checkpoint Operations
    # =========================================================================

    def SaveCheckpointShard(
        self,
        request: SaveCheckpointShardRequest,
        context: grpc.ServicerContext,
    ) -> SaveCheckpointShardResponse:
        """Save this node's model and/or optimizer shard to storage."""
        del context
        start = time.time()

        job_id = request.job_id.uuid if request.HasField("job_id") else "default"
        checkpoint_id = request.checkpoint_id
        dest_path = request.destination_path

        logger.info(f"SaveCheckpointShard job={job_id} checkpoint={checkpoint_id} path={dest_path}")

        model_shard_loc = None
        optimizer_shard_loc = None

        try:
            shard = self._shards.get(job_id)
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

                model_path = f"{dest_path}/model_{self._node_id}.pt"
                self._write_checkpoint_file(model_path, model_bytes)

                checksum = hashlib.sha256(model_bytes).hexdigest()
                model_shard_loc = ShardLocation(
                    shard_id=shard.metadata.stage_id,
                    path=model_path,
                    size_bytes=len(model_bytes),
                    checksum=f"sha256:{checksum}",
                    stage_id=shard.metadata.stage_id,
                    dp_rank=0,
                )
                logger.info(f"Saved model shard: {model_path} ({len(model_bytes)} bytes)")

            # Save optimizer shard if requested
            if request.save_optimizer:
                opt_state = shard.get_optimizer_state()
                if opt_state:
                    buffer = io.BytesIO()
                    torch.save(opt_state, buffer)
                    opt_bytes = buffer.getvalue()

                    opt_path = f"{dest_path}/optimizer_{self._node_id}.pt"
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
        self,
        request: LoadCheckpointShardRequest,
        context: grpc.ServicerContext,
    ) -> LoadCheckpointShardResponse:
        """Load a checkpoint shard into this node's model/optimizer."""
        del context
        start = time.time()

        job_id = request.job_id.uuid if request.HasField("job_id") else "default"
        checkpoint_id = request.checkpoint_id
        strict = request.strict

        logger.info(f"LoadCheckpointShard job={job_id} checkpoint={checkpoint_id}")

        missing_keys: list[str] = []
        unexpected_keys: list[str] = []

        try:
            shard = self._shards.get(job_id)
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
        self,
        request: CheckpointPrepareRequest,
        context: grpc.ServicerContext,
    ) -> CheckpointPrepareResponse:
        """Prepare for a checkpoint operation."""
        del context

        checkpoint_id = request.checkpoint_id
        step = request.step
        logger.info(f"PrepareCheckpoint id={checkpoint_id} step={step}")

        return CheckpointPrepareResponse(version=make_version_header(), ready=True)

    def FinalizeCheckpoint(
        self,
        request: CheckpointFinalizeRequest,
        context: grpc.ServicerContext,
    ) -> CheckpointFinalizeResponse:
        """Finalize a checkpoint operation."""
        del context

        checkpoint_id = request.checkpoint_id
        commit = request.commit

        logger.info(f"FinalizeCheckpoint id={checkpoint_id} commit={commit}")

        return CheckpointFinalizeResponse(version=make_version_header(), success=True)

    def _write_checkpoint_file(self, path: str, data: bytes) -> None:
        """Write checkpoint data to a file."""
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath.write_bytes(data)

    def _read_checkpoint_file(self, path: str) -> bytes:
        """Read checkpoint data from a file."""
        return Path(path).read_bytes()

    # =========================================================================
    # Observability Operations
    # =========================================================================

    def GetSyncEvents(
        self,
        request: GetSyncEventsRequest,
        context: grpc.ServicerContext,
    ) -> GetSyncEventsResponse:
        """Get sync events from this worker for observability.

        Returns events recorded by the SyncEventLogger during P2P transfers.

        Args:
            request: GetSyncEventsRequest with optional limit.
            context: gRPC context.

        Returns:
            GetSyncEventsResponse with list of SyncEvent protos.
        """
        del context

        limit = request.limit if request.limit > 0 else 100

        if self._event_logger is None:
            logger.debug("GetSyncEvents called but no event_logger configured")
            return GetSyncEventsResponse(
                version=make_version_header(),
                events=[],
            )

        # Extract since timestamp if provided
        since: float | None = None
        if request.since and request.since.seconds > 0:
            since = request.since.seconds + request.since.nanos / 1e9

        events = self._event_logger.get_events(limit=limit, since=since)
        logger.info(f"GetSyncEvents returning {len(events)} events")

        return GetSyncEventsResponse(
            version=make_version_header(),
            events=events,
        )
