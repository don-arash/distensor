"""ComputeService implementation for nodes."""

from __future__ import annotations

import contextlib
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
from distensor.proto import (
    Duration,
    Error,
    ErrorCode,
    LinkMeasurement,
    MeasureP2PLinksRequest,
    MeasureP2PLinksResponse,
    ProbeRequest,
    TensorMetadata,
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
from distensor.proto.services_pb2_grpc import WorkerServiceServicer
from distensor.proto.sync_pb2 import (
    GetSyncEventsRequest,
    GetSyncEventsResponse,
)
from distensor.proto.training_pb2 import MemoryInfo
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
    WorkerDiagnosticsRequest,
    WorkerDiagnosticsResponse,
)
from distensor.sync.groups import PPStage, TPGroup, WorkerPosition
from distensor.sync.pp_transfer import PPTransferExecutor
from distensor.sync.tp_sync import TPSyncExecutor
from distensor.training.loss import LossConfig

if TYPE_CHECKING:
    from collections.abc import Iterator

    import grpc

    from distensor.node.compute.base import ComputeBackend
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
        backend: ComputeBackend | None = None,
    ) -> None:
        """Initialize compute service.

        Args:
            node_id: Unique identifier for this node.
            buffer: Tensor buffer for P2P communication.
            shards: Shared dict of model shards.
            device: Compute device string.
            event_logger: Shared sync event logger for observability.
            backend: Concrete compute backend. Required for ``GetDiagnostics``;
                legacy tests that never call diagnostics may omit it.
        """
        self._node_id = node_id
        self._buffer = buffer
        self._shards = shards
        self._device = device
        self._event_logger = event_logger
        self._backend = backend

        # Labels for loss computation (set externally)
        self._current_labels: dict[int, torch.Tensor] = {}

        # Training metrics
        self._last_loss: float | None = None
        self._last_grad_norms: dict[str, float] = {}

        # Peer connections cached per job/group for cleanup on shutdown
        self._dp_peer_managers: dict[tuple[str, int, int], dict[int, ClientManager]] = {}
        self._tp_peer_managers: dict[str, dict[int, ClientManager]] = {}
        self._pp_peer_managers: dict[str, dict[str, ClientManager]] = {}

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

    def shutdown(self) -> None:
        """Close all cached ClientManager connections."""
        for managers in self._dp_peer_managers.values():
            for mgr in managers.values():
                with contextlib.suppress(Exception):
                    mgr.close()
        self._dp_peer_managers.clear()

        for managers in self._tp_peer_managers.values():
            for mgr in managers.values():
                with contextlib.suppress(Exception):
                    mgr.close()
        self._tp_peer_managers.clear()

        for managers in self._pp_peer_managers.values():
            for mgr in managers.values():
                with contextlib.suppress(Exception):
                    mgr.close()
        self._pp_peer_managers.clear()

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
            # Guardrail: a single worker process is expected to host exactly one PP stage per job.
            # If a caller attempts to load a different stage into the same worker/job_id, refuse
            # to overwrite silently (this commonly presents as "wrong shard on node").
            existing = self._shards.get(job_id)
            if existing is not None and existing.metadata.stage_id != stage_id:
                msg = (
                    f"Shard already loaded for job={job_id} on this worker "
                    f"(stage_id={existing.metadata.stage_id}). Refusing to load a different "
                    f"stage_id={stage_id} into the same worker. Start a separate node process "
                    "with a unique node_id for each pipeline stage."
                )
                logger.error("[LOAD_SHARD] %s", msg)
                return LoadShardResponse(success=False, error_message=msg)

            logger.info(
                "[LOAD_SHARD] job=%s stage_id=%d pos=(dp=%d/%d,tp=%d/%d,pp_stage=%d) first=%s last=%s layers=%d",
                job_id,
                stage_id,
                request.dp_rank,
                request.dp_degree if request.dp_degree > 0 else 1,
                request.tp_rank,
                request.tp_degree if request.tp_degree > 0 else 1,
                request.stage_id,
                bool(getattr(request, "is_first_stage", False)),
                bool(getattr(request, "is_last_stage", False)),
                len(request.layer_names),
            )
            metadata = ShardMetadata(
                job_id=job_id,
                stage_id=stage_id,
                dp_rank=request.dp_rank,
                tp_rank=request.tp_rank,
                pp_stage=stage_id,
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
            dp_allreduce_algo = "ring"
            dp_opt_strategy = "dp"
            if request.HasField("dp_sync_config") and request.dp_sync_config.enabled:
                dp_cfg = request.dp_sync_config
                for dp_rank_str, endpoint in dp_cfg.peer_endpoints.items():
                    dp_rank_key = int(dp_rank_str) if isinstance(dp_rank_str, str) else dp_rank_str
                    dp_peer_endpoints[dp_rank_key] = endpoint
                dp_allreduce_algo = dp_cfg.allreduce_algorithm or "ring"
                dp_opt_strategy = dp_cfg.optimizer_strategy or "dp"

            dp_sync_config = DPSyncConfig(
                dp_rank=request.dp_rank,
                dp_degree=request.dp_degree if request.dp_degree > 0 else 1,
                peer_endpoints=dp_peer_endpoints,
                allreduce_algorithm=dp_allreduce_algo,
                optimizer_strategy=dp_opt_strategy,
            )
            if dp_sync_config.requires_sync:
                logger.info(
                    f"DP sync enabled: rank={dp_sync_config.dp_rank}/{dp_sync_config.dp_degree}, "
                    f"peers={list(dp_peer_endpoints.keys())}, algo={dp_allreduce_algo}, "
                    f"strategy={dp_opt_strategy}"
                )
                logger.info("DP peer endpoints: %s", dict(sorted(dp_peer_endpoints.items())))

            # Parse TP sync config and create executor if enabled
            tp_executor = None
            if request.HasField("tp_sync_config") and request.tp_sync_config.enabled:
                tp_config = request.tp_sync_config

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
                    f"peers={list(p2p_managers.keys())}"
                )
                logger.info("TP peer endpoints: %s", dict(sorted(tp_config.peer_endpoints.items())))
                if p2p_managers:
                    self._tp_peer_managers[job_id] = p2p_managers

            # Parse PP sync config and create executor if enabled
            pp_executor = None
            if request.HasField("pp_sync_config") and request.pp_sync_config.enabled:
                pp_cfg = request.pp_sync_config

                pp_p2p_managers: dict[str, ClientManager] = {}
                if pp_cfg.prev_stage_endpoint:
                    try:
                        pp_p2p_managers["prev"] = ClientManager(
                            ClientConfig(endpoint=pp_cfg.prev_stage_endpoint, insecure=True)
                        )
                    except Exception as e:
                        logger.warning(
                            f"Failed to connect to prev stage endpoint {pp_cfg.prev_stage_endpoint}: {e}"
                        )
                if pp_cfg.next_stage_endpoint:
                    try:
                        pp_p2p_managers["next"] = ClientManager(
                            ClientConfig(endpoint=pp_cfg.next_stage_endpoint, insecure=True)
                        )
                    except Exception as e:
                        logger.warning(
                            f"Failed to connect to next stage endpoint {pp_cfg.next_stage_endpoint}: {e}"
                        )

                pp_stage = PPStage(
                    stage_id=int(pp_cfg.pp_stage),
                    dp_rank=int(pp_cfg.dp_rank),
                    workers=(
                        WorkerPosition(
                            worker_id=self._node_id,
                            dp_rank=int(pp_cfg.dp_rank),
                            tp_rank=int(pp_cfg.tp_rank),
                            pp_stage=int(pp_cfg.pp_stage),
                        ),
                    ),
                    prev_stage=int(pp_cfg.pp_stage) - 1 if int(pp_cfg.pp_stage) > 0 else None,
                    next_stage=int(pp_cfg.pp_stage) + 1
                    if int(pp_cfg.pp_stage) < int(pp_cfg.pp_degree) - 1
                    else None,
                )

                # Only enable distributed PP when we have at least one neighbor manager.
                pp_executor = PPTransferExecutor(
                    stage=pp_stage,
                    topology=None,
                    p2p_managers=pp_p2p_managers if pp_p2p_managers else None,
                    tensor_buffer=self._buffer,
                )
                if pp_p2p_managers:
                    self._pp_peer_managers[job_id] = pp_p2p_managers
                logger.info(
                    "PP sync enabled: stage=%d/%d prev=%s next=%s",
                    int(pp_cfg.pp_stage),
                    int(pp_cfg.pp_degree),
                    bool(pp_cfg.prev_stage_endpoint),
                    bool(pp_cfg.next_stage_endpoint),
                )

            shard = ModelShard(
                metadata=metadata,
                device=self._device,
                optimizer_spec=optimizer_spec,
                dp_sync_config=dp_sync_config,
                tp_executor=tp_executor,
                pp_executor=pp_executor,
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

        Inputs can come from two sources:
        1. fwd.named_inputs (Phase 2) - dict of named tensors, takes precedence
        2. fwd.activations - single tensor (legacy/default path)

        Labels can come from two sources:
        1. The proto message (fwd.labels) - preferred, sent inline with forward
        2. Pre-set via set_labels() - legacy path for separate label streaming
        """
        job_id = fwd.job_id.uuid if fwd.HasField("job_id") else "default"
        shard = self._shards.get(job_id)

        if shard is not None and shard.metadata.stage_id != fwd.target_stage:
            return {
                "success": False,
                "error": (
                    "Shard stage mismatch. "
                    f"loaded_stage_id={shard.metadata.stage_id} "
                    f"requested_target_stage={fwd.target_stage} "
                    f"job_id={job_id}"
                ),
            }

        if shard is None or shard.module is None:
            # Pass through mode
            return {"success": True, "output_data": fwd.activations}

        # Determine input: prefer named_inputs (Phase 2), fall back to activations
        input_data: torch.Tensor | dict[str, torch.Tensor]
        if fwd.named_inputs:
            # Phase 2: dict input transport
            input_data = {}
            for key, tensor_bytes in fwd.named_inputs.items():
                input_data[key] = deserialize_tensor(tensor_bytes, self._device)
            logger.debug(
                f"[FORWARD] stage={fwd.target_stage} using named_inputs: {list(input_data.keys())}"
            )
        elif fwd.activations:
            # Legacy: single tensor input
            input_data = deserialize_tensor(fwd.activations, self._device)
        elif shard.pp_executor is not None and not shard.metadata.is_first_stage:
            # PP distributed mode: activation arrives via P2P from previous stage.
            act = shard.pp_executor.recv_activation(
                micro_batch_id=fwd.micro_batch_id,
                tp_rank=int(getattr(shard.metadata, "tp_rank", 0)),
            )
            if act is None:
                return {"success": False, "error": "No activation received from previous stage"}
            input_data = act.to(self._device)
        else:
            return {"success": False, "error": "No input activations or named_inputs"}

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

        # ZeRO-3: Materialize full params before forward if not already done
        if shard.is_zero3 and not shard._zero3_materialized:
            self._zero3_materialize_for_shard(shard, job_id, fwd.micro_batch_id)

        result = shard.forward(
            input_tensor=input_data,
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

    def _zero3_materialize_for_shard(
        self,
        shard: ModelShard,
        job_id: str,
        micro_batch_id: int,
    ) -> None:
        """Materialize ZeRO-3 params via DP AllGather.

        Sets up P2P managers if needed and calls the shard's materialize method.

        Args:
            shard: The model shard.
            job_id: Job identifier.
            micro_batch_id: Micro-batch ID for sync_id generation.
        """
        if not shard._dp_sync_config.requires_sync:
            return

        dp_degree = shard._dp_sync_config.dp_degree
        my_rank = shard._dp_sync_config.dp_rank

        if dp_degree <= 1:
            return

        # Build or reuse P2P managers for DP peers
        group_key = (job_id, shard.metadata.pp_stage, shard.metadata.tp_rank)
        managers = self._dp_peer_managers.get(group_key)
        if managers is None:
            managers = {}
            for peer_rank, endpoint in shard._dp_sync_config.peer_endpoints.items():
                managers[peer_rank] = ClientManager(ClientConfig(endpoint=endpoint, insecure=True))
            self._dp_peer_managers[group_key] = managers

        def send_chunk(target_rank: int, chunk_sync_id: str, payload: bytes, step: int) -> None:
            del step  # unused for ZeRO-3 materialize
            mgr = managers.get(target_rank)
            if mgr is None:
                raise RuntimeError(f"Missing DP p2p manager for dp_rank={target_rank}")
            from distensor.comm import P2PTensorTransfer, TransferType, make_version_header

            req = P2PTensorTransfer(
                version=make_version_header(),
                sync_id=chunk_sync_id,
                source_worker=str(my_rank),
                target_worker=str(target_rank),
                tensor_data=payload,
                transfer_type=TransferType.TRANSFER_TYPE_ALLREDUCE,
                micro_batch_id=micro_batch_id,
            )
            ack = mgr.p2p.transfer_tensor(req)
            if not ack.success:
                raise RuntimeError(f"ZeRO-3 materialize send failed: sync_id={chunk_sync_id}")

        def recv_chunk(chunk_sync_id: str, timeout_seconds: float) -> bytes | None:
            return self._buffer.get_allreduce_chunk(chunk_sync_id, timeout=timeout_seconds)

        sync_id = f"zero3_mat_{job_id}_mb{micro_batch_id}"
        shard.zero3_materialize(
            send_chunk=send_chunk,
            recv_chunk=recv_chunk,
            sync_id=sync_id,
            timeout_seconds=30.0,
        )

        logger.debug(f"[FORWARD] ZeRO-3 params materialized for job={job_id} mb={micro_batch_id}")

    def _process_backward(self, bwd: BackwardMicrobatch) -> dict[str, Any]:
        """Process backward microbatch."""
        job_id = bwd.job_id.uuid if bwd.HasField("job_id") else "default"
        shard = self._shards.get(job_id)

        if shard is not None and shard.metadata.stage_id != bwd.target_stage:
            return {
                "success": False,
                "error": (
                    "Shard stage mismatch. "
                    f"loaded_stage_id={shard.metadata.stage_id} "
                    f"requested_target_stage={bwd.target_stage} "
                    f"job_id={job_id}"
                ),
            }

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

        For DP sync, performs a true AllReduce (SUM or MEAN) across DP replicas
        for this shard's DP group (same tp_rank and pp_stage, varying dp_rank).

        For ZeRO-2/3, this will use ReduceScatter instead of AllReduce (not yet implemented).
        """
        from distensor.primitives import ReduceOp
        from distensor.proto import ReductionOp as ProtoReductionOp
        from distensor.proto import SyncEventType, SyncPhase
        from distensor.sync.ring_allreduce import ring_allreduce

        start_time = time.time()
        job_id = sync.job_id.uuid if sync.HasField("job_id") else "default"
        sync_id = sync.sync_id if sync.sync_id else f"dp_sync_{job_id}"
        shard = self._shards.get(job_id)

        # Parse algorithm config from sync command (defaults to shard config if unset)
        allreduce_algo = sync.allreduce_algorithm or "ring"
        opt_strategy = sync.optimizer_strategy or "dp"

        # Log sync algorithm selection
        logger.debug(
            f"[SYNC] job={job_id} sync_id={sync_id} algo={allreduce_algo} strategy={opt_strategy}"
        )

        total_grad_bytes = 0
        grad_norm = 0.0
        dp_degree = 1
        dp_peers: list[str] = []

        if shard is not None and shard.module is not None and shard._dp_sync_config.requires_sync:
            dp_degree = shard._dp_sync_config.dp_degree
            my_rank = shard._dp_sync_config.dp_rank
            dp_peers = list(shard._dp_sync_config.peer_endpoints.values())

            if dp_degree <= 1:
                dp_degree = 1
            else:
                # Build or reuse P2P managers for DP peers.
                group_key = (job_id, shard.metadata.pp_stage, shard.metadata.tp_rank)
                managers = self._dp_peer_managers.get(group_key)
                if managers is None:
                    managers = {}
                    for peer_rank, endpoint in shard._dp_sync_config.peer_endpoints.items():
                        managers[peer_rank] = ClientManager(
                            ClientConfig(endpoint=endpoint, insecure=True)
                        )
                    self._dp_peer_managers[group_key] = managers

                def send_chunk(
                    target_rank: int, chunk_sync_id: str, payload: bytes, micro_batch_id: int
                ) -> None:
                    mgr = managers.get(target_rank)
                    if mgr is None:
                        raise RuntimeError(f"Missing DP p2p manager for dp_rank={target_rank}")
                    from distensor.comm import P2PTensorTransfer, TransferType, make_version_header

                    req = P2PTensorTransfer(
                        version=make_version_header(),
                        sync_id=chunk_sync_id,
                        source_worker=str(my_rank),
                        target_worker=str(target_rank),
                        tensor_data=payload,
                        transfer_type=TransferType.TRANSFER_TYPE_ALLREDUCE,
                        micro_batch_id=micro_batch_id,
                    )
                    ack = mgr.p2p.transfer_tensor(req)
                    if not ack.success:
                        raise RuntimeError(f"DP allreduce send failed: sync_id={chunk_sync_id}")

                def recv_chunk(chunk_sync_id: str, timeout_seconds: float) -> bytes | None:
                    return self._buffer.get_allreduce_chunk(chunk_sync_id, timeout=timeout_seconds)

                reduce = sync.reduction_op
                if reduce == ProtoReductionOp.REDUCTION_OP_MEAN:
                    op = ReduceOp.AVG
                elif reduce == ProtoReductionOp.REDUCTION_OP_SUM:
                    op = ReduceOp.SUM
                else:
                    return {"success": False, "error": f"Unsupported reduction_op: {reduce}"}

                # ZeRO-3 path: use ReduceScatter instead of AllReduce
                if opt_strategy == "zero3" and shard.is_zero3:
                    logger.debug(f"[SYNC] Using ZeRO-3 reduce-scatter for sync_id={sync_id}")

                    # Count gradient bytes for logging
                    for _, param in shard.module.named_parameters():
                        if param.grad is not None:
                            total_grad_bytes += param.grad.numel() * param.grad.element_size()

                    # Delegate to shard's ZeRO-3 handler
                    shard.zero3_reduce_scatter_grads(
                        send_chunk=send_chunk,
                        recv_chunk=recv_chunk,
                        sync_id=sync_id,
                        timeout_seconds=30.0,
                    )

                    # Release materialized params after backward sync
                    shard.zero3_release()

                else:
                    # Standard AllReduce path
                    # Select which params to sync.
                    selected = set(sync.param_names) if sync.param_names else None

                    grads_by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
                    grads_meta: dict[torch.dtype, list[torch.Tensor]] = {}

                    for name, param in shard.module.named_parameters():
                        if selected is not None and name not in selected:
                            continue
                        if param.grad is None:
                            continue
                        grad = param.grad
                        total_grad_bytes += grad.numel() * grad.element_size()
                        grads_by_dtype.setdefault(grad.dtype, []).append(grad.detach().flatten())
                        grads_meta.setdefault(grad.dtype, []).append(grad)

                    # AllReduce each dtype group separately to preserve dtype fidelity.
                    for dtype, flat_grads in grads_by_dtype.items():
                        flat = torch.cat(flat_grads) if flat_grads else None
                        if flat is None:
                            continue
                        reduced = ring_allreduce(
                            flat,
                            group_size=dp_degree,
                            my_rank=my_rank,
                            send_chunk=send_chunk,
                            recv_chunk=recv_chunk,
                            reduce_op=op,
                            sync_id=f"{sync_id}:{dtype}",
                        )
                        offset = 0
                        for grad in grads_meta[dtype]:
                            n = grad.numel()
                            grad.copy_(reduced[offset : offset + n].view_as(grad))
                            offset += n

            # Compute grad norm after sync for reporting.
            if shard.is_zero3 and shard._zero3_handle is not None:
                # For ZeRO-3, compute norm from local gradient shard
                if shard._zero3_handle.local_flat_grads is not None:
                    grad_norm = shard._zero3_handle.local_flat_grads.norm().item()
            else:
                for _, param in shard.module.named_parameters():
                    if param.grad is not None:
                        grad_norm += param.grad.norm().pow(2).item()
                grad_norm = grad_norm**0.5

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
                # Report the real (dp_rank, tp_rank, stage_id) from the
                # shard metadata so the coordinator's manifest carries
                # the coordinate without having to cross-reference the
                # topology by worker_id.
                model_shard_loc = ShardLocation(
                    shard_id=shard.metadata.stage_id,
                    path=model_path,
                    size_bytes=len(model_bytes),
                    checksum=f"sha256:{checksum}",
                    stage_id=shard.metadata.stage_id,
                    dp_rank=shard.metadata.dp_rank,
                    tp_rank=shard.metadata.tp_rank,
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
                        dp_rank=shard.metadata.dp_rank,
                        tp_rank=shard.metadata.tp_rank,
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

    def MeasureP2PLinks(
        self,
        request: MeasureP2PLinksRequest,
        context: grpc.ServicerContext,
    ) -> MeasureP2PLinksResponse:
        """Measure P2P link latency/bandwidth to target workers.

        For each target worker, this method:
        1. Establishes a gRPC connection to the target's P2P endpoint
        2. Sends `trials` probe requests with the specified payload
        3. Measures RTT and computes effective bandwidth

        Args:
            request: MeasureP2PLinksRequest with targets, payload size, and trial count.
            context: gRPC context.

        Returns:
            MeasureP2PLinksResponse with per-link measurements.
        """
        del context

        payload_bytes = request.payload_bytes if request.payload_bytes > 0 else 1024
        trials = request.trials if request.trials > 0 else 3
        payload = bytes(payload_bytes)

        measurements: list[LinkMeasurement] = []

        for target in request.targets:
            target_id = target.worker_id
            p2p_endpoint = target.p2p_endpoint

            if not p2p_endpoint:
                logger.warning(f"MeasureP2PLinks: no p2p_endpoint for {target_id}")
                measurements.append(
                    LinkMeasurement(
                        target_worker_id=target_id,
                        successful_trials=0,
                        total_trials=trials,
                    )
                )
                continue

            try:
                # Create a temporary gRPC channel to the target's P2P service
                import grpc as grpc_lib

                from distensor.proto.services_pb2_grpc import P2PServiceStub

                channel = grpc_lib.insecure_channel(p2p_endpoint)
                stub = P2PServiceStub(channel)

                rtts: list[float] = []
                successful = 0

                for trial_idx in range(trials):
                    probe_id = f"{self._node_id}->{target_id}:{trial_idx}"
                    probe_req = ProbeRequest(
                        version=make_version_header(),
                        probe_id=probe_id,
                        payload=payload,
                    )

                    start_time = time.time()
                    try:
                        resp = stub.Probe(probe_req, timeout=5.0)
                        elapsed_ms = (time.time() - start_time) * 1000
                        if resp.success:
                            rtts.append(elapsed_ms)
                            successful += 1
                    except Exception as e:
                        logger.debug(f"Probe {probe_id} failed: {e}")

                channel.close()

                if rtts:
                    avg_rtt = sum(rtts) / len(rtts)
                    min_rtt = min(rtts)
                    max_rtt = max(rtts)
                    # Effective bandwidth: payload round-trip / avg RTT
                    # payload_bytes * 2 (sent + echoed size measurement) / (avg_rtt_ms / 1000) = bytes/s
                    # Convert to Gbps: * 8 / 1e9
                    effective_bw_gbps = (
                        (payload_bytes * 8) / (avg_rtt * 1e6) if avg_rtt > 0 else 0.0
                    )
                else:
                    avg_rtt = min_rtt = max_rtt = 0.0
                    effective_bw_gbps = 0.0

                measurements.append(
                    LinkMeasurement(
                        target_worker_id=target_id,
                        avg_rtt_ms=avg_rtt,
                        min_rtt_ms=min_rtt,
                        max_rtt_ms=max_rtt,
                        effective_bandwidth_gbps=effective_bw_gbps,
                        successful_trials=successful,
                        total_trials=trials,
                    )
                )

            except Exception as e:
                logger.warning(f"MeasureP2PLinks: failed to probe {target_id}: {e}")
                measurements.append(
                    LinkMeasurement(
                        target_worker_id=target_id,
                        successful_trials=0,
                        total_trials=trials,
                    )
                )

        logger.info(
            f"MeasureP2PLinks completed: {len(measurements)} targets, "
            f"payload={payload_bytes}B, trials={trials}"
        )

        return MeasureP2PLinksResponse(
            version=make_version_header(),
            success=True,
            measurements=measurements,
        )

    def GetDiagnostics(
        self,
        request: WorkerDiagnosticsRequest,
        context: grpc.ServicerContext,
    ) -> WorkerDiagnosticsResponse:
        """Return a real memory snapshot from this worker's backend.

        Memory numbers come from ``backend.memory_stats()``; gradient /
        activation / weight / optimizer breakdowns are out of scope for
        the memory-first rollout (plan todo #12 follow-ups) and are
        returned empty regardless of the ``include_*`` flags.
        """
        del request
        if self._backend is None:
            import grpc as grpc_lib

            context.abort(
                grpc_lib.StatusCode.FAILED_PRECONDITION,
                f"worker {self._node_id} has no compute backend attached; "
                "diagnostics require a backend instance",
            )

        stats = self._backend.memory_stats()
        peak_raw = self._backend.peak_memory_allocated()
        peak_supported = peak_raw is not None
        memory = MemoryInfo(
            allocated_bytes=stats["allocated"],
            reserved_bytes=stats["reserved"],
            peak_allocated_bytes=peak_raw if peak_supported else 0,
        )

        return WorkerDiagnosticsResponse(
            version=make_version_header(),
            worker_id=self._node_id,
            backend_type=self._backend.device_type,
            memory=memory,
            timestamp_ms=int(time.time() * 1000),
            peak_allocated_supported=peak_supported,
        )
