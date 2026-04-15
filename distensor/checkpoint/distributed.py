"""Distributed checkpoint coordination.

Handles coordination between coordinator and workers for distributed
checkpoint save and load operations.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from distensor.checkpoint.manifest import (
    CheckpointManifest,
    ModelCheckpointInfo,
    ShardFileInfo,
    TrainingState,
    compute_checksum,
    create_shard_filename,
)
from distensor.checkpoint.storage import (
    CompressionType,
    StorageBackend,
    compress_data,
    decompress_data,
)
from distensor.core.exceptions import CheckpointError

if TYPE_CHECKING:
    from distensor.data import DataLoader
    from distensor.hub.registry.topology import TopologyAssignment
    from distensor.nn import DistributedModel
    from distensor.optim import DistributedOptimizer

logger = logging.getLogger(__name__)


@dataclass
class ShardSaveResult:
    """Result from saving a single shard.

    Attributes:
        success: Whether save succeeded
        shard_info: Information about the saved shard
        error: Error message if failed
    """

    success: bool
    shard_info: ShardFileInfo | None = None
    error: str | None = None


@dataclass
class DistributedSaveResult:
    """Result from a distributed checkpoint save.

    Attributes:
        success: Whether all shards saved successfully
        manifest: Checkpoint manifest
        failed_shards: List of shards that failed to save
        save_duration_ms: Total save time in milliseconds
    """

    success: bool
    manifest: CheckpointManifest
    failed_shards: list[str] = field(default_factory=list)
    save_duration_ms: float = 0.0


@dataclass
class DistributedLoadResult:
    """Result from a distributed checkpoint load.

    Attributes:
        success: Whether all shards loaded successfully
        step: Restored training step
        missing_keys: Model keys not found in checkpoint
        unexpected_keys: Checkpoint keys not in model
        load_duration_ms: Total load time in milliseconds
    """

    success: bool
    step: int = 0
    missing_keys: list[str] = field(default_factory=list)
    unexpected_keys: list[str] = field(default_factory=list)
    load_duration_ms: float = 0.0


class DistributedCheckpointer:
    """Coordinates distributed checkpoint operations.

    In local/testing mode, handles sharding and saving directly.
    In distributed mode, coordinates with workers via gRPC.

    Attributes:
        storage: Storage backend for checkpoint files
        compression: Compression type for shard files
    """

    def __init__(
        self,
        storage: StorageBackend,
        compression: CompressionType = CompressionType.NONE,
    ) -> None:
        """Initialize distributed checkpointer.

        Args:
            storage: Storage backend for files
            compression: Compression for shard files
        """
        self._storage = storage
        self._compression = compression

    @property
    def storage(self) -> StorageBackend:
        """Get the storage backend."""
        return self._storage

    @property
    def compression(self) -> CompressionType:
        """Get the compression type."""
        return self._compression

    def save_local(
        self,
        model: DistributedModel,
        optimizer: DistributedOptimizer | None,
        checkpoint_dir: str,
        step: int,
        data_loader: DataLoader | None = None,
        extra: dict[str, Any] | None = None,
    ) -> DistributedSaveResult:
        """Save checkpoint locally (non-distributed mode).

        Saves all model and optimizer state as a single set of shards.
        Used for testing and single-process training.

        Args:
            model: Distributed model to save
            optimizer: Optional optimizer to save
            checkpoint_dir: Directory within storage for checkpoint
            step: Training step number
            data_loader: Optional data loader for position state
            extra: Optional user metadata

        Returns:
            Save result with manifest
        """
        import time

        start_time = time.time()

        # Build model info
        config = model.parallel_config
        model_info = ModelCheckpointInfo(
            model_class=model._model.__class__.__name__,
            params_count=sum(p.numel() for p in model.parameters()),
            pipeline_parallel=config.pipeline_parallel,
            tensor_parallel=config.tensor_parallel,
            data_parallel=config.data_parallel,
        )

        shard_files: list[ShardFileInfo] = []
        optimizer_files: list[ShardFileInfo] = []
        failed_shards: list[str] = []

        # Save model shards (one per PP stage, assuming local mode = single stage)
        model_state = model.state_dict()
        for stage_id in range(config.pipeline_parallel):
            for tp_rank in range(config.tensor_parallel):
                filename = create_shard_filename("model", stage_id, tp_rank, extension=".pt")
                path = f"{checkpoint_dir}/model/{filename}"

                try:
                    shard_info = self._save_state_dict(
                        model_state if stage_id == 0 and tp_rank == 0 else {},
                        path,
                        stage_id,
                        tp_rank,
                    )
                    shard_files.append(shard_info)
                except Exception as e:
                    logger.error(f"Failed to save model shard {filename}: {e}")
                    failed_shards.append(filename)

        # Save optimizer state
        if optimizer is not None:
            opt_state = optimizer.state_dict()
            for stage_id in range(config.pipeline_parallel):
                for tp_rank in range(config.tensor_parallel):
                    filename = create_shard_filename(
                        "optimizer", stage_id, tp_rank, extension=".pt"
                    )
                    path = f"{checkpoint_dir}/optimizer/{filename}"

                    try:
                        shard_info = self._save_state_dict(
                            opt_state if stage_id == 0 and tp_rank == 0 else {},
                            path,
                            stage_id,
                            tp_rank,
                        )
                        optimizer_files.append(shard_info)
                    except Exception as e:
                        logger.error(f"Failed to save optimizer shard {filename}: {e}")
                        failed_shards.append(filename)

        # Build training state
        training_state = TrainingState(
            step=step,
            epoch=data_loader.epoch if data_loader else 0,
            global_step=step,
            learning_rate=self._get_learning_rate(optimizer),
            data_loader_state=data_loader.state_dict() if data_loader else {},
        )

        # Build manifest
        manifest = CheckpointManifest(
            step=step,
            model_info=model_info,
            shard_files=shard_files,
            optimizer_state_files=optimizer_files,
            training_state=training_state,
            metadata=extra or {},
        )

        # Save manifest
        manifest_path = f"{checkpoint_dir}/manifest.json"
        self._storage.write_atomic(manifest_path, manifest.to_json().encode("utf-8"))

        duration_ms = (time.time() - start_time) * 1000

        return DistributedSaveResult(
            success=len(failed_shards) == 0,
            manifest=manifest,
            failed_shards=failed_shards,
            save_duration_ms=duration_ms,
        )

    def load_local(
        self,
        model: DistributedModel,
        optimizer: DistributedOptimizer | None,
        checkpoint_dir: str,
        data_loader: DataLoader | None = None,
        strict: bool = True,
    ) -> DistributedLoadResult:
        """Load checkpoint locally (non-distributed mode).

        Args:
            model: Model to load state into
            optimizer: Optional optimizer to load state into
            checkpoint_dir: Directory containing checkpoint
            data_loader: Optional data loader to restore position
            strict: Whether to require exact key match

        Returns:
            Load result with step and any missing/unexpected keys
        """
        import time

        start_time = time.time()

        # Load manifest
        manifest_path = f"{checkpoint_dir}/manifest.json"
        try:
            manifest_data = self._storage.read(manifest_path)
            manifest = CheckpointManifest.from_json(manifest_data.decode("utf-8"))
        except Exception as e:
            raise CheckpointError(
                f"Failed to load manifest from {manifest_path}",
                {"error": str(e)},
            ) from e

        missing_keys: list[str] = []
        unexpected_keys: list[str] = []

        # Load model shards
        if manifest.shard_files:
            model_state = self._load_shards(checkpoint_dir, manifest.shard_files, "model")
            if model_state:
                result = model._model.load_state_dict(model_state, strict=strict)
                if hasattr(result, "missing_keys"):
                    missing_keys.extend(result.missing_keys)
                if hasattr(result, "unexpected_keys"):
                    unexpected_keys.extend(result.unexpected_keys)

        # Load optimizer state
        if optimizer is not None and manifest.optimizer_state_files:
            opt_state = self._load_shards(
                checkpoint_dir, manifest.optimizer_state_files, "optimizer"
            )
            if opt_state:
                optimizer.load_state_dict(opt_state, strict=strict)

        # Restore data loader state
        if data_loader is not None and manifest.training_state.data_loader_state:
            data_loader.load_state_dict(manifest.training_state.data_loader_state)

        duration_ms = (time.time() - start_time) * 1000

        return DistributedLoadResult(
            success=True,
            step=manifest.step,
            missing_keys=missing_keys,
            unexpected_keys=unexpected_keys,
            load_duration_ms=duration_ms,
        )

    def _save_state_dict(
        self,
        state_dict: dict[str, Any],
        path: str,
        stage_id: int,
        tp_rank: int,
        dp_rank: int = 0,
    ) -> ShardFileInfo:
        """Save a state dict to storage.

        Args:
            state_dict: State dict to save
            path: Storage path
            stage_id: Pipeline stage
            tp_rank: Tensor parallel rank
            dp_rank: Data parallel rank

        Returns:
            ShardFileInfo for the saved file
        """
        # Serialize to bytes
        buffer = io.BytesIO()
        torch.save(state_dict, buffer)
        data = buffer.getvalue()

        # Compress if needed
        data = compress_data(data, self._compression)

        # Compute checksum
        checksum = compute_checksum(data)

        # Write atomically
        self._storage.write_atomic(path, data)

        # Extract param keys
        param_keys = list(state_dict.keys()) if state_dict else []

        return ShardFileInfo(
            filename=path.split("/")[-1],
            size_bytes=len(data),
            checksum=checksum,
            stage_id=stage_id,
            tp_rank=tp_rank,
            dp_rank=dp_rank,
            param_keys=param_keys,
            compression=self._compression,
        )

    def _load_shards(
        self,
        checkpoint_dir: str,
        shard_infos: list[ShardFileInfo],
        subdir: str,
    ) -> dict[str, Any]:
        """Load and merge shard state dicts.

        Args:
            checkpoint_dir: Base checkpoint directory
            shard_infos: List of shards to load
            subdir: Subdirectory (model or optimizer)

        Returns:
            Merged state dict from all shards
        """
        merged_state: dict[str, Any] = {}

        for shard_info in shard_infos:
            path = f"{checkpoint_dir}/{subdir}/{shard_info.filename}"

            try:
                data = self._storage.read(path)
                data = decompress_data(data, shard_info.compression)

                buffer = io.BytesIO(data)
                state_dict = torch.load(buffer, weights_only=False)

                # Merge into combined state
                merged_state.update(state_dict)

            except Exception as e:
                logger.warning(f"Failed to load shard {path}: {e}")
                continue

        return merged_state

    def _get_learning_rate(self, optimizer: DistributedOptimizer | None) -> float:
        """Get current learning rate from optimizer."""
        if optimizer is None:
            return 0.0

        try:
            # Get LR from first param group
            param_groups = optimizer.param_groups
            if param_groups:
                return float(param_groups[0].get("lr", 0.0))
        except Exception:
            pass
        return 0.0

    # =========================================================================
    # Distributed checkpoint methods (require worker stubs)
    # =========================================================================

    def save_distributed(
        self,
        worker_clients: dict[str, Any],
        checkpoint_dir: str,
        step: int,
        job_id: str = "default",
        save_optimizer: bool = True,
        extra: dict[str, Any] | None = None,
        topology: TopologyAssignment | None = None,
    ) -> DistributedSaveResult:
        """Save a distributed checkpoint by coordinating workers.

        Each worker saves its **own** post-step shard via gRPC. The
        coordinator then writes a manifest tagging each shard file with
        the writing worker's ``(stage_id, dp_rank, tp_rank)`` coordinates
        so that :func:`reconstruct_state_dict`-style consumers can merge
        TP slices and verify DP replicas.

        Unlike :meth:`save_local`, this path never touches the driver's
        local copy of the model — which, in a real distributed run, holds
        stale **initial** weights because the driver never receives
        updates. This is the load-bearing path for sandbox checkpointing.

        Args:
            worker_clients: Map of ``worker_id`` to a client-like object
                exposing ``save_checkpoint_shard(request)``,
                ``prepare_checkpoint(request)`` (optional), and
                ``finalize_checkpoint(request)`` (optional). The sandbox
                passes ``{wid: ClientManager.worker for wid, cm in
                trainer._client_managers.items()}``.
            checkpoint_dir: Directory for checkpoint files. Workers write
                under ``{checkpoint_dir}/{coord_subdir}/`` where
                ``coord_subdir`` encodes the writing worker's topology
                position when ``topology`` is supplied, falling back to
                ``worker_id`` otherwise.
            step: Training step number.
            job_id: Job identifier.
            save_optimizer: Whether to also dump optimizer state.
            extra: Optional user metadata to attach to the manifest.
            topology: Optional :class:`TopologyAssignment` used to tag
                each worker's shard with its correct
                ``(pp_stage, dp_rank, tp_rank)`` coordinates and to
                populate :class:`ModelCheckpointInfo` with the real
                parallel degrees. Strongly recommended — without it the
                manifest cannot distinguish TP ranks from each other.

        Returns:
            :class:`DistributedSaveResult` with a populated manifest.
        """
        import time
        import uuid

        from distensor.proto import JobId
        from distensor.proto.checkpoint_pb2 import (
            CompressionType as ProtoCompressionType,
        )
        from distensor.proto.checkpoint_pb2 import SaveCheckpointShardRequest

        start_time = time.time()
        checkpoint_id = str(uuid.uuid4())

        logger.info(
            "Starting distributed checkpoint: id=%s dir=%s step=%d workers=%d",
            checkpoint_id,
            checkpoint_dir,
            step,
            len(worker_clients),
        )

        positions = {p.node_id: p for p in topology.positions} if topology else {}

        shard_files: list[ShardFileInfo] = []
        optimizer_files: list[ShardFileInfo] = []
        failed_shards: list[str] = []

        def _coord_subdir(worker_id: str) -> str:
            pos = positions.get(worker_id)
            if pos is None:
                return worker_id
            return f"dp{pos.dp_rank}_tp{pos.tp_rank}_pp{pos.pp_stage}"

        def _tagged(
            path: str,
            size_bytes: int,
            checksum: str,
            fallback_stage: int,
            fallback_dp: int,
            fallback_tp: int,
            worker_id: str,
        ) -> ShardFileInfo:
            """Build a ShardFileInfo, preferring topology coords when available.

            Resolution order for each coordinate:

            1. ``topology.positions[worker_id]`` — authoritative source when
               the caller supplied a topology. This is the trainer path.
            2. Fallback to the value the worker self-reported in
               ``ShardLocation`` — now includes ``tp_rank`` as of the
               proto fix. This covers callers that don't have a topology
               handy (e.g. out-of-band recovery tools).
            """
            pos = positions.get(worker_id)
            # Record the path relative to checkpoint_dir so the manifest
            # stays portable; readers prepend their own checkpoint root.
            filename = path
            if path.startswith(checkpoint_dir + "/"):
                filename = path[len(checkpoint_dir) + 1 :]
            return ShardFileInfo(
                filename=filename,
                size_bytes=size_bytes,
                checksum=checksum,
                stage_id=pos.pp_stage if pos is not None else fallback_stage,
                dp_rank=pos.dp_rank if pos is not None else fallback_dp,
                tp_rank=pos.tp_rank if pos is not None else fallback_tp,
            )

        # Phase 1+2 collapsed: each worker's SaveCheckpointShard call is
        # idempotent per (worker, checkpoint_id) and self-contained, so the
        # prepare/finalize bracket from the legacy stub-based path is
        # unnecessary here. We issue one save call per worker, sequentially,
        # to preserve gRPC back-pressure.
        for worker_id, client in worker_clients.items():
            try:
                response = client.save_checkpoint_shard(
                    SaveCheckpointShardRequest(
                        job_id=JobId(uuid=job_id),
                        checkpoint_id=checkpoint_id,
                        destination_path=f"{checkpoint_dir}/{_coord_subdir(worker_id)}",
                        save_model=True,
                        save_optimizer=save_optimizer,
                        compression=ProtoCompressionType.COMPRESSION_TYPE_NONE,
                    )
                )
            except Exception as e:
                logger.error("Error saving shard from %s: %s", worker_id, e)
                failed_shards.append(worker_id)
                continue

            if not response.success:
                logger.error(
                    "Worker %s failed to save shard: %s",
                    worker_id,
                    response.error.message if response.HasField("error") else "—",
                )
                failed_shards.append(worker_id)
                continue

            if response.HasField("model_shard"):
                ms = response.model_shard
                shard_files.append(
                    _tagged(
                        ms.path,
                        ms.size_bytes,
                        ms.checksum,
                        fallback_stage=ms.stage_id,
                        fallback_dp=ms.dp_rank,
                        fallback_tp=ms.tp_rank,
                        worker_id=worker_id,
                    )
                )
            if response.HasField("optimizer_shard"):
                os_ = response.optimizer_shard
                optimizer_files.append(
                    _tagged(
                        os_.path,
                        os_.size_bytes,
                        os_.checksum,
                        fallback_stage=os_.stage_id,
                        fallback_dp=os_.dp_rank,
                        fallback_tp=os_.tp_rank,
                        worker_id=worker_id,
                    )
                )
            logger.info("Worker %s saved checkpoint shard", worker_id)

        success = len(failed_shards) == 0

        if topology is not None:
            model_info = ModelCheckpointInfo(
                model_class="DistributedModel",
                params_count=0,
                pipeline_parallel=topology.pp_degree,
                tensor_parallel=topology.tp_degree,
                data_parallel=topology.dp_degree,
            )
        else:
            model_info = ModelCheckpointInfo(
                model_class="DistributedModel",
                params_count=0,
                pipeline_parallel=len(worker_clients),
                tensor_parallel=1,
                data_parallel=1,
            )

        manifest = CheckpointManifest(
            step=step,
            model_info=model_info,
            shard_files=shard_files,
            optimizer_state_files=optimizer_files,
            training_state=TrainingState(step=step, global_step=step),
            metadata=extra or {},
        )

        if success:
            manifest_path = f"{checkpoint_dir}/manifest.json"
            self._storage.write_atomic(manifest_path, manifest.to_json().encode("utf-8"))
            logger.info(
                "Distributed checkpoint saved: %d model shards, %d optimizer shards",
                len(shard_files),
                len(optimizer_files),
            )

        duration_ms = (time.time() - start_time) * 1000

        return DistributedSaveResult(
            success=success,
            manifest=manifest,
            failed_shards=failed_shards,
            save_duration_ms=duration_ms,
        )

    def load_distributed(
        self,
        worker_stubs: dict[str, Any],
        checkpoint_dir: str,
        job_id: str = "default",
        strict: bool = True,
    ) -> DistributedLoadResult:
        """Load a distributed checkpoint by coordinating workers.

        Each worker loads its assigned shard via gRPC.

        Args:
            worker_stubs: Map of worker_id -> WorkerServiceStub
            checkpoint_dir: Directory containing checkpoint
            job_id: Job identifier
            strict: Whether to require exact key match

        Returns:
            DistributedLoadResult with step and key info
        """
        import time

        from distensor.proto import JobId
        from distensor.proto.checkpoint_pb2 import (
            LoadCheckpointShardRequest,
            ShardLocation,
        )

        start_time = time.time()

        # Load manifest
        manifest_path = f"{checkpoint_dir}/manifest.json"
        try:
            manifest_data = self._storage.read(manifest_path)
            manifest = CheckpointManifest.from_json(manifest_data.decode("utf-8"))
        except Exception as e:
            raise CheckpointError(
                f"Failed to load manifest from {manifest_path}",
                {"error": str(e)},
            ) from e

        logger.info(
            f"Loading distributed checkpoint: step={manifest.step} shards={len(manifest.shard_files)}"
        )

        missing_keys: list[str] = []
        unexpected_keys: list[str] = []
        failed_workers: list[str] = []

        # Map shards to workers by path pattern
        for worker_id, stub in worker_stubs.items():
            # Find shards belonging to this worker
            worker_model_shards = [s for s in manifest.shard_files if worker_id in s.filename]
            worker_opt_shards = [
                s for s in manifest.optimizer_state_files if worker_id in s.filename
            ]

            if not worker_model_shards and not worker_opt_shards:
                continue

            try:
                # Build shard locations
                model_loc = None
                opt_loc = None

                if worker_model_shards:
                    s = worker_model_shards[0]
                    model_loc = ShardLocation(
                        shard_id=s.stage_id,
                        path=f"{checkpoint_dir}/{worker_id}/{s.filename}",
                        size_bytes=s.size_bytes,
                        checksum=s.checksum,
                        stage_id=s.stage_id,
                    )

                if worker_opt_shards:
                    s = worker_opt_shards[0]
                    opt_loc = ShardLocation(
                        shard_id=s.stage_id,
                        path=f"{checkpoint_dir}/{worker_id}/{s.filename}",
                        size_bytes=s.size_bytes,
                        checksum=s.checksum,
                        stage_id=s.stage_id,
                    )

                response = stub.LoadCheckpointShard(
                    LoadCheckpointShardRequest(
                        job_id=JobId(uuid=job_id),
                        checkpoint_id=str(manifest.step),
                        model_shard=model_loc,
                        optimizer_shard=opt_loc,
                        strict=strict,
                    )
                )

                if response.success:
                    missing_keys.extend(response.missing_keys)
                    unexpected_keys.extend(response.unexpected_keys)
                    logger.info(f"Worker {worker_id} loaded checkpoint shard")
                else:
                    logger.error(f"Worker {worker_id} failed to load shard")
                    failed_workers.append(worker_id)

            except Exception as e:
                logger.error(f"Error loading shard to {worker_id}: {e}")
                failed_workers.append(worker_id)

        duration_ms = (time.time() - start_time) * 1000
        success = len(failed_workers) == 0

        if success:
            logger.info(f"Distributed checkpoint loaded: step={manifest.step}")

        return DistributedLoadResult(
            success=success,
            step=manifest.step,
            missing_keys=missing_keys,
            unexpected_keys=unexpected_keys,
            load_duration_ms=duration_ms,
        )


def create_checkpointer(
    storage: StorageBackend,
    compression: CompressionType = CompressionType.NONE,
) -> DistributedCheckpointer:
    """Factory function to create a distributed checkpointer.

    Args:
        storage: Storage backend
        compression: Compression type

    Returns:
        Configured DistributedCheckpointer
    """
    return DistributedCheckpointer(storage=storage, compression=compression)
