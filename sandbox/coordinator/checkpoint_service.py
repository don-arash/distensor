"""CheckpointService implementation for sandbox coordinator.

Provides distributed checkpoint orchestration by coordinating workers to save/load
their respective model and optimizer shards.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import grpc

from distensor.proto import Duration, Error, ErrorCode, Timestamp, VersionHeader
from distensor.proto.checkpoint_pb2 import (
    CheckpointFinalizeRequest,
    CheckpointPrepareRequest,
    CheckpointSummary,
    CompressionType,
    DeleteCheckpointRequest,
    DeleteCheckpointResponse,
    ListCheckpointsRequest,
    ListCheckpointsResponse,
    LoadCheckpointRequest,
    LoadCheckpointResponse,
    LoadCheckpointShardRequest,
    SaveCheckpointRequest,
    SaveCheckpointResponse,
    SaveCheckpointShardRequest,
    ShardLocation,
)
from distensor.proto.services_pb2_grpc import CheckpointServiceServicer, WorkerServiceStub

logger = logging.getLogger(__name__)


def make_version_header() -> VersionHeader:
    """Create a version header."""
    return VersionHeader(protocol_version=65536)  # 1.0


@dataclass
class CheckpointRecord:
    """Record of a saved checkpoint."""

    path: str
    step: int
    checkpoint_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: float = field(default_factory=time.time)
    size_bytes: int = 0
    num_shards: int = 0
    has_optimizer_state: bool = True
    shard_locations: list[ShardLocation] = field(default_factory=list)
    metadata: dict[str, str] = field(default_factory=dict)


class CheckpointRegistry:
    """Registry of saved checkpoints."""

    def __init__(self) -> None:
        self._checkpoints: dict[str, CheckpointRecord] = {}
        self._lock = threading.Lock()

    def save(
        self,
        path: str,
        step: int,
        checkpoint_id: str,
        has_optimizer_state: bool = True,
        shard_locations: list[ShardLocation] | None = None,
        metadata: dict[str, str] | None = None,
    ) -> CheckpointRecord:
        """Register a saved checkpoint."""
        shards = shard_locations or []
        total_bytes = sum(s.size_bytes for s in shards)

        record = CheckpointRecord(
            path=path,
            step=step,
            checkpoint_id=checkpoint_id,
            has_optimizer_state=has_optimizer_state,
            shard_locations=shards,
            size_bytes=total_bytes,
            num_shards=len(shards),
            metadata=metadata or {},
        )
        with self._lock:
            self._checkpoints[path] = record
        return record

    def load(self, path: str) -> CheckpointRecord | None:
        """Get a checkpoint record by path."""
        with self._lock:
            return self._checkpoints.get(path)

    def delete(self, path: str) -> int:
        """Delete a checkpoint record, return bytes deleted."""
        with self._lock:
            record = self._checkpoints.pop(path, None)
        return record.size_bytes if record else 0

    def list_all(self, prefix: str = "") -> list[CheckpointRecord]:
        """List all checkpoints, optionally filtered by prefix."""
        with self._lock:
            checkpoints = list(self._checkpoints.values())
        if prefix:
            checkpoints = [c for c in checkpoints if c.path.startswith(prefix)]
        return checkpoints


class DistributedCheckpointOrchestrator:
    """Orchestrates distributed checkpoint operations across workers.

    Coordinates the checkpoint process:
    1. Prepare: Signal all workers to get ready
    2. Save/Load: Each worker saves/loads its own shard
    3. Finalize: Commit or rollback based on success
    """

    def __init__(
        self,
        worker_stubs: dict[str, WorkerServiceStub],
        registry: CheckpointRegistry,
    ) -> None:
        """Initialize orchestrator.

        Args:
            worker_stubs: Map of worker_id -> gRPC stub
            registry: Checkpoint registry
        """
        self._worker_stubs = worker_stubs
        self._registry = registry
        self._lock = threading.Lock()

    def save_checkpoint(
        self,
        destination_path: str,
        step: int,
        job_id: str,
        save_optimizer: bool = True,
        compression: CompressionType = CompressionType.COMPRESSION_TYPE_NONE,
        metadata: dict[str, str] | None = None,
    ) -> tuple[bool, list[ShardLocation], str]:
        """Orchestrate distributed checkpoint save.

        Args:
            destination_path: Base path for checkpoint
            step: Training step
            job_id: Job identifier
            save_optimizer: Whether to save optimizer state
            compression: Compression type for shards
            metadata: User metadata

        Returns:
            Tuple of (success, shard_locations, error_message)
        """
        checkpoint_id = str(uuid.uuid4())
        logger.info(
            f"Starting distributed checkpoint save: id={checkpoint_id} path={destination_path}"
        )

        # Phase 1: Prepare all workers
        if not self._prepare_workers(checkpoint_id, step, destination_path, save_optimizer):
            return False, [], "Failed to prepare workers for checkpoint"

        # Phase 2: Save shards from all workers
        all_shards: list[ShardLocation] = []
        failed_workers: list[str] = []

        for worker_id, stub in self._worker_stubs.items():
            try:
                response = stub.SaveCheckpointShard(
                    SaveCheckpointShardRequest(
                        version=make_version_header(),
                        job_id=_make_job_id(job_id),
                        checkpoint_id=checkpoint_id,
                        destination_path=f"{destination_path}/{worker_id}",
                        save_model=True,
                        save_optimizer=save_optimizer,
                        compression=compression,
                    )
                )

                if response.success:
                    if response.HasField("model_shard"):
                        all_shards.append(response.model_shard)
                    if response.HasField("optimizer_shard"):
                        all_shards.append(response.optimizer_shard)
                    logger.info(f"Worker {worker_id} saved checkpoint shard")
                else:
                    error_msg = response.error.message if response.HasField("error") else "Unknown"
                    logger.error(f"Worker {worker_id} failed to save: {error_msg}")
                    failed_workers.append(worker_id)

            except grpc.RpcError as e:
                logger.error(f"gRPC error saving shard from {worker_id}: {e}")
                failed_workers.append(worker_id)

        # Phase 3: Finalize (commit or rollback)
        success = len(failed_workers) == 0
        self._finalize_workers(checkpoint_id, commit=success)

        if success:
            # Write manifest file
            self._write_manifest(
                destination_path, checkpoint_id, step, all_shards, save_optimizer, metadata
            )

            # Register in registry
            self._registry.save(
                path=destination_path,
                step=step,
                checkpoint_id=checkpoint_id,
                has_optimizer_state=save_optimizer,
                shard_locations=all_shards,
                metadata=metadata,
            )
            logger.info(
                f"Checkpoint {checkpoint_id} saved successfully with {len(all_shards)} shards"
            )
            return True, all_shards, ""
        else:
            error_msg = f"Failed workers: {failed_workers}"
            logger.error(f"Checkpoint {checkpoint_id} failed: {error_msg}")
            return False, [], error_msg

    def load_checkpoint(
        self,
        source_path: str,
        job_id: str,
        load_optimizer: bool = True,
        strict: bool = True,
    ) -> tuple[bool, int, list[str], list[str]]:
        """Orchestrate distributed checkpoint load.

        Args:
            source_path: Base path for checkpoint
            job_id: Job identifier
            load_optimizer: Whether to load optimizer state
            strict: Fail on key mismatch

        Returns:
            Tuple of (success, step, missing_keys, unexpected_keys)
        """
        # Get checkpoint record
        record = self._registry.load(source_path)
        if record is None:
            # Try to load manifest from path
            manifest = self._read_manifest(source_path)
            if manifest is None:
                logger.error(f"Checkpoint not found: {source_path}")
                return False, 0, ["checkpoint_not_found"], []
            step = manifest.get("step", 0)
            checkpoint_id = manifest.get("checkpoint_id", str(uuid.uuid4()))
            shard_locations = self._parse_shard_locations(manifest)
        else:
            step = record.step
            checkpoint_id = record.checkpoint_id
            shard_locations = record.shard_locations

        logger.info(f"Loading distributed checkpoint: id={checkpoint_id} path={source_path}")

        all_missing: list[str] = []
        all_unexpected: list[str] = []
        failed_workers: list[str] = []

        # Group shards by worker
        worker_shards = self._group_shards_by_worker(shard_locations)

        for worker_id, stub in self._worker_stubs.items():
            shards = worker_shards.get(worker_id, [])
            if not shards:
                continue

            try:
                # Find model and optimizer shards for this worker
                model_shard = next((s for s in shards if "model" in s.path.lower()), None)
                opt_shard = (
                    next((s for s in shards if "optimizer" in s.path.lower()), None)
                    if load_optimizer
                    else None
                )

                response = stub.LoadCheckpointShard(
                    LoadCheckpointShardRequest(
                        version=make_version_header(),
                        job_id=_make_job_id(job_id),
                        checkpoint_id=checkpoint_id,
                        model_shard=model_shard,
                        optimizer_shard=opt_shard,
                        strict=strict,
                    )
                )

                if response.success:
                    all_missing.extend(response.missing_keys)
                    all_unexpected.extend(response.unexpected_keys)
                    logger.info(f"Worker {worker_id} loaded checkpoint shard")
                else:
                    error_msg = response.error.message if response.HasField("error") else "Unknown"
                    logger.error(f"Worker {worker_id} failed to load: {error_msg}")
                    failed_workers.append(worker_id)

            except grpc.RpcError as e:
                logger.error(f"gRPC error loading shard to {worker_id}: {e}")
                failed_workers.append(worker_id)

        success = len(failed_workers) == 0
        if success:
            logger.info(f"Checkpoint {checkpoint_id} loaded successfully")
        else:
            logger.error(f"Checkpoint load failed for workers: {failed_workers}")

        return success, step, all_missing, all_unexpected

    def _prepare_workers(
        self, checkpoint_id: str, step: int, base_path: str, save_optimizer: bool
    ) -> bool:
        """Prepare all workers for checkpoint."""
        from distensor.proto.checkpoint_pb2 import CheckpointOptions

        failed = []
        for worker_id, stub in self._worker_stubs.items():
            try:
                response = stub.PrepareCheckpoint(
                    CheckpointPrepareRequest(
                        version=make_version_header(),
                        job_id=_make_job_id("default"),
                        checkpoint_id=checkpoint_id,
                        step=step,
                        base_path=base_path,
                        options=CheckpointOptions(save_optimizer_state=save_optimizer),
                    )
                )
                if not response.ready:
                    failed.append(worker_id)
            except grpc.RpcError as e:
                logger.error(f"Failed to prepare worker {worker_id}: {e}")
                failed.append(worker_id)

        return len(failed) == 0

    def _finalize_workers(self, checkpoint_id: str, commit: bool) -> None:
        """Finalize checkpoint on all workers."""
        for worker_id, stub in self._worker_stubs.items():
            try:
                stub.FinalizeCheckpoint(
                    CheckpointFinalizeRequest(
                        version=make_version_header(),
                        checkpoint_id=checkpoint_id,
                        commit=commit,
                    )
                )
            except grpc.RpcError as e:
                logger.warning(f"Failed to finalize worker {worker_id}: {e}")

    def _write_manifest(
        self,
        path: str,
        checkpoint_id: str,
        step: int,
        shards: list[ShardLocation],
        has_optimizer: bool,
        metadata: dict[str, str] | None,
    ) -> None:
        """Write checkpoint manifest file."""
        manifest = {
            "version": "1.0",
            "checkpoint_id": checkpoint_id,
            "step": step,
            "created_at": time.time(),
            "has_optimizer_state": has_optimizer,
            "shards": [
                {
                    "shard_id": s.shard_id,
                    "path": s.path,
                    "size_bytes": s.size_bytes,
                    "checksum": s.checksum,
                    "stage_id": s.stage_id,
                    "dp_rank": s.dp_rank,
                }
                for s in shards
            ],
            "metadata": metadata or {},
        }

        manifest_path = Path(path) / "manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2))

    def _read_manifest(self, path: str) -> dict[str, Any] | None:
        """Read checkpoint manifest file."""
        manifest_path = Path(path) / "manifest.json"
        if not manifest_path.exists():
            return None
        return json.loads(manifest_path.read_text())

    def _parse_shard_locations(self, manifest: dict[str, Any]) -> list[ShardLocation]:
        """Parse shard locations from manifest."""
        shards = []
        for s in manifest.get("shards", []):
            shards.append(
                ShardLocation(
                    shard_id=s["shard_id"],
                    path=s["path"],
                    size_bytes=s["size_bytes"],
                    checksum=s.get("checksum", ""),
                    stage_id=s.get("stage_id", 0),
                    dp_rank=s.get("dp_rank", 0),
                )
            )
        return shards

    def _group_shards_by_worker(
        self, shards: list[ShardLocation]
    ) -> dict[str, list[ShardLocation]]:
        """Group shards by worker ID (extracted from path)."""
        result: dict[str, list[ShardLocation]] = {}
        for shard in shards:
            # Extract worker_id from path like ".../worker_X/model_worker_X.pt"
            parts = shard.path.split("/")
            worker_id = None
            for part in parts:
                if part.startswith("worker_"):
                    worker_id = part
                    break

            if worker_id:
                if worker_id not in result:
                    result[worker_id] = []
                result[worker_id].append(shard)

        return result


class CheckpointServiceImpl(CheckpointServiceServicer):
    """CheckpointService implementation that orchestrates distributed checkpoints.

    This service coordinates checkpoint operations across workers, handling:
    - Distributed save: Each worker saves its own shard
    - Distributed load: Each worker loads its assigned shard
    - Manifest management: Tracks shard locations and metadata
    """

    def __init__(
        self,
        registry: CheckpointRegistry,
        worker_stubs: dict[str, WorkerServiceStub] | None = None,
    ) -> None:
        """Initialize checkpoint service.

        Args:
            registry: Checkpoint registry
            worker_stubs: Map of worker_id -> gRPC stub (optional, for distributed mode)
        """
        self._registry = registry
        self._worker_stubs = worker_stubs or {}
        self._orchestrator: DistributedCheckpointOrchestrator | None = None

        if self._worker_stubs:
            self._orchestrator = DistributedCheckpointOrchestrator(
                worker_stubs=self._worker_stubs,
                registry=self._registry,
            )

    def set_worker_stubs(self, stubs: dict[str, WorkerServiceStub]) -> None:
        """Set worker stubs for distributed mode.

        Args:
            stubs: Map of worker_id -> gRPC stub
        """
        self._worker_stubs = stubs
        self._orchestrator = DistributedCheckpointOrchestrator(
            worker_stubs=stubs,
            registry=self._registry,
        )

    def SaveCheckpoint(
        self, request: SaveCheckpointRequest, context: grpc.ServicerContext
    ) -> SaveCheckpointResponse:
        """Save a distributed checkpoint.

        Coordinates all workers to save their respective shards.
        """
        del context  # unused

        job_id = request.job_id.uuid if request.HasField("job_id") else "default"
        dest_path = request.destination_path
        step = request.step
        save_opt = request.options.save_optimizer_state if request.HasField("options") else True
        compression = (
            request.options.compression
            if request.HasField("options")
            else CompressionType.COMPRESSION_TYPE_NONE
        )

        logger.info(f"SaveCheckpoint job={job_id} path={dest_path} step={step}")

        # Use orchestrator if available (distributed mode)
        if self._orchestrator:
            success, shards, error = self._orchestrator.save_checkpoint(
                destination_path=dest_path,
                step=step,
                job_id=job_id,
                save_optimizer=save_opt,
                compression=compression,
            )

            if success:
                total_bytes = sum(s.size_bytes for s in shards)
                return SaveCheckpointResponse(
                    version=make_version_header(),
                    success=True,
                    shard_locations=shards,
                    save_duration=Duration(seconds=1),
                    total_bytes=total_bytes,
                )
            else:
                return SaveCheckpointResponse(
                    version=make_version_header(),
                    success=False,
                    error=Error(code=ErrorCode.ERROR_CODE_INTERNAL, message=error),
                )

        # Local mode (no workers) - just register the checkpoint
        record = self._registry.save(
            path=dest_path,
            step=step,
            checkpoint_id=str(uuid.uuid4()),
            has_optimizer_state=save_opt,
        )

        return SaveCheckpointResponse(
            version=make_version_header(),
            success=True,
            shard_locations=[
                ShardLocation(
                    shard_id=0,
                    path=record.path,
                    size_bytes=record.size_bytes,
                    checksum="sha256:mock",
                )
            ],
            save_duration=Duration(seconds=1),
            total_bytes=record.size_bytes,
        )

    def LoadCheckpoint(
        self, request: LoadCheckpointRequest, context: grpc.ServicerContext
    ) -> LoadCheckpointResponse:
        """Load a distributed checkpoint.

        Coordinates all workers to load their respective shards.
        """
        del context  # unused

        job_id = request.job_id.uuid if request.HasField("job_id") else "default"
        source_path = request.source_path
        load_opt = request.load_optimizer_state
        strict = request.strict

        logger.info(f"LoadCheckpoint job={job_id} path={source_path}")

        # Use orchestrator if available
        if self._orchestrator:
            success, step, missing, unexpected = self._orchestrator.load_checkpoint(
                source_path=source_path,
                job_id=job_id,
                load_optimizer=load_opt,
                strict=strict,
            )

            return LoadCheckpointResponse(
                version=make_version_header(),
                success=success,
                step=step,
                missing_keys=missing,
                unexpected_keys=unexpected,
                load_duration=Duration(seconds=1),
            )

        # Local mode - just look up in registry
        record = self._registry.load(source_path)
        if record is None:
            return LoadCheckpointResponse(
                version=make_version_header(),
                success=False,
                error=Error(
                    code=ErrorCode.ERROR_CODE_NOT_FOUND,
                    message=f"Checkpoint not found: {source_path}",
                ),
                missing_keys=["checkpoint_not_found"],
            )

        return LoadCheckpointResponse(
            version=make_version_header(),
            success=True,
            step=record.step,
            load_duration=Duration(seconds=1),
        )

    def ListCheckpoints(
        self, request: ListCheckpointsRequest, context: grpc.ServicerContext
    ) -> ListCheckpointsResponse:
        """List available checkpoints."""
        del context  # unused

        records = self._registry.list_all(request.path_prefix)
        max_results = request.max_results if request.max_results > 0 else 100
        records = records[:max_results]

        summaries = [
            CheckpointSummary(
                path=r.path,
                step=r.step,
                created_at=Timestamp(seconds=int(r.created_at)),
                total_size_bytes=r.size_bytes,
                num_shards=r.num_shards,
                has_optimizer_state=r.has_optimizer_state,
            )
            for r in records
        ]

        return ListCheckpointsResponse(
            version=make_version_header(),
            checkpoints=summaries,
        )

    def DeleteCheckpoint(
        self, request: DeleteCheckpointRequest, context: grpc.ServicerContext
    ) -> DeleteCheckpointResponse:
        """Delete a checkpoint."""
        del context  # unused

        bytes_deleted = self._registry.delete(request.path)

        return DeleteCheckpointResponse(
            version=make_version_header(),
            success=bytes_deleted > 0,
            bytes_deleted=bytes_deleted,
        )


def _make_job_id(job_id: str) -> Any:
    """Create a JobId proto message."""
    from distensor.proto import JobId

    return JobId(uuid=job_id)
