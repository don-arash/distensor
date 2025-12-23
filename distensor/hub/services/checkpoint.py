"""CheckpointService implementation for hub.

Provides distributed checkpoint orchestration.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from distensor.comm.messages import make_version_header
from distensor.proto import Duration, Error, ErrorCode, Timestamp
from distensor.proto.checkpoint_pb2 import (
    CheckpointSummary,
    DeleteCheckpointRequest,
    DeleteCheckpointResponse,
    ListCheckpointsRequest,
    ListCheckpointsResponse,
    LoadCheckpointRequest,
    LoadCheckpointResponse,
    SaveCheckpointRequest,
    SaveCheckpointResponse,
    ShardLocation,
)
from distensor.proto.services_pb2_grpc import CheckpointServiceServicer

if TYPE_CHECKING:
    import grpc

logger = logging.getLogger(__name__)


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
            shard_locations=list(shards),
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


class CheckpointServiceImpl(CheckpointServiceServicer):
    """CheckpointService implementation.

    This service coordinates checkpoint operations across nodes.
    """

    def __init__(self, registry: CheckpointRegistry | None = None) -> None:
        """Initialize checkpoint service.

        Args:
            registry: Checkpoint registry (optional, creates one if not provided).
        """
        self._registry = registry or CheckpointRegistry()

    @property
    def registry(self) -> CheckpointRegistry:
        """Get the checkpoint registry."""
        return self._registry

    def SaveCheckpoint(
        self, request: SaveCheckpointRequest, context: grpc.ServicerContext
    ) -> SaveCheckpointResponse:
        """Save a checkpoint."""
        del context  # unused

        dest_path = request.destination_path
        step = request.step
        save_opt = request.options.save_optimizer_state if request.HasField("options") else True

        logger.info(f"SaveCheckpoint path={dest_path} step={step}")

        # Register the checkpoint
        checkpoint_id = str(uuid.uuid4())
        record = self._registry.save(
            path=dest_path,
            step=step,
            checkpoint_id=checkpoint_id,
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
        """Load a checkpoint."""
        del context  # unused

        source_path = request.source_path
        logger.info(f"LoadCheckpoint path={source_path}")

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
        logger.info(f"DeleteCheckpoint path={request.path} bytes={bytes_deleted}")

        return DeleteCheckpointResponse(
            version=make_version_header(),
            success=bytes_deleted > 0,
            bytes_deleted=bytes_deleted,
        )
