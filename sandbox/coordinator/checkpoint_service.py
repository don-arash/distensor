"""CheckpointService implementation for sandbox coordinator."""

import threading
import time
from dataclasses import dataclass, field

from distensor.proto import Duration, Timestamp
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


@dataclass
class CheckpointRecord:
    path: str
    step: int
    created_at: float = field(default_factory=time.time)
    size_bytes: int = 1024 * 1024
    has_optimizer_state: bool = True


class CheckpointRegistry:
    def __init__(self) -> None:
        self._checkpoints: dict[str, CheckpointRecord] = {}
        self._lock = threading.Lock()

    def save(self, path: str, step: int, has_optimizer_state: bool = True) -> CheckpointRecord:
        record = CheckpointRecord(
            path=path, step=step, has_optimizer_state=has_optimizer_state
        )
        with self._lock:
            self._checkpoints[path] = record
        return record

    def load(self, path: str) -> CheckpointRecord | None:
        with self._lock:
            return self._checkpoints.get(path)

    def delete(self, path: str) -> int:
        with self._lock:
            record = self._checkpoints.pop(path, None)
        return record.size_bytes if record else 0

    def list_all(self, prefix: str = "") -> list[CheckpointRecord]:
        with self._lock:
            checkpoints = list(self._checkpoints.values())
        if prefix:
            checkpoints = [c for c in checkpoints if c.path.startswith(prefix)]
        return checkpoints


class CheckpointServiceImpl(CheckpointServiceServicer):
    def __init__(self, registry: CheckpointRegistry) -> None:
        self._registry = registry

    def SaveCheckpoint(self, request: SaveCheckpointRequest, context) -> SaveCheckpointResponse:
        del context  # unused
        has_opt = request.options.save_optimizer_state if request.options else True
        record = self._registry.save(
            path=request.destination_path,
            step=request.step,
            has_optimizer_state=has_opt,
        )
        return SaveCheckpointResponse(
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

    def LoadCheckpoint(self, request: LoadCheckpointRequest, context) -> LoadCheckpointResponse:
        del context  # unused
        record = self._registry.load(request.source_path)
        if record is None:
            return LoadCheckpointResponse(success=False, missing_keys=["checkpoint_not_found"])

        return LoadCheckpointResponse(
            success=True,
            step=record.step,
            load_duration=Duration(seconds=1),
        )

    def ListCheckpoints(
        self, request: ListCheckpointsRequest, context
    ) -> ListCheckpointsResponse:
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
                num_shards=1,
                has_optimizer_state=r.has_optimizer_state,
            )
            for r in records
        ]
        return ListCheckpointsResponse(checkpoints=summaries)

    def DeleteCheckpoint(
        self, request: DeleteCheckpointRequest, context
    ) -> DeleteCheckpointResponse:
        del context  # unused
        bytes_deleted = self._registry.delete(request.path)
        return DeleteCheckpointResponse(
            success=bytes_deleted > 0,
            bytes_deleted=bytes_deleted,
        )

