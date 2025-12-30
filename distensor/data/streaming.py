"""Streaming batches to distributed workers.

This module provides StreamManager for sending batches from the user's process
to Stage 0 workers over gRPC.

Example:
    Stream batches to workers:

    >>> from distensor.data import StreamManager
    >>> manager = StreamManager(worker_stubs)
    >>> for batch in data_loader:
    ...     manager.stream_batch(batch, dp_assignments)
"""

import io
import logging
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from distensor.core.exceptions import CommunicationError
from distensor.data.batching import BatchSplitter

if TYPE_CHECKING:
    from distensor.proto.services_pb2_grpc import WorkerServiceStub

logger = logging.getLogger(__name__)


def serialize_tensor(tensor: torch.Tensor) -> bytes:
    """Serialize a tensor to bytes.

    Args:
        tensor: Tensor to serialize.

    Returns:
        Serialized tensor bytes.
    """
    buffer = io.BytesIO()
    torch.save(tensor, buffer)
    return buffer.getvalue()


def deserialize_tensor(data: bytes) -> torch.Tensor:
    """Deserialize a tensor from bytes.

    Args:
        data: Serialized tensor bytes.

    Returns:
        Deserialized tensor.
    """
    buffer = io.BytesIO(data)
    return torch.load(buffer, weights_only=True, map_location="cpu")


def serialize_batch(batch: dict[str, torch.Tensor]) -> bytes:
    """Serialize a batch dict to bytes.

    Args:
        batch: Batch dict with tensors.

    Returns:
        Serialized batch bytes.
    """
    buffer = io.BytesIO()
    torch.save(batch, buffer)
    return buffer.getvalue()


def deserialize_batch(data: bytes) -> dict[str, torch.Tensor]:
    """Deserialize a batch dict from bytes.

    Args:
        data: Serialized batch bytes.

    Returns:
        Deserialized batch dict.
    """
    buffer = io.BytesIO(data)
    return torch.load(buffer, weights_only=True, map_location="cpu")


def serialize_tensor_dict(tensors: dict[str, torch.Tensor]) -> dict[str, bytes]:
    """Serialize a dict of tensors to a dict of bytes.

    Each tensor is serialized independently for efficient transport
    and incremental deserialization.

    Args:
        tensors: Dict of tensors to serialize.

    Returns:
        Dict mapping key names to serialized tensor bytes.
    """
    return {key: serialize_tensor(tensor) for key, tensor in tensors.items()}


def deserialize_tensor_dict(
    data: dict[str, bytes],
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """Deserialize a dict of bytes to a dict of tensors.

    Args:
        data: Dict of serialized tensor bytes.
        device: Target device for tensors.

    Returns:
        Dict of deserialized tensors.
    """
    result = {}
    for key, tensor_bytes in data.items():
        buffer = io.BytesIO(tensor_bytes)
        tensor = torch.load(buffer, weights_only=True, map_location=device)
        result[key] = tensor
    return result


@dataclass
class StreamResult:
    """Result of streaming a batch to workers.

    Attributes:
        success: Whether streaming succeeded.
        dp_rank: Data-parallel rank this was sent to.
        micro_batch_id: Micro-batch identifier.
        bytes_sent: Number of bytes sent.
        latency_ms: Streaming latency in milliseconds.
        error: Error message if failed.
    """

    success: bool
    dp_rank: int
    micro_batch_id: int
    bytes_sent: int = 0
    latency_ms: float = 0.0
    error: str | None = None


@dataclass
class StreamStats:
    """Aggregated statistics for batch streaming.

    Attributes:
        total_batches: Total batches streamed.
        total_bytes: Total bytes sent.
        total_latency_ms: Total latency in milliseconds.
        failed_count: Number of failed streams.
        dp_stats: Per-DP-rank statistics.
    """

    total_batches: int = 0
    total_bytes: int = 0
    total_latency_ms: float = 0.0
    failed_count: int = 0
    dp_stats: dict[int, dict[str, Any]] = field(default_factory=dict)

    def record(self, result: StreamResult) -> None:
        """Record a streaming result."""
        self.total_batches += 1
        self.total_bytes += result.bytes_sent
        self.total_latency_ms += result.latency_ms

        if not result.success:
            self.failed_count += 1

        if result.dp_rank not in self.dp_stats:
            self.dp_stats[result.dp_rank] = {
                "batches": 0,
                "bytes": 0,
                "latency_ms": 0.0,
                "failures": 0,
            }

        stats = self.dp_stats[result.dp_rank]
        stats["batches"] += 1
        stats["bytes"] += result.bytes_sent
        stats["latency_ms"] += result.latency_ms
        if not result.success:
            stats["failures"] += 1

    @property
    def avg_latency_ms(self) -> float:
        """Average latency per batch in milliseconds."""
        if self.total_batches == 0:
            return 0.0
        return self.total_latency_ms / self.total_batches


class StreamManager:
    """Manager for streaming batches to Stage 0 workers.

    Handles serialization, splitting for DP, and gRPC streaming
    to distributed workers.

    Args:
        worker_stubs: Dict mapping DP rank to WorkerServiceStub.
        micro_batch_size: Size of each micro-batch.
        compress: Whether to compress tensor data (not implemented).
        timeout: Timeout in seconds for streaming operations.

    Example:
        >>> stubs = {0: stub_0, 1: stub_1}  # DP rank -> stub
        >>> manager = StreamManager(stubs, micro_batch_size=32)
        >>> manager.stream_batch(batch)
    """

    def __init__(
        self,
        worker_stubs: dict[int, "WorkerServiceStub"] | None = None,
        micro_batch_size: int = 32,
        compress: bool = False,
        timeout: float = 30.0,
    ) -> None:
        self._worker_stubs = worker_stubs or {}
        self._micro_batch_size = micro_batch_size
        self._compress = compress
        self._timeout = timeout
        self._splitter = BatchSplitter()
        self._stats = StreamStats()
        self._lock = threading.Lock()
        self._step = 0

    @property
    def stats(self) -> StreamStats:
        """Return streaming statistics."""
        return self._stats

    @property
    def dp_degree(self) -> int:
        """Return the number of DP replicas."""
        return len(self._worker_stubs) if self._worker_stubs else 1

    def set_worker_stubs(self, stubs: dict[int, "WorkerServiceStub"]) -> None:
        """Set worker stubs after initialization.

        Args:
            stubs: Dict mapping DP rank to WorkerServiceStub.
        """
        self._worker_stubs = stubs

    def stream_batch(
        self,
        batch: dict[str, torch.Tensor],
        step: int | None = None,
    ) -> list[StreamResult]:
        """Stream a batch to Stage 0 workers.

        Splits the batch for DP replicas and micro-batches, then streams
        to the appropriate workers.

        Args:
            batch: Global batch to stream.
            step: Training step number (auto-incremented if None).

        Returns:
            List of StreamResult for each DP replica.

        Raises:
            DataError: If batch cannot be split correctly.
            CommunicationError: If streaming fails.
        """
        with self._lock:
            if step is None:
                step = self._step
                self._step += 1
            else:
                self._step = step + 1

        results = []

        # If no worker stubs, just return success (local mode)
        if not self._worker_stubs:
            logger.debug("No worker stubs configured, skipping streaming")
            result = StreamResult(
                success=True,
                dp_rank=0,
                micro_batch_id=0,
                bytes_sent=0,
            )
            self._stats.record(result)
            return [result]

        # Split batch for DP replicas
        dp_batches = self._splitter.split_for_dp(batch, self.dp_degree)

        # Stream to each DP replica
        for dp_rank, dp_batch in enumerate(dp_batches):
            result = self._stream_to_worker(dp_rank, dp_batch, step)
            results.append(result)
            self._stats.record(result)

        return results

    def _stream_to_worker(
        self,
        dp_rank: int,
        batch: dict[str, torch.Tensor],
        step: int,
    ) -> StreamResult:
        """Stream a batch to a specific DP worker.

        Args:
            dp_rank: Target DP rank.
            batch: Batch for this DP replica.
            step: Training step number.

        Returns:
            StreamResult indicating success/failure.
        """
        import time

        start_time = time.perf_counter()

        if dp_rank not in self._worker_stubs:
            return StreamResult(
                success=False,
                dp_rank=dp_rank,
                micro_batch_id=0,
                error=f"No worker stub for DP rank {dp_rank}",
            )

        try:
            # Split into micro-batches
            microbatches = self._splitter.split_into_microbatches(
                batch,
                self._micro_batch_size,
            )

            total_bytes = 0
            for micro_id, microbatch in enumerate(microbatches):
                data = serialize_batch(microbatch)
                total_bytes += len(data)

                # Create and send ForwardMicrobatch command
                self._send_microbatch(
                    dp_rank,
                    micro_id,
                    data,
                    step,
                )

            elapsed_ms = (time.perf_counter() - start_time) * 1000

            return StreamResult(
                success=True,
                dp_rank=dp_rank,
                micro_batch_id=len(microbatches) - 1,
                bytes_sent=total_bytes,
                latency_ms=elapsed_ms,
            )

        except Exception as e:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            logger.warning(f"Failed to stream to DP rank {dp_rank}: {e}")
            return StreamResult(
                success=False,
                dp_rank=dp_rank,
                micro_batch_id=0,
                latency_ms=elapsed_ms,
                error=str(e),
            )

    def _send_microbatch(
        self,
        dp_rank: int,
        micro_batch_id: int,
        data: bytes,
        step: int,  # noqa: ARG002
    ) -> None:
        """Send a micro-batch to a worker via gRPC.

        Args:
            dp_rank: Target DP rank.
            micro_batch_id: Micro-batch identifier.
            data: Serialized batch data.
            step: Training step number (reserved for future use).
        """
        from distensor.proto import TensorMetadata, VersionHeader
        from distensor.proto.worker_pb2 import ForwardMicrobatch, PipelineCommand

        stub = self._worker_stubs[dp_rank]

        # Build the command
        metadata = TensorMetadata(
            size_bytes=len(data),
        )

        forward = ForwardMicrobatch(
            micro_batch_id=micro_batch_id,
            activations=data,
            source_stage=-1,  # From user process
            target_stage=0,  # To stage 0
            metadata=metadata,
        )

        command = PipelineCommand(
            version=VersionHeader(protocol_version=65536),
            forward=forward,
        )

        # Send command and get result
        def command_generator():
            yield command

        try:
            responses = stub.ExecuteCommand(
                command_generator(),
                timeout=self._timeout,
            )
            # Consume response to ensure command was processed
            for response in responses:
                if not response.success:
                    raise CommunicationError(
                        f"Worker rejected micro-batch: {response.error}",
                        {"dp_rank": dp_rank, "micro_batch_id": micro_batch_id},
                    )
                break  # Only expect one response per command
        except Exception as e:
            raise CommunicationError(
                f"Failed to send micro-batch to DP rank {dp_rank}",
                {"dp_rank": dp_rank, "micro_batch_id": micro_batch_id, "error": str(e)},
            ) from e

    def reset_stats(self) -> None:
        """Reset streaming statistics."""
        self._stats = StreamStats()


class LocalStreamManager(StreamManager):
    """StreamManager for local mode (no actual streaming).

    Used when running without distributed workers, collecting batches
    for local processing.

    Example:
        >>> manager = LocalStreamManager(micro_batch_size=32)
        >>> manager.stream_batch(batch)
        >>> microbatches = manager.get_microbatches()
    """

    def __init__(
        self,
        micro_batch_size: int = 32,
    ) -> None:
        super().__init__(
            worker_stubs=None,
            micro_batch_size=micro_batch_size,
        )
        self._collected_batches: list[dict[str, torch.Tensor]] = []
        self._collected_microbatches: list[dict[str, torch.Tensor]] = []

    def stream_batch(
        self,
        batch: dict[str, torch.Tensor],
        step: int | None = None,  # noqa: ARG002
    ) -> list[StreamResult]:
        """Collect batch locally instead of streaming.

        Args:
            batch: Batch to collect.
            step: Training step number.

        Returns:
            List with single successful StreamResult.
        """
        self._collected_batches.append(batch)

        # Split into micro-batches
        microbatches = self._splitter.split_into_microbatches(
            batch,
            self._micro_batch_size,
        )
        self._collected_microbatches.extend(microbatches)

        return [
            StreamResult(
                success=True,
                dp_rank=0,
                micro_batch_id=len(microbatches) - 1,
                bytes_sent=sum(t.numel() * t.element_size() for t in batch.values()),
            )
        ]

    def get_collected_batches(self) -> list[dict[str, torch.Tensor]]:
        """Return collected batches."""
        return self._collected_batches

    def get_microbatches(self) -> list[dict[str, torch.Tensor]]:
        """Return collected micro-batches."""
        return self._collected_microbatches

    def clear(self) -> None:
        """Clear collected batches."""
        self._collected_batches.clear()
        self._collected_microbatches.clear()
