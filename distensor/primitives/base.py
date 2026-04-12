"""Base abstractions for collective communication operations."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch


class ReduceOp(str, Enum):
    """Reduction operations for collective primitives."""

    SUM = "sum"
    AVG = "avg"
    MIN = "min"
    MAX = "max"
    PRODUCT = "product"


@dataclass(frozen=True)
class DeviceInfo:
    """Hardware device information for a participant.

    Attributes:
        device_type: Type of device (e.g., "cuda", "cpu")
        device_index: Device index (e.g., 0 for cuda:0)
        gpu_type: GPU model name (e.g., "A100", "H100")
        memory_bytes: Total device memory in bytes
    """

    device_type: str = "cpu"
    device_index: int = 0
    gpu_type: str = "unknown"
    memory_bytes: int = 0

    @property
    def device_str(self) -> str:
        """Return PyTorch device string."""
        if self.device_type == "cpu":
            return "cpu"
        return f"{self.device_type}:{self.device_index}"


@dataclass(frozen=True)
class ConnectionInfo:
    """Network connection information between participants.

    Attributes:
        bandwidth_gbps: Bandwidth in Gbps
        latency_ms: Latency in milliseconds
        is_local: Whether connection is within same node
        is_nvlink: Whether NVLink is available
    """

    bandwidth_gbps: float = 10.0
    latency_ms: float = 1.0
    is_local: bool = False
    is_nvlink: bool = False


@dataclass
class Participant:
    """Represents a participant in a collective operation.

    Attributes:
        worker_id: Unique identifier for the worker
        rank: Rank within this collective (0-indexed)
        device: Device information
        connection: Default connection info to other participants
    """

    worker_id: str
    rank: int
    device: DeviceInfo = field(default_factory=DeviceInfo)
    connection: ConnectionInfo = field(default_factory=ConnectionInfo)

    def __hash__(self) -> int:
        return hash((self.worker_id, self.rank))


@dataclass
class CollectiveContext:
    """Execution context for collective operations.

    Attributes:
        participants: List of participants in the collective
        dtype: Tensor data type
        stream: Optional device stream for async execution (e.g. torch.cuda.Stream)
        timeout_seconds: Operation timeout
    """

    participants: list[Participant]
    dtype: torch.dtype = torch.float32
    stream: Any = None
    timeout_seconds: float = 300.0

    @property
    def world_size(self) -> int:
        """Number of participants in the collective."""
        return len(self.participants)

    @property
    def ranks(self) -> list[int]:
        """List of all ranks."""
        return [p.rank for p in self.participants]

    def get_participant(self, rank: int) -> Participant:
        """Get participant by rank."""
        for p in self.participants:
            if p.rank == rank:
                return p
        raise ValueError(f"No participant with rank {rank}")


class CollectiveOp(ABC):
    """Abstract base class for collective operations.

    All collective operations implement this interface, providing:
    - Execution of the collective
    - Time estimation for scheduling
    - Capability flags for compression and async support
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this collective operation."""

    @abstractmethod
    def execute(
        self,
        tensor: torch.Tensor,
        context: CollectiveContext,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Execute the collective operation.

        Args:
            tensor: Input tensor for the operation
            context: Execution context with participants and settings
            **kwargs: Algorithm-specific parameters

        Returns:
            Result tensor after collective operation
        """

    @abstractmethod
    def estimate_time(
        self,
        tensor_size_bytes: int,
        context: CollectiveContext,
    ) -> float:
        """Estimate execution time in seconds.

        Args:
            tensor_size_bytes: Size of tensor in bytes
            context: Execution context with participants

        Returns:
            Estimated time in seconds
        """

    @property
    def supports_compression(self) -> bool:
        """Whether this operation supports gradient compression."""
        return False

    @property
    def supports_async(self) -> bool:
        """Whether this operation supports async execution."""
        return False


class AllReduceOp(CollectiveOp):
    """Base class for AllReduce operations.

    AllReduce combines tensors from all participants and distributes
    the result to all participants.
    """

    def __init__(self, reduce_op: ReduceOp = ReduceOp.SUM) -> None:
        self.reduce_op = reduce_op

    def _apply_reduce(self, tensors: list[torch.Tensor]) -> torch.Tensor:
        """Apply reduction operation to a list of tensors."""
        match self.reduce_op:
            case ReduceOp.SUM:
                return torch.stack(tensors).sum(dim=0)
            case ReduceOp.AVG:
                return torch.stack(tensors).mean(dim=0)
            case ReduceOp.MIN:
                return torch.stack(tensors).min(dim=0).values
            case ReduceOp.MAX:
                return torch.stack(tensors).max(dim=0).values
            case ReduceOp.PRODUCT:
                return torch.stack(tensors).prod(dim=0)
            case _:
                raise ValueError(f"Unsupported reduce op: {self.reduce_op}")


class AllGatherOp(CollectiveOp):
    """Base class for AllGather operations.

    AllGather collects tensors from all participants and concatenates
    them on all participants.
    """


class ScatterOp(CollectiveOp):
    """Base class for Scatter operations.

    Scatter distributes chunks of a tensor from one participant to all.
    """


class GatherOp(CollectiveOp):
    """Base class for Gather operations.

    Gather collects tensor chunks from all participants to one.
    """


class BroadcastOp(CollectiveOp):
    """Base class for Broadcast operations.

    Broadcast sends a tensor from one participant to all.
    """


class ReduceScatterOp(CollectiveOp):
    """Base class for ReduceScatter operations.

    ReduceScatter combines reduction with scatter, giving each
    participant a chunk of the reduced result.
    """

    def __init__(self, reduce_op: ReduceOp = ReduceOp.SUM) -> None:
        self.reduce_op = reduce_op
