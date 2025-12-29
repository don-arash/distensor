"""Pipeline parallel activation and gradient transfer.

Handles P2P transfer of activations (forward) and gradients (backward)
between adjacent pipeline stages.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from distensor.core.exceptions import CommunicationError

if TYPE_CHECKING:
    from distensor.comm.p2p import P2PManager, PeerConnection
    from distensor.sync.groups import PPStage, WorkerTopology


@dataclass(frozen=True)
class ActivationMetadata:
    """Metadata for an activation tensor transfer.

    Attributes:
        micro_batch_id: Micro-batch this activation belongs to
        stage_id: Source pipeline stage
        shape: Tensor shape
        dtype: Tensor data type
    """

    micro_batch_id: int
    stage_id: int
    shape: tuple[int, ...]
    dtype: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "micro_batch_id": self.micro_batch_id,
            "stage_id": self.stage_id,
            "shape": list(self.shape),
            "dtype": self.dtype,
        }

    @classmethod
    def from_tensor(
        cls,
        tensor: torch.Tensor,
        micro_batch_id: int,
        stage_id: int,
    ) -> ActivationMetadata:
        """Create metadata from a tensor."""
        return cls(
            micro_batch_id=micro_batch_id,
            stage_id=stage_id,
            shape=tuple(tensor.shape),
            dtype=str(tensor.dtype),
        )


def serialize_tensor(tensor: torch.Tensor) -> bytes:
    """Serialize a tensor to bytes for P2P transfer.

    Args:
        tensor: Tensor to serialize

    Returns:
        Serialized bytes
    """
    buffer = io.BytesIO()
    torch.save(tensor, buffer)
    return buffer.getvalue()


def deserialize_tensor(data: bytes) -> torch.Tensor:
    """Deserialize bytes back to a tensor.

    Args:
        data: Serialized tensor bytes

    Returns:
        Deserialized tensor
    """
    buffer = io.BytesIO(data)
    return torch.load(buffer, weights_only=True)


@dataclass
class PPTransferBuffer:
    """Buffer for storing activations during pipeline execution.

    Used to hold activations/gradients for 1F1B schedule where multiple
    micro-batches are in flight simultaneously.

    Attributes:
        capacity: Maximum number of micro-batches to buffer
    """

    capacity: int = 8
    _activations: dict[int, torch.Tensor] = field(default_factory=dict, init=False)
    _gradients: dict[int, torch.Tensor] = field(default_factory=dict, init=False)

    def store_activation(self, micro_batch_id: int, activation: torch.Tensor) -> None:
        """Store an activation for later backward pass.

        Args:
            micro_batch_id: Micro-batch identifier
            activation: Activation tensor to store
        """
        if len(self._activations) >= self.capacity:
            oldest = min(self._activations.keys())
            del self._activations[oldest]
        self._activations[micro_batch_id] = activation

    def get_activation(self, micro_batch_id: int) -> torch.Tensor | None:
        """Retrieve stored activation for backward pass.

        Args:
            micro_batch_id: Micro-batch identifier

        Returns:
            Stored activation or None
        """
        return self._activations.get(micro_batch_id)

    def pop_activation(self, micro_batch_id: int) -> torch.Tensor | None:
        """Retrieve and remove stored activation.

        Args:
            micro_batch_id: Micro-batch identifier

        Returns:
            Stored activation or None
        """
        return self._activations.pop(micro_batch_id, None)

    def store_gradient(self, micro_batch_id: int, gradient: torch.Tensor) -> None:
        """Store a gradient received from next stage.

        Args:
            micro_batch_id: Micro-batch identifier
            gradient: Gradient tensor to store
        """
        if len(self._gradients) >= self.capacity:
            oldest = min(self._gradients.keys())
            del self._gradients[oldest]
        self._gradients[micro_batch_id] = gradient

    def get_gradient(self, micro_batch_id: int) -> torch.Tensor | None:
        """Retrieve stored gradient for backward pass.

        Args:
            micro_batch_id: Micro-batch identifier

        Returns:
            Stored gradient or None
        """
        return self._gradients.get(micro_batch_id)

    def pop_gradient(self, micro_batch_id: int) -> torch.Tensor | None:
        """Retrieve and remove stored gradient.

        Args:
            micro_batch_id: Micro-batch identifier

        Returns:
            Stored gradient or None
        """
        return self._gradients.pop(micro_batch_id, None)

    def clear(self) -> None:
        """Clear all stored tensors."""
        self._activations.clear()
        self._gradients.clear()

    @property
    def num_activations(self) -> int:
        """Number of stored activations."""
        return len(self._activations)

    @property
    def num_gradients(self) -> int:
        """Number of stored gradients."""
        return len(self._gradients)


@dataclass
class PPTransferExecutor:
    """Executes P2P activation/gradient transfers between pipeline stages.

    Attributes:
        stage: Current pipeline stage
        topology: Worker topology for finding adjacent workers
        p2p_manager: P2P connection manager
    """

    stage: PPStage
    topology: WorkerTopology
    p2p_manager: P2PManager | None = None
    buffer: PPTransferBuffer = field(default_factory=PPTransferBuffer)
    _connections: dict[str, PeerConnection] = field(default_factory=dict, init=False)

    @property
    def stage_id(self) -> int:
        """Current stage ID."""
        return self.stage.stage_id

    @property
    def has_prev_stage(self) -> bool:
        """Whether there is a previous stage to receive from."""
        return not self.stage.is_first

    @property
    def has_next_stage(self) -> bool:
        """Whether there is a next stage to send to."""
        return not self.stage.is_last

    def _get_prev_stage_worker(self, tp_rank: int = 0) -> str | None:
        """Get worker ID from previous stage at same TP rank."""
        if self.stage.prev_stage is None:
            return None
        prev = self.topology.get_worker_at(
            dp_rank=self.stage.dp_rank,
            tp_rank=tp_rank,
            pp_stage=self.stage.prev_stage,
        )
        return prev.worker_id if prev else None

    def _get_next_stage_worker(self, tp_rank: int = 0) -> str | None:
        """Get worker ID from next stage at same TP rank."""
        if self.stage.next_stage is None:
            return None
        next_worker = self.topology.get_worker_at(
            dp_rank=self.stage.dp_rank,
            tp_rank=tp_rank,
            pp_stage=self.stage.next_stage,
        )
        return next_worker.worker_id if next_worker else None

    def send_activation(
        self,
        activation: torch.Tensor,
        micro_batch_id: int,
        tp_rank: int = 0,
    ) -> None:
        """Send activation to next pipeline stage.

        Args:
            activation: Activation tensor to send
            micro_batch_id: Micro-batch identifier
            tp_rank: TP rank to send from/to

        Raises:
            CommunicationError: If no next stage or send fails
        """
        if not self.has_next_stage:
            raise CommunicationError(
                "Cannot send activation: no next stage",
                {"stage_id": self.stage_id},
            )

        target_worker = self._get_next_stage_worker(tp_rank)
        if target_worker is None:
            raise CommunicationError(
                "No worker found at next stage",
                {"stage_id": self.stage_id, "next_stage": self.stage.next_stage},
            )

        # Store locally for backward pass
        self.buffer.store_activation(micro_batch_id, activation)

        if self.p2p_manager is None:
            # Simulation mode: just buffer locally.
            return

        raise NotImplementedError(
            "PPTransferExecutor distributed send is not implemented in distensor.sync.pp_transfer. "
            "Use the worker P2P gRPC service (distensor.node.services.p2p) or distensor.sync.comm_backend."
        )

    def recv_activation(
        self,
        micro_batch_id: int,
        tp_rank: int = 0,
    ) -> torch.Tensor | None:
        """Receive activation from previous pipeline stage.

        Args:
            micro_batch_id: Micro-batch identifier
            tp_rank: TP rank to receive from

        Returns:
            Received activation tensor or None

        Raises:
            CommunicationError: If no previous stage
        """
        if not self.has_prev_stage:
            raise CommunicationError(
                "Cannot receive activation: no previous stage",
                {"stage_id": self.stage_id},
            )

        source_worker = self._get_prev_stage_worker(tp_rank)
        if source_worker is None:
            raise CommunicationError(
                "No worker found at previous stage",
                {"stage_id": self.stage_id, "prev_stage": self.stage.prev_stage},
            )

        if self.p2p_manager is None:
            return self.buffer.get_activation(micro_batch_id)

        raise NotImplementedError(
            "PPTransferExecutor distributed recv is not implemented in distensor.sync.pp_transfer. "
            "Use the worker P2P gRPC service (distensor.node.services.p2p) or distensor.sync.comm_backend."
        )

    def send_gradient(
        self,
        gradient: torch.Tensor,
        micro_batch_id: int,
        tp_rank: int = 0,
    ) -> None:
        """Send gradient to previous pipeline stage.

        Args:
            gradient: Gradient tensor to send
            micro_batch_id: Micro-batch identifier
            tp_rank: TP rank to send from/to

        Raises:
            CommunicationError: If no previous stage or send fails
        """
        if not self.has_prev_stage:
            raise CommunicationError(
                "Cannot send gradient: no previous stage",
                {"stage_id": self.stage_id},
            )

        target_worker = self._get_prev_stage_worker(tp_rank)
        if target_worker is None:
            raise CommunicationError(
                "No worker found at previous stage",
                {"stage_id": self.stage_id, "prev_stage": self.stage.prev_stage},
            )

        if self.p2p_manager is None:
            self.buffer.store_gradient(micro_batch_id, gradient)
            return

        raise NotImplementedError(
            "PPTransferExecutor distributed send is not implemented in distensor.sync.pp_transfer. "
            "Use the worker P2P gRPC service (distensor.node.services.p2p) or distensor.sync.comm_backend."
        )

    def recv_gradient(
        self,
        micro_batch_id: int,
        tp_rank: int = 0,
    ) -> torch.Tensor | None:
        """Receive gradient from next pipeline stage.

        Args:
            micro_batch_id: Micro-batch identifier
            tp_rank: TP rank to receive from

        Returns:
            Received gradient tensor or None

        Raises:
            CommunicationError: If no next stage
        """
        if not self.has_next_stage:
            raise CommunicationError(
                "Cannot receive gradient: no next stage",
                {"stage_id": self.stage_id},
            )

        source_worker = self._get_next_stage_worker(tp_rank)
        if source_worker is None:
            raise CommunicationError(
                "No worker found at next stage",
                {"stage_id": self.stage_id, "next_stage": self.stage.next_stage},
            )

        if self.p2p_manager is None:
            return self.buffer.pop_gradient(micro_batch_id)

        raise NotImplementedError(
            "PPTransferExecutor distributed recv is not implemented in distensor.sync.pp_transfer. "
            "Use the worker P2P gRPC service (distensor.node.services.p2p) or distensor.sync.comm_backend."
        )

    def _get_or_create_connection(self, worker_id: str) -> PeerConnection | None:
        """Get or create connection to a worker."""
        if worker_id in self._connections:
            return self._connections[worker_id]

        if self.p2p_manager is None:
            return None

        # Would create actual connection here
        return None

    def clear_buffer(self) -> None:
        """Clear all buffered tensors."""
        self.buffer.clear()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "stage": self.stage.to_dict(),
            "has_prev_stage": self.has_prev_stage,
            "has_next_stage": self.has_next_stage,
            "buffer_activations": self.buffer.num_activations,
            "buffer_gradients": self.buffer.num_gradients,
        }
