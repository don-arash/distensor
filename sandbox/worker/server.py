"""Sandbox worker server using distensor.node.Node.

This module provides a WorkerServer that wraps distensor.node.Node
for use in sandbox testing. It maintains backward compatibility with
the existing sandbox harness APIs while leveraging the production
node implementation.
"""

from __future__ import annotations

import logging
import os
import signal
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

from distensor.node import (
    ModelShard,
    Node,
    NodeConfig,
    SyncEventLogger,
    TensorBuffer,
    deserialize_tensor,
    serialize_tensor,
)
from distensor.node.config import ShardMetadata

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_PORT = 50052
DEFAULT_P2P_PORT = 50053


@dataclass
class WorkerPosition:
    """Worker position in the 4D grid."""

    dp_rank: int = 0
    tp_rank: int = 0
    pp_stage: int = 0


class WorkerServer:
    """Sandbox worker server using distensor.node.Node.

    Provides backward-compatible API for sandbox harnesses while
    delegating to the production Node implementation.

    Example:
        server = WorkerServer(port=50052, worker_id="worker_0")
        server.start()
        server.wait_for_termination()

    With authentication:
        server = WorkerServer(
            port=50052,
            coordinator_endpoint="coordinator:50051",
            api_key="your-api-key",
        )
    """

    def __init__(
        self,
        port: int = DEFAULT_PORT,
        p2p_port: int = DEFAULT_P2P_PORT,
        worker_id: str | None = None,
        gpu_type: str = "A100",
        gpu_memory_gb: float = 40.0,
        coordinator_endpoint: str | None = None,
        api_key: str | None = None,
        device: str = "auto",
    ) -> None:
        """Initialize the worker server.

        Args:
            port: Port for compute service.
            p2p_port: Port for P2P service.
            worker_id: Unique worker identifier.
            gpu_type: Type of GPU (for simulation/metadata).
            gpu_memory_gb: GPU memory in GB (for simulation/metadata).
            coordinator_endpoint: Hub/coordinator endpoint.
            api_key: API key for authentication.
            device: Compute device ("auto", "cuda", "mps", "cpu").
        """
        self.port = port
        self.p2p_port = p2p_port
        self.gpu_type = gpu_type
        self.gpu_memory_gb = gpu_memory_gb
        self.coordinator_endpoint = coordinator_endpoint

        # Create Node with config
        self._node = Node(
            NodeConfig(
                hub_endpoint=coordinator_endpoint or "localhost:50051",
                port=port,
                p2p_port=p2p_port,
                node_id=worker_id,
                device=device,
                api_key=api_key,
                region="sandbox",
            )
        )

        # Worker position for 4D parallelism
        self.position = WorkerPosition()

        # Labels for loss computation (set by harness before forward)
        self._current_labels: dict[int, Any] = {}

        # Training metrics
        self._last_loss: float | None = None
        self._last_grad_norms: dict[str, float] = {}

    @property
    def worker_id(self) -> str:
        """Get the worker ID."""
        return self._node.node_id

    @property
    def service(self):
        """Get the compute service (for harness compatibility)."""
        return self._node.compute_service

    @property
    def event_logger(self) -> SyncEventLogger:
        """Get the event logger."""
        return self._node.event_logger

    @property
    def buffer(self) -> TensorBuffer:
        """Get the tensor buffer."""
        return self._node._buffer

    def start(self) -> None:
        """Start the worker server."""
        self._node.start()
        logger.info(
            f"Worker {self.worker_id} started on port {self.port}, P2P port {self.p2p_port}"
        )

    def wait_for_termination(self) -> None:
        """Wait for shutdown signal."""
        self._node.wait_for_termination()

    def stop(self, grace: float = 5.0) -> None:
        """Stop the worker server.

        Args:
            grace: Grace period for ongoing requests.
        """
        logger.info(f"Stopping worker {self.worker_id}...")
        self._node.stop(grace)

    # =========================================================================
    # Harness Compatibility Methods
    # =========================================================================

    def set_position(self, dp_rank: int, tp_rank: int, pp_stage: int) -> None:
        """Set worker position in the 4D grid.

        Args:
            dp_rank: Data parallel rank.
            tp_rank: Tensor parallel rank.
            pp_stage: Pipeline parallel stage.
        """
        self.position = WorkerPosition(dp_rank=dp_rank, tp_rank=tp_rank, pp_stage=pp_stage)
        logger.info(f"Worker {self.worker_id} position: dp={dp_rank}, tp={tp_rank}, pp={pp_stage}")

    def get_model_shard(self, job_id: str) -> ModelShard | None:
        """Get the model shard for a job.

        Args:
            job_id: Job ID.

        Returns:
            ModelShard or None if not loaded.
        """
        return self._node.shards.get(job_id)

    def set_labels(self, micro_batch_id: int, labels: torch.Tensor) -> None:
        """Set labels for a micro-batch (used for loss computation in last stage).

        Args:
            micro_batch_id: Micro-batch ID.
            labels: Label tensor.
        """
        self._current_labels[micro_batch_id] = labels
        self._node.compute_service.set_labels(micro_batch_id, labels)

    def get_last_loss(self) -> float | None:
        """Get the loss from the last forward pass."""
        return self._node.compute_service.get_last_loss()

    def get_last_grad_norms(self) -> dict[str, float]:
        """Get gradient norms from the last backward pass."""
        return self._node.compute_service.get_last_grad_norms()

    def get_gradients(self, job_id: str) -> dict[str, torch.Tensor]:
        """Get all gradients from the model shard.

        Args:
            job_id: Job ID.

        Returns:
            Dict of parameter name to gradient tensor.
        """
        shard = self._node.shards.get(job_id)
        if shard is None:
            return {}
        return shard.get_gradients()

    def set_gradients(self, job_id: str, gradients: dict[str, torch.Tensor]) -> None:
        """Set gradients on the model shard (after AllReduce).

        Args:
            job_id: Job ID.
            gradients: Dict of parameter name to gradient tensor.
        """
        shard = self._node.shards.get(job_id)
        if shard is not None:
            shard.set_gradients(gradients)

    def zero_grad(self, job_id: str) -> None:
        """Zero gradients on the model shard.

        Args:
            job_id: Job ID.
        """
        shard = self._node.shards.get(job_id)
        if shard is not None:
            shard.zero_grad()

    def get_parameters(self, job_id: str) -> list:
        """Get parameters from the model shard.

        Args:
            job_id: Job ID.

        Returns:
            List of parameters.
        """
        shard = self._node.shards.get(job_id)
        if shard is None:
            return []
        return shard.parameters()

    def get_state_dict(self, job_id: str) -> dict[str, Any]:
        """Get the state dict from the model shard.

        Args:
            job_id: Job ID.

        Returns:
            State dict.
        """
        shard = self._node.shards.get(job_id)
        if shard is None:
            return {}
        return shard.state_dict()

    def load_state_dict(self, job_id: str, state_dict: dict[str, Any]) -> None:
        """Load state dict into the model shard.

        Args:
            job_id: Job ID.
            state_dict: State dict to load.
        """
        shard = self._node.shards.get(job_id)
        if shard is not None:
            shard.load_state_dict(state_dict)

    def load_model_shard(
        self,
        job_id: str,
        module: torch.nn.Module,
        stage_id: int = 0,
        is_first_stage: bool = False,
        is_last_stage: bool = False,
    ) -> ModelShard:
        """Load a model shard directly (for harness use).

        Args:
            job_id: Job ID.
            module: PyTorch module.
            stage_id: Pipeline stage ID.
            is_first_stage: Whether this is the first pipeline stage.
            is_last_stage: Whether this is the last pipeline stage.

        Returns:
            The loaded ModelShard.
        """
        metadata = ShardMetadata(
            job_id=job_id,
            stage_id=stage_id,
            is_first_stage=is_first_stage,
            is_last_stage=is_last_stage,
        )
        shard = ModelShard(metadata=metadata, device=str(self._node.backend.device))
        shard.load_module(module)
        self._node.shards[job_id] = shard
        logger.info(f"Loaded model shard job={job_id} stage={stage_id}")
        return shard


# Re-export commonly used classes for backward compatibility
# These can be imported from sandbox.worker.server or distensor.node
__all__ = [
    "DEFAULT_P2P_PORT",
    "DEFAULT_PORT",
    "ModelShard",
    "ShardMetadata",
    "SyncEventLogger",
    "TensorBuffer",
    "WorkerPosition",
    "WorkerServer",
    "deserialize_tensor",
    "main",
    "serialize_tensor",
]


def main() -> None:
    """CLI entry point for sandbox worker."""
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
        help="Coordinator/hub endpoint",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.getenv("DISTENSOR_API_KEY"),
        help="API key for authentication",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Compute device",
    )
    args = parser.parse_args()

    server = WorkerServer(
        port=args.port,
        p2p_port=args.p2p_port,
        worker_id=args.worker_id or os.getenv("WORKER_ID"),
        gpu_type=args.gpu_type,
        gpu_memory_gb=args.gpu_memory,
        coordinator_endpoint=args.coordinator,
        api_key=args.api_key,
        device=args.device,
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
