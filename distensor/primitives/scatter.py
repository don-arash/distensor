"""Scatter and Broadcast collective implementations.

Scatter distributes chunks of a tensor from one participant to all others.
Broadcast sends a complete tensor from one participant to all others.
"""

from typing import Any

import torch

from distensor.primitives.base import BroadcastOp, CollectiveContext, ScatterOp
from distensor.primitives.topology import NetworkTopology


def _require_simulation(*, op_name: str) -> None:
    """Fail fast for unimplemented distributed execution.

    The primitives package supports single-process simulation via `all_tensors`.
    Real distributed collectives are implemented in `distensor.sync` using P2P.
    """
    raise NotImplementedError(
        f"{op_name} distributed execution is not implemented in distensor.primitives. "
        "Provide `all_tensors` for single-process simulation, or use distensor.sync runtime collectives."
    )


class DirectScatter(ScatterOp):
    """Direct Scatter from root to all participants.

    Root sends chunk[i] directly to participant i in parallel.
    Simple and efficient for small groups.
    """

    def __init__(self, root: int = 0) -> None:
        """Initialize scatter with root rank.

        Args:
            root: Rank of the scatter source
        """
        self.root = root

    @property
    def name(self) -> str:
        return "direct_scatter"

    def execute(
        self,
        tensor: torch.Tensor,
        context: CollectiveContext,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Execute direct scatter.

        Args:
            tensor: Full tensor at root, or placeholder at other ranks
            context: Collective context with participants
            **kwargs: May include 'my_rank' for current participant

        Returns:
            Chunk of tensor for this participant
        """
        n = context.world_size
        if n == 1:
            return tensor.clone()

        my_rank = kwargs.get("my_rank", 0)
        scatter_dim = kwargs.get("scatter_dim", 0)
        all_tensors = kwargs.get("all_tensors")

        if all_tensors is None:
            _require_simulation(op_name=self.name)

        if len(all_tensors) != n:
            raise ValueError(f"all_tensors must have length {n}, got {len(all_tensors)}")

        # In simulation mode, root provides the full tensor.
        root_tensor = all_tensors[self.root]
        chunks = torch.chunk(root_tensor, n, dim=scatter_dim)
        return chunks[my_rank].clone()

    def estimate_time(
        self,
        tensor_size_bytes: int,
        context: CollectiveContext,
    ) -> float:
        n = context.world_size
        if n <= 1:
            return 0.0

        topology = NetworkTopology.from_participants(context.participants)
        avg_bw = topology.avg_bandwidth()
        avg_lat = topology.avg_latency()

        chunk_size = tensor_size_bytes / n
        # Parallel sends from root
        transfer_time = chunk_size * 8 / (avg_bw * 1e9)
        return avg_lat / 1000 + transfer_time


class TreeScatter(ScatterOp):
    """Tree-based Scatter for hierarchical distribution.

    Uses tree structure to distribute chunks, reducing root bottleneck.
    """

    def __init__(self, root: int = 0, branching_factor: int = 2) -> None:
        self.root = root
        self.branching_factor = branching_factor

    @property
    def name(self) -> str:
        return "tree_scatter"

    def execute(
        self,
        tensor: torch.Tensor,
        context: CollectiveContext,
        **kwargs: Any,
    ) -> torch.Tensor:
        n = context.world_size
        if n == 1:
            return tensor.clone()

        my_rank = kwargs.get("my_rank", 0)
        scatter_dim = kwargs.get("scatter_dim", 0)
        all_tensors = kwargs.get("all_tensors")

        if all_tensors is None:
            _require_simulation(op_name=self.name)
        if len(all_tensors) != n:
            raise ValueError(f"all_tensors must have length {n}, got {len(all_tensors)}")
        root_tensor = all_tensors[self.root]
        chunks = torch.chunk(root_tensor, n, dim=scatter_dim)
        return chunks[my_rank].clone()

    def estimate_time(
        self,
        tensor_size_bytes: int,
        context: CollectiveContext,
    ) -> float:
        n = context.world_size
        if n <= 1:
            return 0.0

        import math

        topology = NetworkTopology.from_participants(context.participants)
        depth = math.ceil(math.log(n) / math.log(self.branching_factor))
        avg_bw = topology.avg_bandwidth()
        avg_lat = topology.avg_latency()

        # At each level, data is split further
        chunk_size = tensor_size_bytes / n
        transfer_time = chunk_size * 8 / (avg_bw * 1e9)
        return depth * (avg_lat / 1000 + transfer_time * self.branching_factor)


class DirectBroadcast(BroadcastOp):
    """Direct Broadcast from root to all participants.

    Root sends complete tensor to all others in parallel.
    """

    def __init__(self, root: int = 0) -> None:
        self.root = root

    @property
    def name(self) -> str:
        return "direct_broadcast"

    def execute(
        self,
        tensor: torch.Tensor,
        context: CollectiveContext,  # noqa: ARG002
        **kwargs: Any,  # noqa: ARG002
    ) -> torch.Tensor:
        """Execute direct broadcast.

        Args:
            tensor: Tensor at root to broadcast
            context: Collective context with participants

        Returns:
            Broadcast tensor (same as root's tensor)
        """
        all_tensors = kwargs.get("all_tensors")
        n = context.world_size
        if n == 1:
            return tensor.clone()
        if all_tensors is None:
            _require_simulation(op_name=self.name)
        if len(all_tensors) != n:
            raise ValueError(f"all_tensors must have length {n}, got {len(all_tensors)}")
        return all_tensors[self.root].clone()

    def estimate_time(
        self,
        tensor_size_bytes: int,
        context: CollectiveContext,
    ) -> float:
        n = context.world_size
        if n <= 1:
            return 0.0

        topology = NetworkTopology.from_participants(context.participants)
        avg_bw = topology.avg_bandwidth()
        avg_lat = topology.avg_latency()

        # Root sends to n-1 participants (bottleneck is root's bandwidth)
        transfer_time = tensor_size_bytes * 8 / (avg_bw * 1e9)
        return avg_lat / 1000 + (n - 1) * transfer_time


class TreeBroadcast(BroadcastOp):
    """Tree-based Broadcast for hierarchical distribution.

    Uses tree structure to broadcast, reducing root bottleneck.
    Each internal node forwards to its children.
    """

    def __init__(self, root: int = 0, branching_factor: int = 2) -> None:
        self.root = root
        self.branching_factor = branching_factor

    @property
    def name(self) -> str:
        return "tree_broadcast"

    def execute(
        self,
        tensor: torch.Tensor,
        context: CollectiveContext,  # noqa: ARG002
        **kwargs: Any,  # noqa: ARG002
    ) -> torch.Tensor:
        all_tensors = kwargs.get("all_tensors")
        n = context.world_size
        if n == 1:
            return tensor.clone()
        if all_tensors is None:
            _require_simulation(op_name=self.name)
        if len(all_tensors) != n:
            raise ValueError(f"all_tensors must have length {n}, got {len(all_tensors)}")
        return all_tensors[self.root].clone()

    def estimate_time(
        self,
        tensor_size_bytes: int,
        context: CollectiveContext,
    ) -> float:
        n = context.world_size
        if n <= 1:
            return 0.0

        import math

        topology = NetworkTopology.from_participants(context.participants)
        depth = math.ceil(math.log(n) / math.log(self.branching_factor))
        avg_bw = topology.avg_bandwidth()
        avg_lat = topology.avg_latency()

        transfer_time = tensor_size_bytes * 8 / (avg_bw * 1e9)
        return depth * (avg_lat / 1000 + transfer_time)


class RingBroadcast(BroadcastOp):
    """Ring-based Broadcast.

    Root sends to next in ring, which forwards to next, etc.
    Pipelined for large tensors.
    """

    def __init__(self, root: int = 0) -> None:
        self.root = root

    @property
    def name(self) -> str:
        return "ring_broadcast"

    @property
    def supports_async(self) -> bool:
        return True

    def execute(
        self,
        tensor: torch.Tensor,
        context: CollectiveContext,  # noqa: ARG002
        **kwargs: Any,  # noqa: ARG002
    ) -> torch.Tensor:
        all_tensors = kwargs.get("all_tensors")
        n = context.world_size
        if n == 1:
            return tensor.clone()
        if all_tensors is None:
            _require_simulation(op_name=self.name)
        if len(all_tensors) != n:
            raise ValueError(f"all_tensors must have length {n}, got {len(all_tensors)}")
        return all_tensors[self.root].clone()

    def estimate_time(
        self,
        tensor_size_bytes: int,
        context: CollectiveContext,
    ) -> float:
        n = context.world_size
        if n <= 1:
            return 0.0

        topology = NetworkTopology.from_participants(context.participants)
        ring_order = topology.get_ring_order()

        # Time for message to propagate through ring
        total_time = 0.0
        for i in range(n - 1):
            src = ring_order[i]
            dst = ring_order[i + 1]
            bw_gbps = topology.get_bandwidth(src, dst)
            lat_ms = topology.get_latency(src, dst)
            transfer_time = tensor_size_bytes * 8 / (bw_gbps * 1e9)
            total_time += lat_ms / 1000 + transfer_time

        return total_time


# Registries
SCATTER_ALGORITHMS: dict[str, type[ScatterOp]] = {
    "direct": DirectScatter,
    "tree": TreeScatter,
}

BROADCAST_ALGORITHMS: dict[str, type[BroadcastOp]] = {
    "direct": DirectBroadcast,
    "tree": TreeBroadcast,
    "ring": RingBroadcast,
}


def create_scatter(algorithm: str = "direct", root: int = 0, **kwargs: Any) -> ScatterOp:
    """Create a Scatter operation.

    Args:
        algorithm: Algorithm name (direct, tree)
        root: Root rank for scatter
        **kwargs: Algorithm-specific parameters

    Returns:
        Configured Scatter operation
    """
    if algorithm not in SCATTER_ALGORITHMS:
        available = ", ".join(SCATTER_ALGORITHMS.keys())
        raise ValueError(f"Unknown scatter algorithm '{algorithm}'. Available: {available}")

    cls = SCATTER_ALGORITHMS[algorithm]
    if algorithm == "tree":
        branching_factor = kwargs.get("branching_factor", 2)
        return cls(root=root, branching_factor=branching_factor)
    return cls(root=root)


def create_broadcast(algorithm: str = "tree", root: int = 0, **kwargs: Any) -> BroadcastOp:
    """Create a Broadcast operation.

    Args:
        algorithm: Algorithm name (direct, tree, ring)
        root: Root rank for broadcast
        **kwargs: Algorithm-specific parameters

    Returns:
        Configured Broadcast operation
    """
    if algorithm not in BROADCAST_ALGORITHMS:
        available = ", ".join(BROADCAST_ALGORITHMS.keys())
        raise ValueError(f"Unknown broadcast algorithm '{algorithm}'. Available: {available}")

    cls = BROADCAST_ALGORITHMS[algorithm]
    if algorithm == "tree":
        branching_factor = kwargs.get("branching_factor", 2)
        return cls(root=root, branching_factor=branching_factor)
    return cls(root=root)
