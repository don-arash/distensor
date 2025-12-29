"""AllGather collective implementations.

AllGather collects tensor shards from all participants and concatenates
them, so each participant ends up with the full concatenated tensor.
"""

from typing import Any

import torch

from distensor.primitives.base import AllGatherOp, CollectiveContext
from distensor.primitives.topology import NetworkTopology


def _require_simulation(*, op_name: str) -> None:
    """Fail fast for unimplemented distributed execution.

    The primitives package supports single-process simulation via `all_tensors`.
    Real distributed collectives are implemented in `distensor.sync` using P2P.
    """
    raise NotImplementedError(
        f"{op_name} distributed execution is not implemented in distensor.primitives. "
        "Provide `all_tensors` for single-process simulation, or use distensor.sync "
        "runtime collectives."
    )


class RingAllGather(AllGatherOp):
    """Ring-based AllGather implementation.

    Each participant passes its chunk around the ring, accumulating
    all chunks. Optimal for homogeneous bandwidth networks.

    Complexity: O(n-1) steps, each transferring chunk_size bytes.
    """

    @property
    def name(self) -> str:
        return "ring_allgather"

    @property
    def supports_async(self) -> bool:
        return True

    def execute(
        self,
        tensor: torch.Tensor,
        context: CollectiveContext,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Execute ring allgather.

        Args:
            tensor: Local tensor shard from this participant
            context: Collective context with participants
            **kwargs: May include 'all_tensors' for simulation mode
                     and 'gather_dim' for concatenation dimension

        Returns:
            Concatenated tensor with all shards
        """
        n = context.world_size
        if n == 1:
            return tensor.clone()

        all_tensors = kwargs.get("all_tensors")
        gather_dim = kwargs.get("gather_dim", 0)

        if all_tensors is not None:
            return torch.cat(all_tensors, dim=gather_dim)

        _require_simulation(op_name=self.name)

    def estimate_time(
        self,
        tensor_size_bytes: int,
        context: CollectiveContext,
    ) -> float:
        """Estimate ring allgather time.

        Ring allgather: (n-1) steps, each transferring tensor_size bytes.
        Total data transferred per node: (n-1) * tensor_size.

        Args:
            tensor_size_bytes: Size of local tensor shard
            context: Collective context

        Returns:
            Estimated time in seconds
        """
        n = context.world_size
        if n <= 1:
            return 0.0

        topology = NetworkTopology.from_participants(context.participants)
        ring_order = topology.get_ring_order()

        total_time = 0.0
        for step in range(n - 1):
            src = ring_order[step % n]
            dst = ring_order[(step + 1) % n]
            bw_gbps = topology.get_bandwidth(src, dst)
            lat_ms = topology.get_latency(src, dst)

            transfer_time = tensor_size_bytes * 8 / (bw_gbps * 1e9)
            total_time += lat_ms / 1000 + transfer_time

        return total_time


class TreeAllGather(AllGatherOp):
    """Tree-based AllGather implementation.

    Gather to root, then broadcast concatenated result.
    Better for high-latency networks.
    """

    def __init__(self, branching_factor: int = 2) -> None:
        self.branching_factor = branching_factor

    @property
    def name(self) -> str:
        return "tree_allgather"

    def execute(
        self,
        tensor: torch.Tensor,
        context: CollectiveContext,
        **kwargs: Any,
    ) -> torch.Tensor:
        n = context.world_size
        if n == 1:
            return tensor.clone()

        all_tensors = kwargs.get("all_tensors")
        gather_dim = kwargs.get("gather_dim", 0)

        if all_tensors is not None:
            return torch.cat(all_tensors, dim=gather_dim)

        _require_simulation(op_name=self.name)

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

        # Gather phase: depth steps, increasing data size
        gather_time = 0.0
        for level in range(depth):
            # At each level, data size increases by branching_factor
            level_size = tensor_size_bytes * (self.branching_factor**level)
            transfer_time = level_size * 8 / (avg_bw * 1e9)
            gather_time += avg_lat / 1000 + transfer_time

        # Broadcast phase: depth steps, full data size
        full_size = tensor_size_bytes * n
        broadcast_time = depth * (avg_lat / 1000 + full_size * 8 / (avg_bw * 1e9))

        return gather_time + broadcast_time


class DirectAllGather(AllGatherOp):
    """Direct AllGather for small groups.

    All participants send directly to all others (all-to-all pattern).
    Simple implementation, good for small groups.
    """

    @property
    def name(self) -> str:
        return "direct_allgather"

    def execute(
        self,
        tensor: torch.Tensor,
        context: CollectiveContext,
        **kwargs: Any,
    ) -> torch.Tensor:
        n = context.world_size
        if n == 1:
            return tensor.clone()

        all_tensors = kwargs.get("all_tensors")
        gather_dim = kwargs.get("gather_dim", 0)

        if all_tensors is not None:
            return torch.cat(all_tensors, dim=gather_dim)

        _require_simulation(op_name=self.name)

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

        # Each node sends to n-1 others and receives from n-1
        # With parallel execution: max of send or receive time
        transfer_time = tensor_size_bytes * 8 / (avg_bw * 1e9)
        return avg_lat / 1000 + (n - 1) * transfer_time


class RecursiveHalvingAllGather(AllGatherOp):
    """Recursive Halving AllGather (pair-exchange).

    Each step doubles the data each participant has.
    Good for power-of-2 participant counts.
    """

    @property
    def name(self) -> str:
        return "recursive_halving_allgather"

    def execute(
        self,
        tensor: torch.Tensor,
        context: CollectiveContext,
        **kwargs: Any,
    ) -> torch.Tensor:
        n = context.world_size
        if n == 1:
            return tensor.clone()

        all_tensors = kwargs.get("all_tensors")
        gather_dim = kwargs.get("gather_dim", 0)

        if all_tensors is not None:
            return torch.cat(all_tensors, dim=gather_dim)

        _require_simulation(op_name=self.name)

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
        log_n = math.ceil(math.log2(n))
        avg_bw = topology.avg_bandwidth()
        avg_lat = topology.avg_latency()

        # log(n) steps, data size doubles each step
        total_time = 0.0
        for step in range(log_n):
            step_size = tensor_size_bytes * (2**step)
            transfer_time = step_size * 8 / (avg_bw * 1e9)
            total_time += avg_lat / 1000 + transfer_time

        return total_time


# Registry of available allgather algorithms
ALLGATHER_ALGORITHMS: dict[str, type[AllGatherOp]] = {
    "ring": RingAllGather,
    "tree": TreeAllGather,
    "direct": DirectAllGather,
    "recursive_halving": RecursiveHalvingAllGather,
}


def create_allgather(algorithm: str = "ring", **kwargs: Any) -> AllGatherOp:
    """Create an AllGather operation with specified algorithm.

    Args:
        algorithm: Algorithm name (ring, tree, direct, recursive_halving)
        **kwargs: Algorithm-specific parameters

    Returns:
        Configured AllGather operation
    """
    if algorithm not in ALLGATHER_ALGORITHMS:
        available = ", ".join(ALLGATHER_ALGORITHMS.keys())
        raise ValueError(f"Unknown allgather algorithm '{algorithm}'. Available: {available}")

    cls = ALLGATHER_ALGORITHMS[algorithm]
    if algorithm == "tree":
        branching_factor = kwargs.get("branching_factor", 2)
        return cls(branching_factor=branching_factor)
    return cls()


def select_allgather_algorithm(
    tensor_size_bytes: int,
    topology: NetworkTopology,
) -> str:
    """Select optimal allgather algorithm based on tensor size and topology.

    Args:
        tensor_size_bytes: Size of tensor in bytes
        topology: Network topology

    Returns:
        Name of recommended algorithm
    """
    from distensor.primitives.topology import select_optimal_algorithm

    return select_optimal_algorithm(
        tensor_size_bytes,
        topology,
        available_algorithms=list(ALLGATHER_ALGORITHMS.keys()),
    )
