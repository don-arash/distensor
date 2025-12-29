"""AllReduce collective implementations.

Provides multiple AllReduce algorithms optimized for different network
topologies and tensor sizes.
"""

from typing import Any

import torch

from distensor.primitives.base import AllReduceOp, CollectiveContext, ReduceOp
from distensor.primitives.topology import NetworkTopology, select_optimal_algorithm


def _require_simulation(*, op_name: str) -> None:
    """Fail fast for unimplemented distributed execution.

    The primitives package supports single-process simulation via `all_tensors`.
    Real distributed collectives are implemented in `distensor.sync` using P2P.
    """
    raise NotImplementedError(
        f"{op_name} distributed execution is not implemented in distensor.primitives. "
        "Provide `all_tensors` for single-process simulation, or use distensor.sync "
        "runtime collectives (e.g., ring allreduce over P2P)."
    )


class RingAllReduce(AllReduceOp):
    """Ring AllReduce implementation.

    Optimal for homogeneous bandwidth networks with large tensors.
    Complexity: O(n) latency, O(1) bandwidth per node.

    The algorithm works in two phases:
    1. Reduce-scatter: Each node ends up with 1/n of the reduced result
    2. All-gather: Each node gathers all chunks to reconstruct full result
    """

    @property
    def name(self) -> str:
        return "ring_allreduce"

    @property
    def supports_async(self) -> bool:
        return True

    def execute(
        self,
        tensor: torch.Tensor,
        context: CollectiveContext,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Execute ring allreduce.

        In simulation mode (single process), this performs the reduction locally.
        In distributed mode, this coordinates with other participants via P2P.

        Args:
            tensor: Input tensor to reduce
            context: Collective context with participants
            **kwargs: May include 'all_tensors' for simulation mode

        Returns:
            Reduced tensor (same on all participants)
        """
        n = context.world_size
        if n == 1:
            return tensor.clone()

        # Simulation mode: all tensors provided
        all_tensors = kwargs.get("all_tensors")
        if all_tensors is not None:
            return self._apply_reduce(all_tensors)

        _require_simulation(op_name=self.name)

    def estimate_time(
        self,
        tensor_size_bytes: int,
        context: CollectiveContext,
    ) -> float:
        """Estimate ring allreduce time.

        Ring allreduce: 2(n-1) steps, each transferring size/n bytes.
        Total data = 2(n-1)/n * size ≈ 2 * size for large n.

        Args:
            tensor_size_bytes: Size of tensor in bytes
            context: Collective context

        Returns:
            Estimated time in seconds
        """
        n = context.world_size
        if n <= 1:
            return 0.0

        topology = kwargs_get_topology(context)
        return topology.estimate_ring_time(tensor_size_bytes)


class TreeAllReduce(AllReduceOp):
    """Tree-based AllReduce implementation.

    Better for high-latency networks. Uses a reduction tree to root,
    then broadcasts result back down.

    Complexity: O(log n) latency, O(1) bandwidth at root.
    """

    def __init__(
        self,
        reduce_op: ReduceOp = ReduceOp.SUM,
        branching_factor: int = 2,
    ) -> None:
        super().__init__(reduce_op)
        self.branching_factor = branching_factor

    @property
    def name(self) -> str:
        return "tree_allreduce"

    def execute(
        self,
        tensor: torch.Tensor,
        context: CollectiveContext,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Execute tree allreduce.

        Args:
            tensor: Input tensor to reduce
            context: Collective context with participants
            **kwargs: May include 'all_tensors' for simulation mode

        Returns:
            Reduced tensor (same on all participants)
        """
        n = context.world_size
        if n == 1:
            return tensor.clone()

        all_tensors = kwargs.get("all_tensors")
        if all_tensors is not None:
            return self._apply_reduce(all_tensors)

        _require_simulation(op_name=self.name)

    def estimate_time(
        self,
        tensor_size_bytes: int,
        context: CollectiveContext,
    ) -> float:
        """Estimate tree allreduce time.

        Tree allreduce: 2 * log(n) steps, each transferring full size.
        Better than ring for small tensors due to fewer round trips.

        Args:
            tensor_size_bytes: Size of tensor in bytes
            context: Collective context

        Returns:
            Estimated time in seconds
        """
        n = context.world_size
        if n <= 1:
            return 0.0

        topology = kwargs_get_topology(context)
        return topology.estimate_tree_time(tensor_size_bytes)


class RecursiveHalvingDoublingAllReduce(AllReduceOp):
    """Recursive Halving-Doubling AllReduce.

    Good for power-of-2 participant counts with balanced latency/bandwidth.
    Uses recursive halving for reduce-scatter, doubling for all-gather.
    """

    @property
    def name(self) -> str:
        return "recursive_halving_doubling_allreduce"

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
        if all_tensors is not None:
            return self._apply_reduce(all_tensors)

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

        # log(n) steps, each with decreasing/increasing data size
        topology = kwargs_get_topology(context)
        log_n = math.ceil(math.log2(n))
        avg_bw = topology.avg_bandwidth()
        avg_lat = topology.avg_latency()

        # Each step transfers half of remaining data
        total_time = 0.0
        for step in range(log_n):
            chunk_size = tensor_size_bytes / (2**step)
            transfer_time = chunk_size * 8 / (avg_bw * 1e9)
            total_time += avg_lat / 1000 + transfer_time

        # Double for reduce + gather phases
        return 2 * total_time


class HierarchicalAllReduce(AllReduceOp):
    """Hierarchical AllReduce for mixed network topologies.

    Optimized for scenarios with fast intra-node and slow inter-node links.
    Performs local reduction first, then global reduction across nodes.
    """

    def __init__(
        self,
        reduce_op: ReduceOp = ReduceOp.SUM,
        local_size: int = 8,
    ) -> None:
        """Initialize hierarchical allreduce.

        Args:
            reduce_op: Reduction operation
            local_size: Size of local group for first-level reduction
        """
        super().__init__(reduce_op)
        self.local_size = local_size

    @property
    def name(self) -> str:
        return "hierarchical_allreduce"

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
        if all_tensors is not None:
            # Simulate hierarchical: local reduce, then global reduce
            # For simplicity, just do full reduce
            return self._apply_reduce(all_tensors)

        _require_simulation(op_name=self.name)

    def estimate_time(
        self,
        tensor_size_bytes: int,
        context: CollectiveContext,
    ) -> float:
        n = context.world_size
        if n <= 1:
            return 0.0

        topology = kwargs_get_topology(context)

        # Assume local_size participants per node
        n_groups = max(1, n // self.local_size)
        local_n = min(self.local_size, n)

        # Local ring time (fast links)
        local_bw = topology.avg_bandwidth() * 2  # Assume local is 2x faster
        local_lat = topology.avg_latency() / 2
        local_chunk = tensor_size_bytes / local_n
        local_time = 2 * (local_n - 1) * (local_lat / 1000 + local_chunk * 8 / (local_bw * 1e9))

        # Global ring time (slow links)
        if n_groups > 1:
            global_bw = topology.min_bandwidth()
            global_lat = topology.max_latency()
            global_chunk = tensor_size_bytes / n_groups
            global_time = (
                2 * (n_groups - 1) * (global_lat / 1000 + global_chunk * 8 / (global_bw * 1e9))
            )
        else:
            global_time = 0.0

        return local_time + global_time


class ButterflyAllReduce(AllReduceOp):
    """Butterfly AllReduce pattern.

    Alternative to ring with good theoretical properties for certain topologies.
    Uses butterfly network pattern for data exchange.
    """

    @property
    def name(self) -> str:
        return "butterfly_allreduce"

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
        if all_tensors is not None:
            return self._apply_reduce(all_tensors)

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

        topology = kwargs_get_topology(context)
        log_n = math.ceil(math.log2(max(n, 2)))
        avg_bw = topology.avg_bandwidth()
        avg_lat = topology.avg_latency()

        # Butterfly has log(n) stages, each exchanging half the data
        transfer_time = tensor_size_bytes * 8 / (avg_bw * 1e9)
        return log_n * (avg_lat / 1000 + transfer_time / 2)


class DirectAllReduce(AllReduceOp):
    """Direct AllReduce for small groups.

    All participants send to coordinator, which reduces and broadcasts.
    Simple but bandwidth-intensive at root.
    """

    @property
    def name(self) -> str:
        return "direct_allreduce"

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
        if all_tensors is not None:
            return self._apply_reduce(all_tensors)

        _require_simulation(op_name=self.name)

    def estimate_time(
        self,
        tensor_size_bytes: int,
        context: CollectiveContext,
    ) -> float:
        n = context.world_size
        if n <= 1:
            return 0.0

        topology = kwargs_get_topology(context)
        avg_bw = topology.avg_bandwidth()
        avg_lat = topology.avg_latency()

        # All send to root (n-1 parallel), root broadcasts (n-1 parallel)
        # But root is bottleneck, so time is 2 * (n-1) * per_transfer
        transfer_time = tensor_size_bytes * 8 / (avg_bw * 1e9)
        return 2 * (avg_lat / 1000 + (n - 1) * transfer_time)


# Registry of available allreduce algorithms
ALLREDUCE_ALGORITHMS: dict[str, type[AllReduceOp]] = {
    "ring": RingAllReduce,
    "tree": TreeAllReduce,
    "recursive_halving_doubling": RecursiveHalvingDoublingAllReduce,
    "hierarchical": HierarchicalAllReduce,
    "butterfly": ButterflyAllReduce,
    "direct": DirectAllReduce,
}


def kwargs_get_topology(context: CollectiveContext) -> NetworkTopology:
    """Get or create topology from context."""
    return NetworkTopology.from_participants(context.participants)


def create_allreduce(
    algorithm: str = "ring",
    reduce_op: ReduceOp = ReduceOp.SUM,
    **kwargs: Any,
) -> AllReduceOp:
    """Create an AllReduce operation with specified algorithm.

    Args:
        algorithm: Algorithm name (ring, tree, hierarchical, etc.)
        reduce_op: Reduction operation (sum, avg, min, max, product)
        **kwargs: Algorithm-specific parameters

    Returns:
        Configured AllReduce operation
    """
    if algorithm not in ALLREDUCE_ALGORITHMS:
        available = ", ".join(ALLREDUCE_ALGORITHMS.keys())
        raise ValueError(f"Unknown allreduce algorithm '{algorithm}'. Available: {available}")

    cls = ALLREDUCE_ALGORITHMS[algorithm]
    if algorithm == "hierarchical":
        local_size = kwargs.get("local_size", 8)
        return cls(reduce_op=reduce_op, local_size=local_size)
    if algorithm == "tree":
        branching_factor = kwargs.get("branching_factor", 2)
        return cls(reduce_op=reduce_op, branching_factor=branching_factor)
    if hasattr(cls, "__init__") and "reduce_op" in cls.__init__.__code__.co_varnames:
        return cls(reduce_op=reduce_op)
    return cls()


def select_allreduce_algorithm(
    tensor_size_bytes: int,
    topology: NetworkTopology,
) -> str:
    """Select optimal allreduce algorithm based on tensor size and topology.

    Args:
        tensor_size_bytes: Size of tensor in bytes
        topology: Network topology

    Returns:
        Name of recommended algorithm
    """
    return select_optimal_algorithm(
        tensor_size_bytes,
        topology,
        available_algorithms=list(ALLREDUCE_ALGORITHMS.keys()),
    )
