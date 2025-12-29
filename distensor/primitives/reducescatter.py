"""ReduceScatter collective implementations.

ReduceScatter combines reduction with scatter: each participant ends up
with a chunk of the reduced result. Useful for gradient reduction with
memory efficiency (e.g., ZeRO optimizer state partitioning).
"""

from typing import Any

import torch

from distensor.primitives.base import CollectiveContext, ReduceOp, ReduceScatterOp
from distensor.primitives.topology import NetworkTopology


class RingReduceScatter(ReduceScatterOp):
    """Ring-based ReduceScatter implementation.

    This is the first phase of ring allreduce. Each participant ends up
    with 1/n of the fully reduced tensor.

    Complexity: O(n-1) steps, each transferring chunk_size bytes.
    """

    @property
    def name(self) -> str:
        return "ring_reducescatter"

    @property
    def supports_async(self) -> bool:
        return True

    def execute(
        self,
        tensor: torch.Tensor,
        context: CollectiveContext,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Execute ring reduce-scatter.

        Args:
            tensor: Full tensor to reduce and scatter
            context: Collective context with participants
            **kwargs: May include 'all_tensors' for simulation mode,
                     'my_rank' for current participant rank

        Returns:
            Chunk of reduced tensor for this participant
        """
        n = context.world_size
        if n == 1:
            return tensor.clone()

        all_tensors = kwargs.get("all_tensors")
        my_rank = kwargs.get("my_rank", 0)
        scatter_dim = kwargs.get("scatter_dim", 0)

        if all_tensors is not None:
            # Reduce all tensors
            reduced = self._apply_reduce_internal(all_tensors)
            # Scatter: return chunk for my_rank
            chunks = torch.chunk(reduced, n, dim=scatter_dim)
            return chunks[my_rank].clone()

        raise NotImplementedError(
            f"{self.name} distributed execution is not implemented in distensor.primitives. "
            "Provide `all_tensors` for single-process simulation, or use distensor.sync runtime collectives."
        )

    def _apply_reduce_internal(self, tensors: list[torch.Tensor]) -> torch.Tensor:
        """Apply reduction operation to list of tensors."""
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

    def estimate_time(
        self,
        tensor_size_bytes: int,
        context: CollectiveContext,
    ) -> float:
        """Estimate ring reduce-scatter time.

        Same as ring allgather but with reduction at each step.

        Args:
            tensor_size_bytes: Size of full tensor
            context: Collective context

        Returns:
            Estimated time in seconds
        """
        n = context.world_size
        if n <= 1:
            return 0.0

        topology = NetworkTopology.from_participants(context.participants)
        ring_order = topology.get_ring_order()
        chunk_size = tensor_size_bytes / n

        total_time = 0.0
        for step in range(n - 1):
            src = ring_order[step % n]
            dst = ring_order[(step + 1) % n]
            bw_gbps = topology.get_bandwidth(src, dst)
            lat_ms = topology.get_latency(src, dst)

            transfer_time = chunk_size * 8 / (bw_gbps * 1e9)
            total_time += lat_ms / 1000 + transfer_time

        return total_time


class DirectReduceScatter(ReduceScatterOp):
    """Direct ReduceScatter for small groups.

    All participants send their chunk contributions to the owner.
    Simple but generates more network traffic.
    """

    @property
    def name(self) -> str:
        return "direct_reducescatter"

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
        my_rank = kwargs.get("my_rank", 0)
        scatter_dim = kwargs.get("scatter_dim", 0)

        if all_tensors is not None:
            reduced = self._apply_reduce_internal(all_tensors)
            chunks = torch.chunk(reduced, n, dim=scatter_dim)
            return chunks[my_rank].clone()

        raise NotImplementedError(
            f"{self.name} distributed execution is not implemented in distensor.primitives. "
            "Provide `all_tensors` for single-process simulation, or use distensor.sync runtime collectives."
        )

    def _apply_reduce_internal(self, tensors: list[torch.Tensor]) -> torch.Tensor:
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
        # Each rank receives (n-1) chunks to reduce
        transfer_time = chunk_size * 8 / (avg_bw * 1e9)
        return avg_lat / 1000 + (n - 1) * transfer_time


class RecursiveHalvingReduceScatter(ReduceScatterOp):
    """Recursive Halving ReduceScatter.

    Each step reduces with partner and keeps half the data.
    Good for power-of-2 participant counts.
    """

    @property
    def name(self) -> str:
        return "recursive_halving_reducescatter"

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
        my_rank = kwargs.get("my_rank", 0)
        scatter_dim = kwargs.get("scatter_dim", 0)

        if all_tensors is not None:
            reduced = self._apply_reduce_internal(all_tensors)
            chunks = torch.chunk(reduced, n, dim=scatter_dim)
            return chunks[my_rank].clone()

        raise NotImplementedError(
            f"{self.name} distributed execution is not implemented in distensor.primitives. "
            "Provide `all_tensors` for single-process simulation, or use distensor.sync runtime collectives."
        )

    def _apply_reduce_internal(self, tensors: list[torch.Tensor]) -> torch.Tensor:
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

        # log(n) steps, data size halves each step
        total_time = 0.0
        current_size = tensor_size_bytes
        for _ in range(log_n):
            current_size /= 2
            transfer_time = current_size * 8 / (avg_bw * 1e9)
            total_time += avg_lat / 1000 + transfer_time

        return total_time


# Registry
REDUCESCATTER_ALGORITHMS: dict[str, type[ReduceScatterOp]] = {
    "ring": RingReduceScatter,
    "direct": DirectReduceScatter,
    "recursive_halving": RecursiveHalvingReduceScatter,
}


def create_reducescatter(
    algorithm: str = "ring",
    reduce_op: ReduceOp = ReduceOp.SUM,
) -> ReduceScatterOp:
    """Create a ReduceScatter operation.

    Args:
        algorithm: Algorithm name (ring, direct, recursive_halving)
        reduce_op: Reduction operation
        **kwargs: Algorithm-specific parameters

    Returns:
        Configured ReduceScatter operation
    """
    if algorithm not in REDUCESCATTER_ALGORITHMS:
        available = ", ".join(REDUCESCATTER_ALGORITHMS.keys())
        raise ValueError(f"Unknown reducescatter algorithm '{algorithm}'. Available: {available}")

    cls = REDUCESCATTER_ALGORITHMS[algorithm]
    return cls(reduce_op=reduce_op)
