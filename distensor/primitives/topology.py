"""Network topology handling for collective operations."""

from dataclasses import dataclass, field

import numpy as np

from distensor.primitives.base import Participant


@dataclass
class NetworkTopology:
    """Represents network connectivity between participants.

    Stores measured bandwidth and latency between all pairs of participants
    and provides utilities for algorithm selection and optimization.

    Attributes:
        participant_ids: Ordered list of participant worker IDs
        bandwidth_matrix: NxN matrix of bandwidth in Gbps between participants
        latency_matrix: NxN matrix of latency in ms between participants
    """

    participant_ids: list[str]
    bandwidth_matrix: np.ndarray
    latency_matrix: np.ndarray
    _ring_cache: list[int] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        n = len(self.participant_ids)
        if self.bandwidth_matrix.shape != (n, n):
            raise ValueError(
                f"bandwidth_matrix shape {self.bandwidth_matrix.shape} "
                f"doesn't match {n} participants"
            )
        if self.latency_matrix.shape != (n, n):
            raise ValueError(
                f"latency_matrix shape {self.latency_matrix.shape} "
                f"doesn't match {n} participants"
            )

    @classmethod
    def from_participants(
        cls,
        participants: list[Participant],
        default_bandwidth_gbps: float = 10.0,
        default_latency_ms: float = 1.0,
    ) -> "NetworkTopology":
        """Create topology from participant list with default connectivity.

        Args:
            participants: List of participants
            default_bandwidth_gbps: Default bandwidth between participants
            default_latency_ms: Default latency between participants

        Returns:
            NetworkTopology with uniform connectivity
        """
        n = len(participants)
        ids = [p.worker_id for p in participants]
        bandwidth = np.full((n, n), default_bandwidth_gbps, dtype=np.float64)
        latency = np.full((n, n), default_latency_ms, dtype=np.float64)

        # Self-connections have infinite bandwidth and zero latency
        np.fill_diagonal(bandwidth, np.inf)
        np.fill_diagonal(latency, 0.0)

        return cls(
            participant_ids=ids,
            bandwidth_matrix=bandwidth,
            latency_matrix=latency,
        )

    @classmethod
    def homogeneous(
        cls,
        n_participants: int,
        bandwidth_gbps: float = 10.0,
        latency_ms: float = 1.0,
    ) -> "NetworkTopology":
        """Create homogeneous topology with uniform connectivity.

        Args:
            n_participants: Number of participants
            bandwidth_gbps: Bandwidth between all participants
            latency_ms: Latency between all participants

        Returns:
            NetworkTopology with uniform connectivity
        """
        ids = [f"worker_{i}" for i in range(n_participants)]
        bandwidth = np.full((n_participants, n_participants), bandwidth_gbps, dtype=np.float64)
        latency = np.full((n_participants, n_participants), latency_ms, dtype=np.float64)

        np.fill_diagonal(bandwidth, np.inf)
        np.fill_diagonal(latency, 0.0)

        return cls(
            participant_ids=ids,
            bandwidth_matrix=bandwidth,
            latency_matrix=latency,
        )

    @property
    def n_participants(self) -> int:
        """Number of participants in the topology."""
        return len(self.participant_ids)

    def get_rank(self, worker_id: str) -> int:
        """Get rank for a worker ID."""
        return self.participant_ids.index(worker_id)

    def get_bandwidth(self, src: int, dst: int) -> float:
        """Get bandwidth in Gbps between two ranks."""
        return float(self.bandwidth_matrix[src, dst])

    def get_latency(self, src: int, dst: int) -> float:
        """Get latency in ms between two ranks."""
        return float(self.latency_matrix[src, dst])

    def min_bandwidth(self) -> float:
        """Get minimum bandwidth across all pairs (excluding self)."""
        mask = ~np.eye(self.n_participants, dtype=bool)
        return float(np.min(self.bandwidth_matrix[mask]))

    def max_latency(self) -> float:
        """Get maximum latency across all pairs (excluding self)."""
        mask = ~np.eye(self.n_participants, dtype=bool)
        return float(np.max(self.latency_matrix[mask]))

    def avg_bandwidth(self) -> float:
        """Get average bandwidth across all pairs."""
        mask = ~np.eye(self.n_participants, dtype=bool)
        return float(np.mean(self.bandwidth_matrix[mask]))

    def avg_latency(self) -> float:
        """Get average latency across all pairs."""
        mask = ~np.eye(self.n_participants, dtype=bool)
        return float(np.mean(self.latency_matrix[mask]))

    def bandwidth_variance(self) -> float:
        """Get variance in bandwidth (indicator of heterogeneity)."""
        mask = ~np.eye(self.n_participants, dtype=bool)
        return float(np.var(self.bandwidth_matrix[mask]))

    def is_homogeneous(self, tolerance: float = 0.1) -> bool:
        """Check if topology has uniform bandwidth (within tolerance)."""
        if self.n_participants <= 1:
            return True
        variance = self.bandwidth_variance()
        mean_bw = self.avg_bandwidth()
        return variance < (tolerance * mean_bw) ** 2

    def get_ring_order(self) -> list[int]:
        """Get optimal ring order minimizing total communication cost.

        For homogeneous networks, returns sequential order.
        For heterogeneous networks, uses greedy nearest-neighbor heuristic
        to minimize latency around the ring.

        Returns:
            List of ranks in optimal ring order
        """
        if self._ring_cache is not None:
            return self._ring_cache

        n = self.n_participants
        if n <= 2:
            result = list(range(n))
            object.__setattr__(self, "_ring_cache", result)
            return result

        if self.is_homogeneous():
            result = list(range(n))
            object.__setattr__(self, "_ring_cache", result)
            return result

        # Greedy nearest-neighbor for heterogeneous topology
        visited = {0}
        order = [0]

        for _ in range(n - 1):
            current = order[-1]
            best_next = -1
            best_cost = float("inf")

            for candidate in range(n):
                if candidate in visited:
                    continue
                # Cost = latency / bandwidth (lower is better)
                cost = self.latency_matrix[current, candidate] / max(
                    self.bandwidth_matrix[current, candidate], 1e-9
                )
                if cost < best_cost:
                    best_cost = cost
                    best_next = candidate

            order.append(best_next)
            visited.add(best_next)

        object.__setattr__(self, "_ring_cache", order)
        return order

    def get_tree_root(self) -> int:
        """Get optimal root for tree-based collectives.

        Selects the participant with minimum average latency to all others.

        Returns:
            Rank of optimal root
        """
        avg_latencies = self.latency_matrix.mean(axis=1)
        return int(np.argmin(avg_latencies))

    def get_tree_structure(self, root: int = 0, branching_factor: int = 2) -> dict[int, list[int]]:
        """Build tree structure for tree-based collectives.

        Args:
            root: Root rank
            branching_factor: Maximum children per node

        Returns:
            Dict mapping parent rank to list of child ranks
        """
        n = self.n_participants
        if n == 1:
            return {}

        # BFS to build tree, preferring low-latency connections
        tree: dict[int, list[int]] = {}
        assigned = {root}
        frontier = [root]

        while len(assigned) < n and frontier:
            next_frontier = []
            for parent in frontier:
                # Get unassigned nodes sorted by latency from parent
                candidates = [
                    (r, self.latency_matrix[parent, r])
                    for r in range(n)
                    if r not in assigned
                ]
                candidates.sort(key=lambda x: x[1])

                children = []
                for child, _ in candidates[:branching_factor]:
                    children.append(child)
                    assigned.add(child)
                    next_frontier.append(child)

                if children:
                    tree[parent] = children

            frontier = next_frontier

        return tree

    def estimate_ring_time(self, data_size_bytes: int) -> float:
        """Estimate time for ring allreduce in seconds.

        Args:
            data_size_bytes: Total data size in bytes

        Returns:
            Estimated time in seconds
        """
        n = self.n_participants
        if n <= 1:
            return 0.0

        ring_order = self.get_ring_order()
        chunk_size = data_size_bytes / n

        # Ring requires 2(n-1) steps
        total_time = 0.0
        for step in range(2 * (n - 1)):
            src = ring_order[step % n]
            dst = ring_order[(step + 1) % n]
            bw_gbps = self.get_bandwidth(src, dst)
            lat_ms = self.get_latency(src, dst)

            # Time = latency + transfer time
            transfer_time = chunk_size * 8 / (bw_gbps * 1e9)  # seconds
            step_time = lat_ms / 1000 + transfer_time
            total_time += step_time

        return total_time

    def estimate_tree_time(self, data_size_bytes: int) -> float:
        """Estimate time for tree allreduce in seconds.

        Args:
            data_size_bytes: Total data size in bytes

        Returns:
            Estimated time in seconds
        """
        n = self.n_participants
        if n <= 1:
            return 0.0

        root = self.get_tree_root()
        tree = self.get_tree_structure(root)

        # Calculate tree depth
        depth = 0
        level = [root]
        while level:
            depth += 1
            next_level = []
            for node in level:
                next_level.extend(tree.get(node, []))
            level = next_level

        # Tree allreduce: reduce to root (depth steps) + broadcast (depth steps)
        avg_bw = self.avg_bandwidth()
        avg_lat = self.avg_latency()

        transfer_time = data_size_bytes * 8 / (avg_bw * 1e9)
        step_time = avg_lat / 1000 + transfer_time

        return 2 * depth * step_time

    def update_measurements(
        self,
        src: int,
        dst: int,
        bandwidth_gbps: float | None = None,
        latency_ms: float | None = None,
    ) -> None:
        """Update measured connectivity between two ranks.

        Args:
            src: Source rank
            dst: Destination rank
            bandwidth_gbps: Measured bandwidth (or None to keep current)
            latency_ms: Measured latency (or None to keep current)
        """
        if bandwidth_gbps is not None:
            self.bandwidth_matrix[src, dst] = bandwidth_gbps
        if latency_ms is not None:
            self.latency_matrix[src, dst] = latency_ms
        # Invalidate ring cache
        object.__setattr__(self, "_ring_cache", None)


def select_optimal_algorithm(
    tensor_size_bytes: int,
    topology: NetworkTopology,
    available_algorithms: list[str] | None = None,
) -> str:
    """Select optimal collective algorithm based on topology and tensor size.

    Heuristics:
    - Small tensors (<1MB): Tree or Direct (latency-bound)
    - Large tensors (>1MB): Ring (bandwidth-bound)
    - Heterogeneous networks: Hierarchical
    - High latency: Tree or Butterfly

    Args:
        tensor_size_bytes: Size of tensor in bytes
        topology: Network topology
        available_algorithms: List of available algorithm names

    Returns:
        Name of recommended algorithm
    """
    if available_algorithms is None:
        available_algorithms = ["ring", "tree", "direct", "hierarchical", "butterfly"]

    n = topology.n_participants
    if n <= 1:
        return "direct"

    # For very small groups, direct is fine
    if n <= 2 and "direct" in available_algorithms:
        return "direct"

    # Small tensors are latency-bound
    if tensor_size_bytes < 1024 * 1024:  # < 1MB
        if "tree" in available_algorithms:
            return "tree"
        if "direct" in available_algorithms:
            return "direct"

    # Check for heterogeneous network
    if not topology.is_homogeneous() and "hierarchical" in available_algorithms:
        return "hierarchical"

    # High latency networks favor tree
    if topology.avg_latency() > 10.0 and "tree" in available_algorithms:  # > 10ms
        return "tree"

    # Default to ring for large tensors
    if "ring" in available_algorithms:
        return "ring"

    return available_algorithms[0]

