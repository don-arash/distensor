"""Communication algorithm registry.

Provides pluggable collective communication algorithms:
- ring: Ring AllReduce (bandwidth optimal)
- tree: Tree AllReduce (latency optimal for small messages)
- butterfly: Butterfly pattern (power-of-2 groups)
- direct: Direct AllReduce (small groups)
- hierarchical: Hierarchical AllReduce (mixed topologies)
- recursive_halving_doubling: Recursive halving-doubling

This is Phase 0: registries only, no runtime behavior change.
The existing primitives in distensor.primitives continue to execute;
future phases will wire algorithm selection through the plan.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class CommAlgorithmSpec:
    """Specification for a communication algorithm.

    Attributes:
        optimal_for_small_messages: Better for small message sizes.
        optimal_for_large_messages: Better for large message sizes.
        requires_power_of_2: Requires power-of-2 group size.
        supports_compression: Supports gradient compression.
    """

    optimal_for_small_messages: bool = False
    optimal_for_large_messages: bool = False
    requires_power_of_2: bool = False
    supports_compression: bool = True


class CommAlgorithm(ABC):
    """Interface for communication algorithm selection."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical name of this algorithm."""

    @property
    @abstractmethod
    def spec(self) -> CommAlgorithmSpec:
        """Algorithm specification for auto-selection."""


class RingAlgorithm(CommAlgorithm):
    """Ring AllReduce: bandwidth optimal, O(2(n-1)/n * M) data."""

    @property
    def name(self) -> str:
        return "ring"

    @property
    def spec(self) -> CommAlgorithmSpec:
        return CommAlgorithmSpec(
            optimal_for_large_messages=True,
            supports_compression=True,
        )


class TreeAlgorithm(CommAlgorithm):
    """Tree AllReduce: latency optimal for small messages."""

    @property
    def name(self) -> str:
        return "tree"

    @property
    def spec(self) -> CommAlgorithmSpec:
        return CommAlgorithmSpec(
            optimal_for_small_messages=True,
            supports_compression=True,
        )


class ButterflyAlgorithm(CommAlgorithm):
    """Butterfly AllReduce: O(log n) steps, requires power-of-2."""

    @property
    def name(self) -> str:
        return "butterfly"

    @property
    def spec(self) -> CommAlgorithmSpec:
        return CommAlgorithmSpec(
            optimal_for_small_messages=True,
            requires_power_of_2=True,
            supports_compression=True,
        )


class DirectAlgorithm(CommAlgorithm):
    """Direct AllReduce: simple gather-scatter for small groups."""

    @property
    def name(self) -> str:
        return "direct"

    @property
    def spec(self) -> CommAlgorithmSpec:
        return CommAlgorithmSpec(
            optimal_for_small_messages=True,
            supports_compression=False,  # No benefit for small groups
        )


class HierarchicalAlgorithm(CommAlgorithm):
    """Hierarchical AllReduce: intra-node then inter-node."""

    @property
    def name(self) -> str:
        return "hierarchical"

    @property
    def spec(self) -> CommAlgorithmSpec:
        return CommAlgorithmSpec(
            optimal_for_large_messages=True,
            supports_compression=True,
        )


class RecursiveHalvingDoublingAlgorithm(CommAlgorithm):
    """Recursive halving-doubling: O(log n) steps, any group size."""

    @property
    def name(self) -> str:
        return "recursive_halving_doubling"

    @property
    def spec(self) -> CommAlgorithmSpec:
        return CommAlgorithmSpec(
            optimal_for_small_messages=True,
            supports_compression=True,
        )


# Registry
_COMM_REGISTRY: dict[str, CommAlgorithm] = {
    "ring": RingAlgorithm(),
    "tree": TreeAlgorithm(),
    "butterfly": ButterflyAlgorithm(),
    "direct": DirectAlgorithm(),
    "hierarchical": HierarchicalAlgorithm(),
    "recursive_halving_doubling": RecursiveHalvingDoublingAlgorithm(),
}


def register_comm_algorithm(name: str, algorithm: CommAlgorithm) -> None:
    """Register a communication algorithm.

    Args:
        name: Algorithm name (e.g., "ring", "tree").
        algorithm: Algorithm instance.
    """
    _COMM_REGISTRY[name] = algorithm


def get_comm_algorithm(name: str) -> CommAlgorithm:
    """Get a communication algorithm by name.

    Args:
        name: Algorithm name.

    Returns:
        Algorithm instance.

    Raises:
        KeyError: If algorithm not registered.
    """
    if name not in _COMM_REGISTRY:
        available = ", ".join(sorted(_COMM_REGISTRY.keys()))
        raise KeyError(f"Unknown comm algorithm {name!r}. Available: {available}")
    return _COMM_REGISTRY[name]


def list_comm_algorithms() -> list[str]:
    """List available communication algorithm names."""
    return sorted(_COMM_REGISTRY.keys())
