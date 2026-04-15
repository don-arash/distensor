"""Optimizer strategy registry.

Provides pluggable optimizer/state distribution strategies:
- dp: Classic data parallelism (replicated state, gradient AllReduce)
- zero1: ZeRO stage 1 (optimizer state partitioned)
- zero2: ZeRO stage 2 (optimizer state + gradients partitioned)
- zero3: ZeRO stage 3 (full sharding: params, grads, optimizer state)

This is Phase 0: registries only, no runtime behavior change.
The existing optimizer logic continues; future phases will move
ZeRO-style partitioning into these strategies.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum


class OptimizerSyncType(Enum):
    """Type of gradient synchronization for an optimizer strategy.

    Example:
        >>> from distensor.training.algorithms.optimizer import OptimizerSyncType
        >>> OptimizerSyncType.ALLREDUCE.value
        'allreduce'
    """

    ALLREDUCE = "allreduce"  # Classic DP: AllReduce gradients
    REDUCE_SCATTER = "reduce_scatter"  # ZeRO: ReduceScatter gradients
    NONE = "none"  # No sync (single worker)


@dataclass(frozen=True)
class OptimizerPlan:
    """Plan for optimizer execution.

    Attributes:
        sync_type: How gradients are synchronized.
        state_sharded: Whether optimizer state is sharded across DP replicas.
        grad_sharded: Whether gradients are sharded (ZeRO-2+).
        param_sharded: Whether parameters are sharded (ZeRO-3).

    Example:
        >>> from distensor.training.algorithms.optimizer import OptimizerPlan, OptimizerSyncType
        >>> plan = OptimizerPlan(sync_type=OptimizerSyncType.ALLREDUCE, state_sharded=False)
        >>> plan.sync_type.value
        'allreduce'
    """

    sync_type: OptimizerSyncType
    state_sharded: bool = False
    grad_sharded: bool = False
    param_sharded: bool = False


class OptimizerStrategy(ABC):
    """Interface for optimizer distribution strategies.

    Example:
        >>> from distensor.training.algorithms.optimizer import OptimizerStrategy
        >>> isinstance(OptimizerStrategy, type)
        True
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical name of this strategy.

        Example:
            >>> from distensor.training.algorithms.optimizer import ClassicDPStrategy
            >>> ClassicDPStrategy().name
            'dp'
        """

    @abstractmethod
    def plan(self, dp_degree: int) -> OptimizerPlan:
        """Generate optimizer plan for given DP degree.

        Args:
            dp_degree: Number of DP replicas.

        Returns:
            OptimizerPlan describing sync and sharding behavior.

        Example:
            >>> from distensor.training.algorithms.optimizer import ClassicDPStrategy
            >>> plan = ClassicDPStrategy().plan(dp_degree=2)
            >>> plan.sync_type.value
            'allreduce'
        """


class ClassicDPStrategy(OptimizerStrategy):
    """Classic data parallelism: AllReduce gradients, replicated state.

    Example:
        >>> from distensor.training.algorithms.optimizer import ClassicDPStrategy
        >>> ClassicDPStrategy().name
        'dp'
    """

    @property
    def name(self) -> str:
        return "dp"

    def plan(self, dp_degree: int) -> OptimizerPlan:
        if dp_degree <= 1:
            return OptimizerPlan(sync_type=OptimizerSyncType.NONE)
        return OptimizerPlan(sync_type=OptimizerSyncType.ALLREDUCE)


class ZeRO1Strategy(OptimizerStrategy):
    """ZeRO Stage 1: Optimizer state partitioned across DP replicas.

    Example:
        >>> from distensor.training.algorithms.optimizer import ZeRO1Strategy
        >>> ZeRO1Strategy().plan(dp_degree=2).state_sharded
        True
    """

    @property
    def name(self) -> str:
        return "zero1"

    def plan(self, dp_degree: int) -> OptimizerPlan:
        if dp_degree <= 1:
            return OptimizerPlan(sync_type=OptimizerSyncType.NONE)
        return OptimizerPlan(
            sync_type=OptimizerSyncType.ALLREDUCE,
            state_sharded=True,
        )


class ZeRO2Strategy(OptimizerStrategy):
    """ZeRO Stage 2: Optimizer state + gradients partitioned.

    Example:
        >>> from distensor.training.algorithms.optimizer import ZeRO2Strategy
        >>> ZeRO2Strategy().plan(dp_degree=2).grad_sharded
        True
    """

    @property
    def name(self) -> str:
        return "zero2"

    def plan(self, dp_degree: int) -> OptimizerPlan:
        if dp_degree <= 1:
            return OptimizerPlan(sync_type=OptimizerSyncType.NONE)
        return OptimizerPlan(
            sync_type=OptimizerSyncType.REDUCE_SCATTER,
            state_sharded=True,
            grad_sharded=True,
        )


class ZeRO3Strategy(OptimizerStrategy):
    """ZeRO Stage 3: Full sharding (params, grads, optimizer state).

    Example:
        >>> from distensor.training.algorithms.optimizer import ZeRO3Strategy
        >>> ZeRO3Strategy().plan(dp_degree=2).param_sharded
        True
    """

    @property
    def name(self) -> str:
        return "zero3"

    def plan(self, dp_degree: int) -> OptimizerPlan:
        if dp_degree <= 1:
            return OptimizerPlan(sync_type=OptimizerSyncType.NONE)
        return OptimizerPlan(
            sync_type=OptimizerSyncType.REDUCE_SCATTER,
            state_sharded=True,
            grad_sharded=True,
            param_sharded=True,
        )


# Registry
_OPTIMIZER_REGISTRY: dict[str, OptimizerStrategy] = {
    "dp": ClassicDPStrategy(),
    "zero1": ZeRO1Strategy(),
    "zero2": ZeRO2Strategy(),
    "zero3": ZeRO3Strategy(),
}


def register_optimizer_strategy(name: str, strategy: OptimizerStrategy) -> None:
    """Register an optimizer strategy.

    Args:
        name: Strategy name (e.g., "dp", "zero1").
        strategy: Strategy instance.

    Example:
        >>> from distensor.training.algorithms.optimizer import (
        ...     ClassicDPStrategy,
        ...     register_optimizer_strategy,
        ... )
        >>> register_optimizer_strategy("dp_custom", ClassicDPStrategy())
    """
    _OPTIMIZER_REGISTRY[name] = strategy


def get_optimizer_strategy(name: str) -> OptimizerStrategy:
    """Get an optimizer strategy by name.

    Args:
        name: Strategy name.

    Returns:
        Strategy instance.

    Raises:
        KeyError: If strategy not registered.

    Example:
        >>> from distensor.training.algorithms.optimizer import get_optimizer_strategy
        >>> get_optimizer_strategy("dp").name
        'dp'
    """
    if name not in _OPTIMIZER_REGISTRY:
        available = ", ".join(sorted(_OPTIMIZER_REGISTRY.keys()))
        raise KeyError(f"Unknown optimizer strategy {name!r}. Available: {available}")
    return _OPTIMIZER_REGISTRY[name]


def list_optimizer_strategies() -> list[str]:
    """List available optimizer strategy names.

    Example:
        >>> from distensor.training.algorithms.optimizer import list_optimizer_strategies
        >>> "dp" in list_optimizer_strategies()
        True
    """
    return sorted(_OPTIMIZER_REGISTRY.keys())
