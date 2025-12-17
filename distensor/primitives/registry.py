"""Registry for custom collective operations.

Enables users to register custom collective implementations that can be
used by the distributed training system.
"""

from typing import Any, TypeVar

from distensor.core.exceptions import ConfigurationError
from distensor.primitives.base import (
    AllGatherOp,
    AllReduceOp,
    BroadcastOp,
    CollectiveOp,
    GatherOp,
    ReduceScatterOp,
    ScatterOp,
)

T = TypeVar("T", bound=CollectiveOp)

# Global registries for each collective type
_ALLREDUCE_REGISTRY: dict[str, type[AllReduceOp]] = {}
_ALLGATHER_REGISTRY: dict[str, type[AllGatherOp]] = {}
_SCATTER_REGISTRY: dict[str, type[ScatterOp]] = {}
_BROADCAST_REGISTRY: dict[str, type[BroadcastOp]] = {}
_REDUCESCATTER_REGISTRY: dict[str, type[ReduceScatterOp]] = {}
_GATHER_REGISTRY: dict[str, type[GatherOp]] = {}

# Combined registry for all collective types
_COLLECTIVE_REGISTRY: dict[str, type[CollectiveOp]] = {}


class CollectiveRegistrationError(ConfigurationError):
    """Error during collective registration."""


def register_collective(name: str) -> type[T]:
    """Decorator to register a custom collective operation.

    The collective type is inferred from the base class (AllReduceOp,
    AllGatherOp, etc.). The registered name can be used in ParallelConfig.

    Example:
        @ds.register_collective("my_allreduce")
        class MyAllReduce(AllReduceOp):
            def execute(self, tensor, context, **kwargs):
                # Custom implementation
                ...

            def estimate_time(self, tensor_size, context):
                ...

    Args:
        name: Unique name for the collective operation

    Returns:
        Decorator function that registers the class

    Raises:
        CollectiveRegistrationError: If name is already registered
    """

    def decorator(cls: type[T]) -> type[T]:
        _register_class(name, cls)
        return cls

    return decorator


def _register_class(name: str, cls: type[CollectiveOp]) -> None:
    """Internal function to register a collective class."""
    if name in _COLLECTIVE_REGISTRY:
        existing = _COLLECTIVE_REGISTRY[name]
        raise CollectiveRegistrationError(
            f"Collective '{name}' already registered by {existing.__name__}",
            {"name": name, "existing": existing.__name__, "new": cls.__name__},
        )

    # Register in type-specific registry
    if issubclass(cls, AllReduceOp):
        _ALLREDUCE_REGISTRY[name] = cls
    elif issubclass(cls, AllGatherOp):
        _ALLGATHER_REGISTRY[name] = cls
    elif issubclass(cls, ScatterOp):
        _SCATTER_REGISTRY[name] = cls
    elif issubclass(cls, BroadcastOp):
        _BROADCAST_REGISTRY[name] = cls
    elif issubclass(cls, ReduceScatterOp):
        _REDUCESCATTER_REGISTRY[name] = cls
    elif issubclass(cls, GatherOp):
        _GATHER_REGISTRY[name] = cls
    else:
        raise CollectiveRegistrationError(
            f"Class {cls.__name__} must inherit from a specific collective base class",
            {"class": cls.__name__, "bases": [b.__name__ for b in cls.__bases__]},
        )

    # Also add to combined registry
    _COLLECTIVE_REGISTRY[name] = cls


def register_allreduce(name: str, cls: type[AllReduceOp]) -> None:
    """Register an AllReduce implementation.

    Args:
        name: Unique name for the allreduce
        cls: AllReduceOp subclass
    """
    if not issubclass(cls, AllReduceOp):
        raise CollectiveRegistrationError(
            f"Class {cls.__name__} must inherit from AllReduceOp",
            {"class": cls.__name__},
        )
    _register_class(name, cls)


def register_allgather(name: str, cls: type[AllGatherOp]) -> None:
    """Register an AllGather implementation.

    Args:
        name: Unique name for the allgather
        cls: AllGatherOp subclass
    """
    if not issubclass(cls, AllGatherOp):
        raise CollectiveRegistrationError(
            f"Class {cls.__name__} must inherit from AllGatherOp",
            {"class": cls.__name__},
        )
    _register_class(name, cls)


def register_scatter(name: str, cls: type[ScatterOp]) -> None:
    """Register a Scatter implementation.

    Args:
        name: Unique name for the scatter
        cls: ScatterOp subclass
    """
    if not issubclass(cls, ScatterOp):
        raise CollectiveRegistrationError(
            f"Class {cls.__name__} must inherit from ScatterOp",
            {"class": cls.__name__},
        )
    _register_class(name, cls)


def register_broadcast(name: str, cls: type[BroadcastOp]) -> None:
    """Register a Broadcast implementation.

    Args:
        name: Unique name for the broadcast
        cls: BroadcastOp subclass
    """
    if not issubclass(cls, BroadcastOp):
        raise CollectiveRegistrationError(
            f"Class {cls.__name__} must inherit from BroadcastOp",
            {"class": cls.__name__},
        )
    _register_class(name, cls)


def register_reducescatter(name: str, cls: type[ReduceScatterOp]) -> None:
    """Register a ReduceScatter implementation.

    Args:
        name: Unique name for the reducescatter
        cls: ReduceScatterOp subclass
    """
    if not issubclass(cls, ReduceScatterOp):
        raise CollectiveRegistrationError(
            f"Class {cls.__name__} must inherit from ReduceScatterOp",
            {"class": cls.__name__},
        )
    _register_class(name, cls)


def get_collective(name: str) -> type[CollectiveOp]:
    """Get a registered collective by name.

    Args:
        name: Name of the registered collective

    Returns:
        The registered collective class

    Raises:
        ConfigurationError: If collective not found
    """
    if name not in _COLLECTIVE_REGISTRY:
        available = list(_COLLECTIVE_REGISTRY.keys())
        raise ConfigurationError(
            f"Collective '{name}' not registered",
            {"name": name, "available": available},
        )
    return _COLLECTIVE_REGISTRY[name]


def get_allreduce(name: str) -> type[AllReduceOp]:
    """Get a registered AllReduce by name.

    Args:
        name: Name of the registered allreduce

    Returns:
        The registered AllReduceOp class

    Raises:
        ConfigurationError: If not found
    """
    # Check custom registry first
    if name in _ALLREDUCE_REGISTRY:
        return _ALLREDUCE_REGISTRY[name]

    # Fall back to built-in algorithms
    from distensor.primitives.allreduce import ALLREDUCE_ALGORITHMS

    if name in ALLREDUCE_ALGORITHMS:
        return ALLREDUCE_ALGORITHMS[name]

    available = list(_ALLREDUCE_REGISTRY.keys()) + list(ALLREDUCE_ALGORITHMS.keys())
    raise ConfigurationError(
        f"AllReduce '{name}' not found",
        {"name": name, "available": available},
    )


def get_allgather(name: str) -> type[AllGatherOp]:
    """Get a registered AllGather by name."""
    if name in _ALLGATHER_REGISTRY:
        return _ALLGATHER_REGISTRY[name]

    from distensor.primitives.allgather import ALLGATHER_ALGORITHMS

    if name in ALLGATHER_ALGORITHMS:
        return ALLGATHER_ALGORITHMS[name]

    available = list(_ALLGATHER_REGISTRY.keys()) + list(ALLGATHER_ALGORITHMS.keys())
    raise ConfigurationError(
        f"AllGather '{name}' not found",
        {"name": name, "available": available},
    )


def get_scatter(name: str) -> type[ScatterOp]:
    """Get a registered Scatter by name."""
    if name in _SCATTER_REGISTRY:
        return _SCATTER_REGISTRY[name]

    from distensor.primitives.scatter import SCATTER_ALGORITHMS

    if name in SCATTER_ALGORITHMS:
        return SCATTER_ALGORITHMS[name]

    available = list(_SCATTER_REGISTRY.keys()) + list(SCATTER_ALGORITHMS.keys())
    raise ConfigurationError(
        f"Scatter '{name}' not found",
        {"name": name, "available": available},
    )


def get_broadcast(name: str) -> type[BroadcastOp]:
    """Get a registered Broadcast by name."""
    if name in _BROADCAST_REGISTRY:
        return _BROADCAST_REGISTRY[name]

    from distensor.primitives.scatter import BROADCAST_ALGORITHMS

    if name in BROADCAST_ALGORITHMS:
        return BROADCAST_ALGORITHMS[name]

    available = list(_BROADCAST_REGISTRY.keys()) + list(BROADCAST_ALGORITHMS.keys())
    raise ConfigurationError(
        f"Broadcast '{name}' not found",
        {"name": name, "available": available},
    )


def get_reducescatter(name: str) -> type[ReduceScatterOp]:
    """Get a registered ReduceScatter by name."""
    if name in _REDUCESCATTER_REGISTRY:
        return _REDUCESCATTER_REGISTRY[name]

    from distensor.primitives.reducescatter import REDUCESCATTER_ALGORITHMS

    if name in REDUCESCATTER_ALGORITHMS:
        return REDUCESCATTER_ALGORITHMS[name]

    available = list(_REDUCESCATTER_REGISTRY.keys()) + list(REDUCESCATTER_ALGORITHMS.keys())
    raise ConfigurationError(
        f"ReduceScatter '{name}' not found",
        {"name": name, "available": available},
    )


def list_collectives() -> list[str]:
    """List all registered collective names.

    Returns:
        List of registered collective names
    """
    return list(_COLLECTIVE_REGISTRY.keys())


def list_allreduce_algorithms() -> list[str]:
    """List all available AllReduce algorithms (built-in + custom).

    Returns:
        List of algorithm names
    """
    from distensor.primitives.allreduce import ALLREDUCE_ALGORITHMS

    return list(set(_ALLREDUCE_REGISTRY.keys()) | set(ALLREDUCE_ALGORITHMS.keys()))


def list_allgather_algorithms() -> list[str]:
    """List all available AllGather algorithms."""
    from distensor.primitives.allgather import ALLGATHER_ALGORITHMS

    return list(set(_ALLGATHER_REGISTRY.keys()) | set(ALLGATHER_ALGORITHMS.keys()))


def list_scatter_algorithms() -> list[str]:
    """List all available Scatter algorithms."""
    from distensor.primitives.scatter import SCATTER_ALGORITHMS

    return list(set(_SCATTER_REGISTRY.keys()) | set(SCATTER_ALGORITHMS.keys()))


def list_broadcast_algorithms() -> list[str]:
    """List all available Broadcast algorithms."""
    from distensor.primitives.scatter import BROADCAST_ALGORITHMS

    return list(set(_BROADCAST_REGISTRY.keys()) | set(BROADCAST_ALGORITHMS.keys()))


def list_reducescatter_algorithms() -> list[str]:
    """List all available ReduceScatter algorithms."""
    from distensor.primitives.reducescatter import REDUCESCATTER_ALGORITHMS

    return list(set(_REDUCESCATTER_REGISTRY.keys()) | set(REDUCESCATTER_ALGORITHMS.keys()))


def clear_registry() -> None:
    """Clear all custom registrations.

    Useful for testing. Does not affect built-in algorithms.
    """
    _ALLREDUCE_REGISTRY.clear()
    _ALLGATHER_REGISTRY.clear()
    _SCATTER_REGISTRY.clear()
    _BROADCAST_REGISTRY.clear()
    _REDUCESCATTER_REGISTRY.clear()
    _GATHER_REGISTRY.clear()
    _COLLECTIVE_REGISTRY.clear()


def create_collective_from_config(
    collective_type: str,
    algorithm: str,
    **kwargs: Any,
) -> CollectiveOp:
    """Create a collective operation from configuration.

    Args:
        collective_type: Type of collective (allreduce, allgather, etc.)
        algorithm: Algorithm name
        **kwargs: Algorithm-specific parameters

    Returns:
        Configured collective operation

    Raises:
        ConfigurationError: If type or algorithm not found
    """
    match collective_type:
        case "allreduce":
            from distensor.primitives.allreduce import create_allreduce

            return create_allreduce(algorithm, **kwargs)
        case "allgather":
            from distensor.primitives.allgather import create_allgather

            return create_allgather(algorithm, **kwargs)
        case "scatter":
            from distensor.primitives.scatter import create_scatter

            return create_scatter(algorithm, **kwargs)
        case "broadcast":
            from distensor.primitives.scatter import create_broadcast

            return create_broadcast(algorithm, **kwargs)
        case "reducescatter":
            from distensor.primitives.reducescatter import create_reducescatter

            return create_reducescatter(algorithm, **kwargs)
        case _:
            raise ConfigurationError(
                f"Unknown collective type '{collective_type}'",
                {
                    "type": collective_type,
                    "available": [
                        "allreduce",
                        "allgather",
                        "scatter",
                        "broadcast",
                        "reducescatter",
                    ],
                },
            )
