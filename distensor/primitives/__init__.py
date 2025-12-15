"""Collective communication primitives for distributed training.

This module provides collective operations (AllReduce, AllGather, Scatter, etc.)
with multiple algorithm implementations optimized for different network topologies
and tensor sizes.

Example:
    Create and use an AllReduce operation:

    >>> from distensor.primitives import create_allreduce, CollectiveContext, Participant
    >>> participants = [Participant(worker_id=f"w{i}", rank=i) for i in range(4)]
    >>> context = CollectiveContext(participants=participants)
    >>> allreduce = create_allreduce("ring")
    >>> result = allreduce.execute(tensor, context)

    Register a custom collective:

    >>> from distensor.primitives import register_collective, AllReduceOp
    >>> @register_collective("my_allreduce")
    ... class MyAllReduce(AllReduceOp):
    ...     @property
    ...     def name(self) -> str:
    ...         return "my_allreduce"
    ...     def execute(self, tensor, context, **kwargs):
    ...         ...
    ...     def estimate_time(self, tensor_size, context):
    ...         ...
"""

from distensor.primitives.allgather import (
    ALLGATHER_ALGORITHMS,
    DirectAllGather,
    RecursiveHalvingAllGather,
    RingAllGather,
    TreeAllGather,
    create_allgather,
    select_allgather_algorithm,
)
from distensor.primitives.allreduce import (
    ALLREDUCE_ALGORITHMS,
    ButterflyAllReduce,
    DirectAllReduce,
    HierarchicalAllReduce,
    RecursiveHalvingDoublingAllReduce,
    RingAllReduce,
    TreeAllReduce,
    create_allreduce,
    select_allreduce_algorithm,
)
from distensor.primitives.base import (
    AllGatherOp,
    AllReduceOp,
    BroadcastOp,
    CollectiveContext,
    CollectiveOp,
    ConnectionInfo,
    DeviceInfo,
    GatherOp,
    Participant,
    ReduceOp,
    ReduceScatterOp,
    ScatterOp,
)
from distensor.primitives.compression import (
    COMPRESSORS,
    CompressedAllReduce,
    CompressedTensor,
    Compressor,
    OneBitCompressor,
    QuantizationCompressor,
    RandomKCompressor,
    TopKCompressor,
    create_compressed_allreduce,
    create_compressor,
)
from distensor.primitives.reducescatter import (
    REDUCESCATTER_ALGORITHMS,
    DirectReduceScatter,
    RecursiveHalvingReduceScatter,
    RingReduceScatter,
    create_reducescatter,
)
from distensor.primitives.registry import (
    clear_registry,
    create_collective_from_config,
    get_allgather,
    get_allreduce,
    get_broadcast,
    get_collective,
    get_reducescatter,
    get_scatter,
    list_allgather_algorithms,
    list_allreduce_algorithms,
    list_broadcast_algorithms,
    list_collectives,
    list_reducescatter_algorithms,
    list_scatter_algorithms,
    register_allgather,
    register_allreduce,
    register_broadcast,
    register_collective,
    register_reducescatter,
    register_scatter,
)
from distensor.primitives.scatter import (
    BROADCAST_ALGORITHMS,
    SCATTER_ALGORITHMS,
    DirectBroadcast,
    DirectScatter,
    RingBroadcast,
    TreeBroadcast,
    TreeScatter,
    create_broadcast,
    create_scatter,
)
from distensor.primitives.topology import (
    NetworkTopology,
    select_optimal_algorithm,
)

__all__ = [
    "ALLGATHER_ALGORITHMS",
    "ALLREDUCE_ALGORITHMS",
    "BROADCAST_ALGORITHMS",
    "COMPRESSORS",
    "REDUCESCATTER_ALGORITHMS",
    "SCATTER_ALGORITHMS",
    "AllGatherOp",
    "AllReduceOp",
    "BroadcastOp",
    "ButterflyAllReduce",
    "CollectiveContext",
    "CollectiveOp",
    "CompressedAllReduce",
    "CompressedTensor",
    "Compressor",
    "ConnectionInfo",
    "DeviceInfo",
    "DirectAllGather",
    "DirectAllReduce",
    "DirectBroadcast",
    "DirectReduceScatter",
    "DirectScatter",
    "GatherOp",
    "HierarchicalAllReduce",
    "NetworkTopology",
    "OneBitCompressor",
    "Participant",
    "QuantizationCompressor",
    "RandomKCompressor",
    "RecursiveHalvingAllGather",
    "RecursiveHalvingDoublingAllReduce",
    "RecursiveHalvingReduceScatter",
    "ReduceOp",
    "ReduceScatterOp",
    "RingAllGather",
    "RingAllReduce",
    "RingBroadcast",
    "RingReduceScatter",
    "ScatterOp",
    "TopKCompressor",
    "TreeAllGather",
    "TreeAllReduce",
    "TreeBroadcast",
    "TreeScatter",
    "clear_registry",
    "create_allgather",
    "create_allreduce",
    "create_broadcast",
    "create_collective_from_config",
    "create_compressed_allreduce",
    "create_compressor",
    "create_reducescatter",
    "create_scatter",
    "get_allgather",
    "get_allreduce",
    "get_broadcast",
    "get_collective",
    "get_reducescatter",
    "get_scatter",
    "list_allgather_algorithms",
    "list_allreduce_algorithms",
    "list_broadcast_algorithms",
    "list_collectives",
    "list_reducescatter_algorithms",
    "list_scatter_algorithms",
    "register_allgather",
    "register_allreduce",
    "register_broadcast",
    "register_collective",
    "register_reducescatter",
    "register_scatter",
    "select_allgather_algorithm",
    "select_allreduce_algorithm",
    "select_optimal_algorithm",
]

