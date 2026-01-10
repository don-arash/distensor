"""Synchronization module for distributed training communication patterns.

This module coordinates the three communication patterns for 4D parallel training:

1. **TP Sync** - AllReduce within tensor parallel groups during forward/backward
2. **PP Transfer** - P2P activation/gradient transfer between pipeline stages
3. **DP Sync** - AllReduce across data parallel replicas at optimizer.step()

Example:
    Create a sync coordinator for a 4D parallel configuration:

    >>> from distensor.core.config import ParallelConfig
    >>> from distensor.sync import create_sync_coordinator
    >>>
    >>> config = ParallelConfig(data_parallel=4, tensor_parallel=2, pipeline_parallel=4)
    >>> worker_ids = [f"w{i}" for i in range(config.total_workers)]
    >>> coordinator = create_sync_coordinator(worker_ids, config)
    >>> print(coordinator.summary())

    Perform TP AllReduce during forward pass:

    >>> result = coordinator.tp_allreduce(tensor, dp_rank=0, pp_stage=0)

    Synchronize gradients at optimizer.step():

    >>> synced_grads = coordinator.dp_sync_gradients(gradients, tp_rank=0, pp_stage=0)
"""

from distensor.sync.comm_backend import (
    CommBackend,
    DistributedAllReduce,
    DistributedPPTransfer,
    tensor_from_bytes,
    tensor_to_bytes,
    tensor_to_metadata,
)
from distensor.sync.coordinator import SyncCoordinator, create_sync_coordinator
from distensor.sync.dp_sync import DPSyncExecutor, create_dp_sync_executor
from distensor.sync.groups import (
    DPGroup,
    PPStage,
    TPGroup,
    WorkerPosition,
    WorkerTopology,
)
from distensor.sync.pp_transfer import (
    ActivationMetadata,
    PPTransferBuffer,
    PPTransferExecutor,
    deserialize_tensor,
    serialize_tensor,
)
from distensor.sync.ring_allgather import ring_allgather
from distensor.sync.ring_allreduce import ring_allreduce
from distensor.sync.ring_reducescatter import ring_reducescatter
from distensor.sync.tp_sync import (
    TPSyncExecutor,
    TPSyncPoint,
    count_sync_points_per_layer,
    detect_tp_sync_points,
)

__all__ = [
    "ActivationMetadata",
    "CommBackend",
    "DPGroup",
    "DPSyncExecutor",
    "DistributedAllReduce",
    "DistributedPPTransfer",
    "PPStage",
    "PPTransferBuffer",
    "PPTransferExecutor",
    "SyncCoordinator",
    "TPGroup",
    "TPSyncExecutor",
    "TPSyncPoint",
    "WorkerPosition",
    "WorkerTopology",
    "count_sync_points_per_layer",
    "create_dp_sync_executor",
    "create_sync_coordinator",
    "deserialize_tensor",
    "detect_tp_sync_points",
    "ring_allgather",
    "ring_allreduce",
    "ring_reducescatter",
    "serialize_tensor",
    "tensor_from_bytes",
    "tensor_to_bytes",
    "tensor_to_metadata",
]
