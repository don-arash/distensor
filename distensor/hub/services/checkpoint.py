"""CheckpointService implementation for hub.

Not implemented: distributed checkpointing is driven from the trainer via
``distensor.checkpoint.DistributedCheckpointer`` which coordinates worker-side
``ComputeService.SaveCheckpointShard`` RPCs. The hub-level RPCs in this
servicer exist in the proto but have no server-side implementation and will
raise ``NotImplementedError`` if called.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from distensor.proto.services_pb2_grpc import CheckpointServiceServicer

if TYPE_CHECKING:
    import grpc

    from distensor.proto.checkpoint_pb2 import (
        DeleteCheckpointRequest,
        DeleteCheckpointResponse,
        ListCheckpointsRequest,
        ListCheckpointsResponse,
        LoadCheckpointRequest,
        LoadCheckpointResponse,
        SaveCheckpointRequest,
        SaveCheckpointResponse,
    )

logger = logging.getLogger(__name__)


class CheckpointServiceImpl(CheckpointServiceServicer):
    """Hub-side CheckpointService — all RPCs unimplemented.

    Real checkpoint save/load goes through
    ``distensor.checkpoint.DistributedCheckpointer`` on the trainer side,
    which coordinates per-worker ``ComputeService.SaveCheckpointShard`` /
    ``LoadCheckpointShard`` calls. These hub RPCs are retained in the proto
    surface but not wired server-side.
    """

    def SaveCheckpoint(
        self, request: SaveCheckpointRequest, context: grpc.ServicerContext
    ) -> SaveCheckpointResponse:
        del request, context
        raise NotImplementedError(
            "Hub CheckpointService.SaveCheckpoint is not implemented. "
            "Use DistributedCheckpointer.save_distributed() (driven from the "
            "trainer), which invokes worker-side ComputeService.SaveCheckpointShard."
        )

    def LoadCheckpoint(
        self, request: LoadCheckpointRequest, context: grpc.ServicerContext
    ) -> LoadCheckpointResponse:
        del request, context
        raise NotImplementedError(
            "Hub CheckpointService.LoadCheckpoint is not implemented. "
            "Use DistributedCheckpointer.load_distributed() on the trainer side."
        )

    def ListCheckpoints(
        self, request: ListCheckpointsRequest, context: grpc.ServicerContext
    ) -> ListCheckpointsResponse:
        del request, context
        raise NotImplementedError("Hub CheckpointService.ListCheckpoints is not implemented.")

    def DeleteCheckpoint(
        self, request: DeleteCheckpointRequest, context: grpc.ServicerContext
    ) -> DeleteCheckpointResponse:
        del request, context
        raise NotImplementedError("Hub CheckpointService.DeleteCheckpoint is not implemented.")
