"""Contract tests for hub-side CheckpointService.

All four RPCs (`SaveCheckpoint`, `LoadCheckpoint`, `ListCheckpoints`,
`DeleteCheckpoint`) are hub-side stubs and must raise ``NotImplementedError``
— real checkpointing flows through ``DistributedCheckpointer`` on the
trainer side, which drives per-worker ``ComputeService.SaveCheckpointShard``
RPCs directly. See audit item #11 in
``plan/thoughts/claimed_vs_wired_audit.md`` for context.

These tests lock the raise-instead-of-silent-stub contract so a future
implementer can't accidentally reintroduce a fake response (the previous
implementation returned ``sha256:mock`` as a shard checksum).
"""

from __future__ import annotations

from absl.testing import absltest

from distensor.hub.services.checkpoint import CheckpointServiceImpl
from distensor.proto.checkpoint_pb2 import (
    DeleteCheckpointRequest,
    ListCheckpointsRequest,
    LoadCheckpointRequest,
    SaveCheckpointRequest,
)


class CheckpointServiceContractTest(absltest.TestCase):
    """All hub CheckpointService RPCs must raise NotImplementedError."""

    def setUp(self) -> None:
        self.service = CheckpointServiceImpl()

    def test_save_checkpoint_raises(self) -> None:
        with self.assertRaises(NotImplementedError) as cm:
            self.service.SaveCheckpoint(SaveCheckpointRequest(), context=None)
        self.assertIn("DistributedCheckpointer", str(cm.exception))

    def test_load_checkpoint_raises(self) -> None:
        with self.assertRaises(NotImplementedError) as cm:
            self.service.LoadCheckpoint(LoadCheckpointRequest(), context=None)
        self.assertIn("load_distributed", str(cm.exception))

    def test_list_checkpoints_raises(self) -> None:
        with self.assertRaises(NotImplementedError):
            self.service.ListCheckpoints(ListCheckpointsRequest(), context=None)

    def test_delete_checkpoint_raises(self) -> None:
        with self.assertRaises(NotImplementedError):
            self.service.DeleteCheckpoint(DeleteCheckpointRequest(), context=None)


if __name__ == "__main__":
    absltest.main()
