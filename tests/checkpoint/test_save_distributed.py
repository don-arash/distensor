"""Tests for DistributedCheckpointer.save_distributed.

Focuses on the coordinate-tagging contract: when ``topology`` is supplied,
the manifest must mirror the topology; when ``topology`` is omitted, the
manifest must pick up the worker-self-reported ``(stage_id, dp_rank,
tp_rank)`` from the ``ShardLocation`` on the wire.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from absl.testing import absltest

from distensor.checkpoint.distributed import DistributedCheckpointer
from distensor.checkpoint.storage import CompressionType, LocalStorage
from distensor.hub.registry.topology import NodePosition, TopologyAssignment
from distensor.proto.checkpoint_pb2 import (
    SaveCheckpointShardResponse,
    ShardLocation,
)


class _FakeWorkerClient:
    """Minimal ``save_checkpoint_shard`` stand-in for ``save_distributed``.

    Captures the most recent request and returns a canned response
    describing a shard on disk. The response's ``ShardLocation`` carries
    whatever ``(stage_id, dp_rank, tp_rank)`` the test supplies — that's
    the value the fallback path should pick up when ``topology`` is None.
    """

    def __init__(
        self,
        *,
        path: str,
        stage_id: int,
        dp_rank: int,
        tp_rank: int,
    ) -> None:
        self.last_request = None
        self._path = path
        self._stage_id = stage_id
        self._dp_rank = dp_rank
        self._tp_rank = tp_rank
        # Write a placeholder file so the manifest filename resolves.
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(b"fake-shard")

    def save_checkpoint_shard(self, request) -> SaveCheckpointShardResponse:
        self.last_request = request
        return SaveCheckpointShardResponse(
            success=True,
            model_shard=ShardLocation(
                shard_id=self._stage_id,
                path=self._path,
                size_bytes=len(b"fake-shard"),
                checksum="sha256:deadbeef",
                stage_id=self._stage_id,
                dp_rank=self._dp_rank,
                tp_rank=self._tp_rank,
            ),
        )


class SaveDistributedTopologyTaggingTest(absltest.TestCase):
    """Manifest shards are tagged from the topology when one is supplied."""

    def test_tp_rank_from_topology_wins_over_wire(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "ckpt"
            clients = {
                "worker_a": _FakeWorkerClient(
                    path=str(ckpt_dir / "dp0_tp0_pp0" / "model_worker_a.pt"),
                    stage_id=99,  # deliberately wrong — topology should override
                    dp_rank=99,
                    tp_rank=99,
                ),
                "worker_b": _FakeWorkerClient(
                    path=str(ckpt_dir / "dp0_tp1_pp0" / "model_worker_b.pt"),
                    stage_id=99,
                    dp_rank=99,
                    tp_rank=99,
                ),
            }
            topology = TopologyAssignment(
                job_id="j",
                dp_degree=1,
                tp_degree=2,
                pp_degree=1,
                positions=[
                    NodePosition(node_id="worker_a", dp_rank=0, tp_rank=0, pp_stage=0),
                    NodePosition(node_id="worker_b", dp_rank=0, tp_rank=1, pp_stage=0),
                ],
            )
            checkpointer = DistributedCheckpointer(
                storage=LocalStorage(Path("/")), compression=CompressionType.NONE
            )
            result = checkpointer.save_distributed(
                worker_clients=clients,
                checkpoint_dir=str(ckpt_dir),
                step=1,
                topology=topology,
            )
            self.assertTrue(result.success)
            self.assertEqual(len(result.manifest.shard_files), 2)

            by_worker = {s.filename.split("/")[-2]: s for s in result.manifest.shard_files}
            self.assertEqual(by_worker["dp0_tp0_pp0"].tp_rank, 0)
            self.assertEqual(by_worker["dp0_tp1_pp0"].tp_rank, 1)
            # ModelCheckpointInfo reflects the topology degrees.
            self.assertEqual(result.manifest.model_info.tensor_parallel, 2)
            self.assertEqual(result.manifest.model_info.data_parallel, 1)


class SaveDistributedWireFallbackTest(absltest.TestCase):
    """When topology is omitted, the manifest falls back to the wire values."""

    def test_tp_rank_fallback_from_wire(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "ckpt"
            clients = {
                "worker_a": _FakeWorkerClient(
                    path=str(ckpt_dir / "worker_a" / "model_worker_a.pt"),
                    stage_id=0,
                    dp_rank=0,
                    tp_rank=0,
                ),
                "worker_b": _FakeWorkerClient(
                    path=str(ckpt_dir / "worker_b" / "model_worker_b.pt"),
                    stage_id=0,
                    dp_rank=0,
                    tp_rank=1,  # <-- the value under test
                ),
            }
            checkpointer = DistributedCheckpointer(
                storage=LocalStorage(Path("/")), compression=CompressionType.NONE
            )
            result = checkpointer.save_distributed(
                worker_clients=clients,
                checkpoint_dir=str(ckpt_dir),
                step=1,
                topology=None,
            )
            self.assertTrue(result.success)
            self.assertEqual(len(result.manifest.shard_files), 2)

            by_worker = {s.filename.split("/")[-2]: s for s in result.manifest.shard_files}
            # Crucial: the wire-reported tp_rank survives the round trip.
            self.assertEqual(by_worker["worker_a"].tp_rank, 0)
            self.assertEqual(by_worker["worker_b"].tp_rank, 1)


if __name__ == "__main__":
    absltest.main()
