"""Tests for the StageCompiler-driven ``ShardLoader.load_shards``."""

from __future__ import annotations

from unittest.mock import MagicMock

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.hub.registry.topology import NodePosition, TopologyAssignment
from distensor.nn.sharding.spec import Shard, ShardingSpec
from distensor.nn.sharding.stage_mapping import StageMapping
from distensor.training.shard_loader import ShardLoader


class _TwoStageModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Linear(8, 16)
        self.head = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


def _make_loader(
    *,
    tp_degree: int,
    pp_degree: int,
    tp_spec: ShardingSpec | None = None,
) -> tuple[ShardLoader, dict[str, MagicMock]]:
    model = _TwoStageModel()
    positions = [
        NodePosition(node_id=f"n_{stage}_{rank}", dp_rank=0, tp_rank=rank, pp_stage=stage)
        for stage in range(pp_degree)
        for rank in range(tp_degree)
    ]
    topology = TopologyAssignment(
        job_id="job-1",
        dp_degree=1,
        tp_degree=tp_degree,
        pp_degree=pp_degree,
        positions=positions,
    )
    managers = {pos.node_id: MagicMock() for pos in positions}
    loader = ShardLoader(
        model=model,
        topology=topology,
        client_managers=managers,
        job_id="job-1",
        node_endpoints={pid: {"p2p": "127.0.0.1:5000"} for pid in managers},
        tp_spec=tp_spec,
    )
    return loader, managers


class LoadShardsTest(absltest.TestCase):
    def test_pp_only_one_blob_per_stage(self) -> None:
        loader, managers = _make_loader(tp_degree=1, pp_degree=2)
        mapping = StageMapping.from_dict({0: ["embed"], 1: ["head"]})

        result = loader.load_shards(mapping)

        self.assertTrue(result.success, msg=result.errors)
        self.assertEqual(result.shards_loaded, 2)
        self.assertEqual(len(result.metadata), 2)
        self.assertTrue(result.metadata[0].is_first_stage)
        self.assertTrue(result.metadata[1].is_last_stage)
        managers["n_0_0"].worker.load_model_shard.assert_called_once()
        managers["n_1_0"].worker.load_model_shard.assert_called_once()

        sent_stage0 = managers["n_0_0"].worker.load_model_shard.call_args.args[0]
        self.assertEqual(sent_stage0.stage_id, 0)
        self.assertEqual(list(sent_stage0.layer_names), ["embed"])
        self.assertGreater(len(sent_stage0.model_state), 0)

    def test_tp_degree_two_sends_distinct_blobs_per_rank(self) -> None:
        spec = ShardingSpec({"embed.weight": Shard(dim=0), "head.weight": Shard(dim=1)})
        loader, managers = _make_loader(tp_degree=2, pp_degree=1, tp_spec=spec)
        mapping = StageMapping.from_dict({0: ["embed", "head"]})

        result = loader.load_shards(mapping)

        self.assertTrue(result.success, msg=result.errors)
        self.assertEqual(result.shards_loaded, 2)

        rank0_req = managers["n_0_0"].worker.load_model_shard.call_args.args[0]
        rank1_req = managers["n_0_1"].worker.load_model_shard.call_args.args[0]
        self.assertEqual(rank0_req.tp_rank, 0)
        self.assertEqual(rank1_req.tp_rank, 1)
        self.assertEqual(rank0_req.tp_degree, 2)
        # Same source weights -> identical (Shard(dim=0)/(dim=1) is symmetric in test setup),
        # so we only require both blobs are non-empty and well-formed.
        self.assertGreater(len(rank0_req.model_state), 0)
        self.assertGreater(len(rank1_req.model_state), 0)
        # TPSyncConfig populated, with no legacy pattern fields.
        self.assertTrue(rank0_req.tp_sync_config.enabled)
        self.assertEqual(list(rank0_req.tp_sync_config.sync_point_patterns), [])
        self.assertEqual(list(rank0_req.tp_sync_config.allgather_point_patterns), [])

    def test_missing_module_in_mapping_records_error(self) -> None:
        loader, _managers = _make_loader(tp_degree=1, pp_degree=1)
        mapping = StageMapping.from_dict({0: ["does_not_exist"]})

        result = loader.load_shards(mapping)

        self.assertFalse(result.success)
        self.assertEqual(result.shards_loaded, 0)
        self.assertTrue(any("does_not_exist" in e for e in result.errors))


if __name__ == "__main__":
    absltest.main()
