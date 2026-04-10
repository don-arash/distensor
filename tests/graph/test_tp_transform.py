"""Tests for ``distensor.graph.tp_transform``."""

from __future__ import annotations

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.graph.tp_transform import (
    apply_tp_sharding,
    make_stage_target_to_param_name,
)
from distensor.graph.tracer import trace_model
from distensor.nn.sharding.spec import Replicate, Shard, ShardingSpec
from distensor.training.stage_compiler import _StageModule


def _build_traced(linear: nn.Linear) -> torch.fx.GraphModule:
    return trace_model(_StageModule([linear]))


class ColumnParallelTest(absltest.TestCase):
    """Shard(dim=0) — column-parallel: shard along output dim, then AllGather."""

    def test_shards_weight_and_inserts_allgather(self) -> None:
        torch.manual_seed(0)
        linear = nn.Linear(8, 16)
        gm = _build_traced(linear)

        spec = ShardingSpec({"layer.weight": Shard(dim=0)})
        translate = make_stage_target_to_param_name(("layer",))
        apply_tp_sharding(gm, spec, tp_rank=0, tp_degree=2, target_to_param_name=translate)

        sharded = gm.get_submodule("stage_children.0")
        self.assertEqual(sharded.weight.shape, (8, 8))  # out=16/2=8
        self.assertEqual(sharded.bias.shape, (8,))

        call_fn_names = [
            n.target.__name__ for n in gm.graph.nodes if n.op == "call_function"
        ]
        self.assertIn("tp_allgather", call_fn_names)
        self.assertNotIn("tp_allreduce", call_fn_names)

    def test_two_ranks_concat_to_full_output(self) -> None:
        """Markers are no-ops, so concatenating both ranks reproduces full output."""
        torch.manual_seed(0)
        linear = nn.Linear(8, 16)
        original_out = linear(torch.randn(2, 8))
        x = torch.randn(2, 8)
        expected = linear(x)

        spec = ShardingSpec({"layer.weight": Shard(dim=0)})
        translate = make_stage_target_to_param_name(("layer",))

        rank_outputs = []
        for tp_rank in range(2):
            rank_linear = nn.Linear(8, 16)
            rank_linear.load_state_dict(linear.state_dict())
            gm = _build_traced(rank_linear)
            apply_tp_sharding(
                gm, spec, tp_rank=tp_rank, tp_degree=2, target_to_param_name=translate
            )
            rank_outputs.append(gm(x))

        combined = torch.cat(rank_outputs, dim=-1)
        self.assertTrue(torch.allclose(combined, expected, atol=1e-5))
        # Sanity: the original_out reference computation matched the linear.
        self.assertEqual(original_out.shape, (2, 16))


class RowParallelTest(absltest.TestCase):
    """Shard(dim=1) — row-parallel: shard along input dim, then AllReduce."""

    def test_shards_weight_and_inserts_allreduce(self) -> None:
        torch.manual_seed(0)
        linear = nn.Linear(8, 16)
        gm = _build_traced(linear)

        spec = ShardingSpec({"layer.weight": Shard(dim=1)})
        translate = make_stage_target_to_param_name(("layer",))
        apply_tp_sharding(gm, spec, tp_rank=0, tp_degree=2, target_to_param_name=translate)

        sharded = gm.get_submodule("stage_children.0")
        self.assertEqual(sharded.weight.shape, (16, 4))  # in=8/2=4
        self.assertEqual(sharded.bias.shape, (16,))

        call_fn_names = [
            n.target.__name__ for n in gm.graph.nodes if n.op == "call_function"
        ]
        self.assertIn("tp_allreduce", call_fn_names)
        self.assertNotIn("tp_allgather", call_fn_names)

    def test_two_ranks_sum_to_full_output(self) -> None:
        """Markers are no-ops, so summing both ranks reproduces full output.

        Row-parallel takes a sharded input (each rank only sees its slice
        of the input feature dim), so we split ``x`` along dim=-1 manually
        — that's what the upstream column-parallel layer would produce.
        Bias is divided by tp_degree on each rank so the post-sum total
        equals the original bias exactly once.
        """
        torch.manual_seed(0)
        linear = nn.Linear(8, 16)
        x = torch.randn(2, 8)
        expected = linear(x)
        x_chunks = x.chunk(2, dim=-1)

        spec = ShardingSpec({"layer.weight": Shard(dim=1)})
        translate = make_stage_target_to_param_name(("layer",))

        rank_outputs = []
        for tp_rank in range(2):
            rank_linear = nn.Linear(8, 16)
            rank_linear.load_state_dict(linear.state_dict())
            gm = _build_traced(rank_linear)
            apply_tp_sharding(
                gm, spec, tp_rank=tp_rank, tp_degree=2, target_to_param_name=translate
            )
            rank_outputs.append(gm(x_chunks[tp_rank]))

        summed = sum(rank_outputs)
        self.assertTrue(torch.allclose(summed, expected, atol=1e-5))


class ReplicateAndNoOpTest(absltest.TestCase):
    def test_replicate_does_not_shard(self) -> None:
        linear = nn.Linear(8, 16)
        gm = _build_traced(linear)
        spec = ShardingSpec({"layer.weight": Replicate()})
        translate = make_stage_target_to_param_name(("layer",))
        apply_tp_sharding(gm, spec, tp_rank=0, tp_degree=2, target_to_param_name=translate)

        sharded = gm.get_submodule("stage_children.0")
        self.assertEqual(sharded.weight.shape, (16, 8))  # unchanged
        call_fn_names = [n.target for n in gm.graph.nodes if n.op == "call_function"]
        self.assertEqual(call_fn_names, [])

    def test_tp_degree_one_is_noop(self) -> None:
        linear = nn.Linear(8, 16)
        gm = _build_traced(linear)
        spec = ShardingSpec({"layer.weight": Shard(dim=0)})
        translate = make_stage_target_to_param_name(("layer",))
        apply_tp_sharding(gm, spec, tp_rank=0, tp_degree=1, target_to_param_name=translate)

        sharded = gm.get_submodule("stage_children.0")
        self.assertEqual(sharded.weight.shape, (16, 8))  # unchanged


class TargetToParamNameTest(absltest.TestCase):
    def test_translates_indexed_children(self) -> None:
        translate = make_stage_target_to_param_name(("blocks.0", "blocks.1"))
        self.assertEqual(
            translate("stage_children.0.attn.q_proj"), "blocks.0.attn.q_proj"
        )
        self.assertEqual(
            translate("stage_children.1.mlp.down_proj"), "blocks.1.mlp.down_proj"
        )

    def test_passes_through_non_stage_targets(self) -> None:
        translate = make_stage_target_to_param_name(("blocks.0",))
        self.assertEqual(translate("other.path"), "other.path")
        self.assertEqual(translate("stage_children.99.x"), "stage_children.99.x")


if __name__ == "__main__":
    absltest.main()
