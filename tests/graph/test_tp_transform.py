"""Tests for ``distensor.graph.tp_transform``."""

from __future__ import annotations

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.graph.tp_transform import apply_tp_sharding
from distensor.graph.tracer import trace_model
from distensor.nn.sharding.spec import Replicate, Shard, ShardingSpec


class _LinearWrapper(nn.Module):
    """Tiny wrapper so the FX trace produces a ``call_module`` node for the
    inner Linear (tracing a bare ``nn.Linear`` inlines it as
    ``get_attr`` + ``F.linear``)."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.layer = linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


def _build_traced(linear: nn.Linear) -> torch.fx.GraphModule:
    return trace_model(_LinearWrapper(linear))


def _identity(target: str) -> str:
    return target


class ColumnParallelTest(absltest.TestCase):
    """Shard(dim=0) — column-parallel: shard along output dim, then AllGather."""

    def test_shards_weight_and_inserts_allgather(self) -> None:
        torch.manual_seed(0)
        linear = nn.Linear(8, 16)
        gm = _build_traced(linear)

        spec = ShardingSpec({"layer.weight": Shard(dim=0)})
        apply_tp_sharding(gm, spec, tp_rank=0, tp_degree=2, target_to_param_name=_identity)

        sharded = gm.get_submodule("layer")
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
        x = torch.randn(2, 8)
        expected = linear(x)

        spec = ShardingSpec({"layer.weight": Shard(dim=0)})

        rank_outputs = []
        for tp_rank in range(2):
            rank_linear = nn.Linear(8, 16)
            rank_linear.load_state_dict(linear.state_dict())
            gm = _build_traced(rank_linear)
            apply_tp_sharding(
                gm, spec, tp_rank=tp_rank, tp_degree=2, target_to_param_name=_identity
            )
            rank_outputs.append(gm(x))

        combined = torch.cat(rank_outputs, dim=-1)
        self.assertTrue(torch.allclose(combined, expected, atol=1e-5))


class RowParallelTest(absltest.TestCase):
    """Shard(dim=1) — row-parallel: shard along input dim, then AllReduce."""

    def test_shards_weight_and_inserts_allreduce(self) -> None:
        torch.manual_seed(0)
        linear = nn.Linear(8, 16)
        gm = _build_traced(linear)

        spec = ShardingSpec({"layer.weight": Shard(dim=1)})
        apply_tp_sharding(gm, spec, tp_rank=0, tp_degree=2, target_to_param_name=_identity)

        sharded = gm.get_submodule("layer")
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

        rank_outputs = []
        for tp_rank in range(2):
            rank_linear = nn.Linear(8, 16)
            rank_linear.load_state_dict(linear.state_dict())
            gm = _build_traced(rank_linear)
            apply_tp_sharding(
                gm, spec, tp_rank=tp_rank, tp_degree=2, target_to_param_name=_identity
            )
            rank_outputs.append(gm(x_chunks[tp_rank]))

        summed = sum(rank_outputs)
        self.assertTrue(torch.allclose(summed, expected, atol=1e-5))


class ReplicateAndNoOpTest(absltest.TestCase):
    def test_replicate_does_not_shard(self) -> None:
        linear = nn.Linear(8, 16)
        gm = _build_traced(linear)
        spec = ShardingSpec({"layer.weight": Replicate()})
        apply_tp_sharding(gm, spec, tp_rank=0, tp_degree=2, target_to_param_name=_identity)

        sharded = gm.get_submodule("layer")
        self.assertEqual(sharded.weight.shape, (16, 8))  # unchanged
        call_fn_names = [n.target for n in gm.graph.nodes if n.op == "call_function"]
        self.assertEqual(call_fn_names, [])

    def test_tp_degree_one_is_noop(self) -> None:
        linear = nn.Linear(8, 16)
        gm = _build_traced(linear)
        spec = ShardingSpec({"layer.weight": Shard(dim=0)})
        apply_tp_sharding(gm, spec, tp_rank=0, tp_degree=1, target_to_param_name=_identity)

        sharded = gm.get_submodule("layer")
        self.assertEqual(sharded.weight.shape, (16, 8))  # unchanged


if __name__ == "__main__":
    absltest.main()
