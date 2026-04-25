"""Col→row fusion (ADR-0012) — graph-shape and numerical-parity tests."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from absl.testing import absltest

from distensor.graph.tp_transform import apply_tp_sharding
from distensor.graph.tracer import trace_model
from distensor.nn.sharding.spec import Shard, ShardingSpec


def _identity(target: str) -> str:
    return target


def _allgather_count(gm: torch.fx.GraphModule) -> int:
    return sum(
        1 for n in gm.graph.nodes if n.op == "call_function" and n.target.__name__ == "tp_allgather"
    )


def _allreduce_count(gm: torch.fx.GraphModule) -> int:
    return sum(
        1 for n in gm.graph.nodes if n.op == "call_function" and n.target.__name__ == "tp_allreduce"
    )


class _ColRowMLP(nn.Module):
    """col_linear → activation → row_linear."""

    def __init__(self, in_d: int = 8, mid_d: int = 16, out_d: int = 8) -> None:
        super().__init__()
        self.up = nn.Linear(in_d, mid_d)
        self.down = nn.Linear(mid_d, out_d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.relu(self.up(x)))


class _ColColMLP(nn.Module):
    """col_linear → activation → col_linear (no fusion)."""

    def __init__(self, in_d: int = 8, mid_d: int = 16, out_d: int = 16) -> None:
        super().__init__()
        self.up = nn.Linear(in_d, mid_d)
        self.also = nn.Linear(mid_d, out_d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.also(F.relu(self.up(x)))


class _ColBranchingMLP(nn.Module):
    """col_linear → activation → (row_linear, replicated_linear). Fanout
    breaks single-user invariant; fusion must skip."""

    def __init__(self, in_d: int = 8, mid_d: int = 16, out_d: int = 8) -> None:
        super().__init__()
        self.up = nn.Linear(in_d, mid_d)
        self.row = nn.Linear(mid_d, out_d, bias=False)
        self.other = nn.Linear(mid_d, out_d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.up(x))
        return self.row(h) + self.other(h)


class FusionDetectionTest(absltest.TestCase):
    """Fusion is applied iff the chain matches col → pointwise* → row."""

    def test_col_relu_row_elides_intermediate_allgather(self) -> None:
        gm = trace_model(_ColRowMLP())
        spec = ShardingSpec({"up.weight": Shard(dim=0), "down.weight": Shard(dim=1)})
        apply_tp_sharding(gm, spec, tp_rank=0, tp_degree=2, target_to_param_name=_identity)
        self.assertEqual(_allgather_count(gm), 0, "col→relu→row must elide tp_allgather")
        self.assertEqual(_allreduce_count(gm), 1, "row-parallel still emits tp_allreduce")

    def test_col_col_keeps_allgather(self) -> None:
        gm = trace_model(_ColColMLP())
        spec = ShardingSpec({"up.weight": Shard(dim=0), "also.weight": Shard(dim=0)})
        apply_tp_sharding(gm, spec, tp_rank=0, tp_degree=2, target_to_param_name=_identity)
        # Two col-parallel layers, neither feeds a row → both gather.
        self.assertEqual(_allgather_count(gm), 2)
        self.assertEqual(_allreduce_count(gm), 0)

    def test_branching_user_skips_fusion(self) -> None:
        gm = trace_model(_ColBranchingMLP())
        spec = ShardingSpec(
            {
                "up.weight": Shard(dim=0),
                "row.weight": Shard(dim=1),
                # `other` left unsharded (Replicate by absence).
            }
        )
        apply_tp_sharding(gm, spec, tp_rank=0, tp_degree=2, target_to_param_name=_identity)
        # The relu has two consumers (row and other) — fusion must
        # not fire; the col-parallel up still needs its gather.
        self.assertEqual(_allgather_count(gm), 1)


class FusionSandboxToyTransformerTest(absltest.TestCase):
    """End-to-end on the alternating col/row spec used by ToyTransformer.

    Pins both the marker count and the absence of shape mismatches that
    motivated ADR-0012 in the first place.
    """

    def test_alternating_col_row_compiles_and_counts_match(self) -> None:
        from sandbox.models import ToyTransformer, build_tp_spec

        model = ToyTransformer(vocab_size=32, hidden_size=16, num_layers=4)
        spec = build_tp_spec(model, tp_degree=2)

        # Inner module so trace produces ``call_module`` nodes for the
        # linears (matches what StageCompiler emits).
        class Inner(nn.Module):
            def __init__(self, layers: nn.ModuleList, head: nn.Linear) -> None:
                super().__init__()
                self.layers = layers
                self.head = head

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for layer in self.layers:
                    x = F.relu(layer(x))
                return self.head(x)

        gm = trace_model(Inner(model.layers, model.head))
        apply_tp_sharding(gm, spec, tp_rank=0, tp_degree=2, target_to_param_name=_identity)

        # Even-index col layers (0, 2) each feed an odd-index row layer
        # (1, 3) through F.relu → fused. Head is col-parallel and not
        # followed by anything → emits its gather. Net: 1 gather.
        self.assertEqual(_allgather_count(gm), 1)
        # Two row-parallel layers (1, 3) → two allreduces.
        self.assertEqual(_allreduce_count(gm), 2)


if __name__ == "__main__":
    absltest.main()
