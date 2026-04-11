"""Tests for ``distensor.training.stage_compiler``."""

from __future__ import annotations

import io

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.core.exceptions import TraceabilityError
from distensor.graph.fx_serde import deserialize_fx_stage
from distensor.graph.tracer import trace_model
from distensor.nn.sharding import Shard, ShardingSpec, StageMapping
from distensor.training.stage_compiler import (
    CompiledStage,
    StageCompiler,
    _flatten_graph_module,
)


class TinyMLP(nn.Module):
    """A small block with residual + functional activation to exercise tracing."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(torch.nn.functional.silu(self.fc1(x)))
        return self.norm(x + h)


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Linear(4, 8)
        self.blocks = nn.ModuleList([TinyMLP(8), TinyMLP(8)])
        self.head = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        for b in self.blocks:
            x = b(x)
        return self.head(x)


def _round_trip(blob: bytes) -> nn.Module:
    payload = torch.load(io.BytesIO(blob), weights_only=True)
    return deserialize_fx_stage(payload, "cpu")


class StageCompilerTest(absltest.TestCase):
    def test_single_stage_round_trip_matches_original(self) -> None:
        torch.manual_seed(0)
        model = TinyModel()
        mapping = StageMapping.from_dict(
            {0: ["embed", "blocks.0", "blocks.1", "head"]}
        )
        compiler = StageCompiler(
            model=model, stage_mapping=mapping, tp_spec=None, tp_degree=1
        )
        compiled = compiler.compile_stage(0)

        self.assertEqual(set(compiled.keys()), {0})
        self.assertIsInstance(compiled[0], CompiledStage)
        self.assertEqual(compiled[0].stage_id, 0)
        self.assertEqual(compiled[0].tp_rank, 0)
        self.assertGreater(compiled[0].param_count, 0)
        self.assertEqual(
            compiled[0].module_names, ("embed", "blocks.0", "blocks.1", "head")
        )

        gm = _round_trip(compiled[0].blob)
        x = torch.randn(2, 4)
        with torch.no_grad():
            expected = model(x)
            actual = gm(x)
        self.assertTrue(
            torch.allclose(expected, actual, atol=1e-5),
            msg=f"max diff = {(expected - actual).abs().max().item()}",
        )

    def test_multi_stage_composition(self) -> None:
        torch.manual_seed(0)
        model = TinyModel()
        mapping = StageMapping.from_dict(
            {
                0: ["embed", "blocks.0"],
                1: ["blocks.1", "head"],
            }
        )
        compiler = StageCompiler(
            model=model, stage_mapping=mapping, tp_spec=None, tp_degree=1
        )

        s0 = compiler.compile_stage(0)
        s1 = compiler.compile_stage(1)
        gm0 = _round_trip(s0[0].blob)
        gm1 = _round_trip(s1[0].blob)

        x = torch.randn(2, 4)
        with torch.no_grad():
            expected = model(x)
            actual = gm1(gm0(x))
        self.assertTrue(torch.allclose(expected, actual, atol=1e-5))

    def test_stage_with_custom_block_round_trips(self) -> None:
        """A stage that owns a custom (unregistered) block round-trips because
        the flatten pass exposes only the registered leaves."""
        torch.manual_seed(0)

        class _BlockOnly(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.block = TinyMLP(8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.block(x)

        model = _BlockOnly()
        mapping = StageMapping.from_dict({0: ["block"]})
        compiler = StageCompiler(
            model=model, stage_mapping=mapping, tp_spec=None, tp_degree=1
        )
        compiled = compiler.compile_stage(0)
        gm = _round_trip(compiled[0].blob)

        x = torch.randn(3, 8)
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(x), gm(x), atol=1e-5))

    def test_missing_module_raises(self) -> None:
        model = TinyModel()
        mapping = StageMapping.from_dict({0: ["embed", "does_not_exist"]})
        with self.assertRaises(ValueError) as ctx:
            StageCompiler(
                model=model, stage_mapping=mapping, tp_spec=None, tp_degree=1
            )
        self.assertIn("does_not_exist", str(ctx.exception))

    def test_tp_degree_zero_rejected(self) -> None:
        model = TinyModel()
        mapping = StageMapping.from_dict({0: ["embed"]})
        with self.assertRaises(ValueError):
            StageCompiler(
                model=model, stage_mapping=mapping, tp_spec=None, tp_degree=0
            )

    def test_non_traceable_model_raises(self) -> None:
        class _DynamicWrapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc = nn.Linear(4, 4)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                if x.sum() > 0:  # data-dependent control flow
                    return self.fc(x)
                return self.fc(-x)

        mapping = StageMapping.from_dict({0: ["fc"]})
        with self.assertRaises(TraceabilityError):
            StageCompiler(
                model=_DynamicWrapper(),
                stage_mapping=mapping,
                tp_spec=None,
                tp_degree=1,
            )


class StageCompilerTPTest(absltest.TestCase):
    """End-to-end TP shard compilation through StageCompiler."""

    def test_tp_degree_two_column_parallel(self) -> None:
        torch.manual_seed(0)

        class SingleLinear(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(8, 16)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.proj(x)

        model = SingleLinear()
        mapping = StageMapping.from_dict({0: ["proj"]})
        spec = ShardingSpec({"proj.weight": Shard(dim=0)})
        compiler = StageCompiler(
            model=model, stage_mapping=mapping, tp_spec=spec, tp_degree=2
        )
        compiled = compiler.compile_stage(0)
        self.assertEqual(set(compiled.keys()), {0, 1})

        x = torch.randn(2, 8)
        with torch.no_grad():
            expected = model(x)
            outputs = []
            for tp_rank in (0, 1):
                gm = _round_trip(compiled[tp_rank].blob)
                outputs.append(gm(x))
            combined = torch.cat(outputs, dim=-1)

        self.assertTrue(
            torch.allclose(combined, expected, atol=1e-5),
            msg=f"max diff = {(combined - expected).abs().max().item()}",
        )

    def test_tp_degree_two_does_not_mutate_source_model(self) -> None:
        torch.manual_seed(0)

        class SingleLinear(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(8, 16)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.proj(x)

        model = SingleLinear()
        original_shape = tuple(model.proj.weight.shape)
        mapping = StageMapping.from_dict({0: ["proj"]})
        spec = ShardingSpec({"proj.weight": Shard(dim=0)})
        compiler = StageCompiler(
            model=model, stage_mapping=mapping, tp_spec=spec, tp_degree=2
        )
        compiler.compile_stage(0)

        self.assertEqual(tuple(model.proj.weight.shape), original_shape)


class _NestedWrapper(nn.Module):
    """Tiny wrapper exposing a nested child for flatten tests."""

    def __init__(self) -> None:
        super().__init__()
        self.block = TinyMLP(8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FlattenGraphModuleTest(absltest.TestCase):
    def test_flatten_preserves_forward(self) -> None:
        torch.manual_seed(0)
        gm = trace_model(_NestedWrapper())
        flat = _flatten_graph_module(gm)

        x = torch.randn(2, 8)
        with torch.no_grad():
            self.assertTrue(torch.allclose(gm(x), flat(x), atol=1e-6))

    def test_flatten_only_top_level_children(self) -> None:
        gm = trace_model(_NestedWrapper())
        flat = _flatten_graph_module(gm)

        for name, _ in flat.named_children():
            self.assertNotIn(".", name, f"child name {name!r} contains a dot")

        # Every call_module target must reference a direct child of the new root.
        direct_children = set(dict(flat.named_children()).keys())
        for node in flat.graph.nodes:
            if node.op == "call_module":
                self.assertIn(node.target, direct_children)


if __name__ == "__main__":
    absltest.main()
