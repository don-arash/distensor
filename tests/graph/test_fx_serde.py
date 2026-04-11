"""Tests for FX graph serialization and deserialization."""

import io

import torch
import torch.nn as nn
import torch.nn.functional as F
from absl.testing import absltest

from distensor.graph.fx_serde import (
    deserialize_fx_stage,
    serialize_stage_as_fx,
)
from distensor.graph.tracer import trace_model


class ResidualBlock(nn.Module):
    """Block with residual connection — not capturable by Sequential."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.linear = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.linear(self.norm(x))


class MiniTransformerBlock(nn.Module):
    """Minimal transformer block with residuals and functional activations."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp_up = nn.Linear(dim, dim * 4)
        self.mlp_down = nn.Linear(dim * 4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention path (simplified: linear projection + residual)
        h = x + self.attn_proj(self.norm1(x))
        # MLP path with GELU activation + residual
        h = h + self.mlp_down(F.gelu(self.mlp_up(self.norm2(h))))
        return h


class TestFXSerdeRoundTrip(absltest.TestCase):
    """Serialize → deserialize → verify identical output."""

    def _assert_output_matches(
        self, original: nn.Module, rebuilt: nn.Module, input_tensor: torch.Tensor
    ) -> None:
        original.eval()
        rebuilt.eval()
        with torch.no_grad():
            expected = original(input_tensor)
            actual = rebuilt(input_tensor)
        self.assertTrue(
            torch.allclose(expected, actual, atol=1e-6),
            f"Output mismatch: max diff = {(expected - actual).abs().max().item()}",
        )

    def test_simple_sequential(self) -> None:
        """Sequential model round-trips through FX serde."""
        model = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 8),
        )
        gm = trace_model(model)
        payload = serialize_stage_as_fx(gm)

        self.assertEqual(payload["format"], "fx_graph")
        self.assertIn("graph_nodes", payload)
        self.assertIn("module_specs", payload)

        rebuilt = deserialize_fx_stage(payload, "cpu")
        self._assert_output_matches(model, rebuilt, torch.randn(4, 16))

    def test_residual_block(self) -> None:
        """Residual connections survive FX serde (would fail with Sequential)."""
        model = ResidualBlock(32)
        gm = trace_model(model)
        payload = serialize_stage_as_fx(gm)
        rebuilt = deserialize_fx_stage(payload, "cpu")
        self._assert_output_matches(model, rebuilt, torch.randn(2, 32))

    def test_mini_transformer_block(self) -> None:
        """Transformer block with residuals + F.gelu round-trips."""
        model = MiniTransformerBlock(64)
        gm = trace_model(model)
        payload = serialize_stage_as_fx(gm)
        rebuilt = deserialize_fx_stage(payload, "cpu")
        self._assert_output_matches(model, rebuilt, torch.randn(2, 8, 64))

    def test_model_with_layernorm_and_dropout(self) -> None:
        """Mixed module types round-trip."""
        model = nn.Sequential(
            nn.Linear(16, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(p=0.1),
            nn.Linear(32, 16),
        )
        gm = trace_model(model)
        payload = serialize_stage_as_fx(gm)
        rebuilt = deserialize_fx_stage(payload, "cpu")
        self._assert_output_matches(model, rebuilt, torch.randn(4, 16))

    def test_torch_save_round_trip(self) -> None:
        """Payload survives torch.save/load with weights_only=True."""
        model = ResidualBlock(16)
        gm = trace_model(model)
        payload = serialize_stage_as_fx(gm)

        buf = io.BytesIO()
        torch.save(payload, buf)
        buf.seek(0)
        loaded = torch.load(buf, map_location="cpu", weights_only=True)

        rebuilt = deserialize_fx_stage(loaded, "cpu")
        model.eval()
        rebuilt.eval()
        x = torch.randn(2, 16)
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(x), rebuilt(x), atol=1e-6))


class TestFXSerdeDisallowedFunction(absltest.TestCase):
    """Functions outside the allowlist should be rejected."""

    def test_unknown_function_raises(self) -> None:
        """Manually crafted payload with bad target raises ValueError."""
        payload = {
            "format": "fx_graph",
            "state_dict": {},
            "module_specs": {},
            "graph_nodes": [
                {"op": "placeholder", "name": "x", "target": "x", "args": [], "kwargs": {}},
                {
                    "op": "call_function",
                    "name": "evil",
                    "target": "os.system",
                    "args": [{"__node__": "x"}],
                    "kwargs": {},
                },
                {
                    "op": "output",
                    "name": "out",
                    "target": "output",
                    "args": [{"__node__": "evil"}],
                    "kwargs": {},
                },
            ],
        }
        with self.assertRaises(ValueError) as ctx:
            deserialize_fx_stage(payload, "cpu")
        self.assertIn("allowlist", str(ctx.exception))


class TestFXShardIntegration(absltest.TestCase):
    """End-to-end: trace → serialize → load via ModelShard → forward."""

    def test_residual_model_via_shard(self) -> None:
        """ModelShard correctly loads an FX-serialized payload."""
        from distensor.node import ModelShard, ShardMetadata

        model = ResidualBlock(32)
        gm = trace_model(model)
        payload = serialize_stage_as_fx(gm)

        buf = io.BytesIO()
        torch.save(payload, buf)
        data = buf.getvalue()

        shard = ModelShard(metadata=ShardMetadata(job_id="test", stage_id=0), device="cpu")
        shard.load_from_bytes(data)

        self.assertIsNotNone(shard.module)

        model.eval()
        shard.module.eval()
        x = torch.randn(2, 32)
        with torch.no_grad():
            expected = model(x)
            actual = shard.module(x)
        self.assertTrue(torch.allclose(expected, actual, atol=1e-6))


class CallFunctionMarkerRoundTripTest(absltest.TestCase):
    """Verify call_function nodes targeting tp_ops markers round-trip."""

    def test_tp_marker_round_trip(self) -> None:
        """A graph containing tp_allreduce/tp_allgather call_function nodes
        must serialize and deserialize without losing the markers."""
        from distensor.graph.tp_ops import tp_allgather, tp_allreduce

        class Wrapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc = nn.Linear(8, 8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fc(x)

        model = Wrapper()
        gm = trace_model(model)

        # Manually inject a tp_allreduce after the linear and a tp_allgather
        # before the output, mimicking what apply_tp_sharding would do.
        linear_node = next(n for n in gm.graph.nodes if n.op == "call_module")
        with gm.graph.inserting_after(linear_node):
            ar = gm.graph.call_function(tp_allreduce, args=(linear_node,))
        linear_node.replace_all_uses_with(ar)
        ar.args = (linear_node,)

        output_node = next(n for n in gm.graph.nodes if n.op == "output")
        ret = output_node.args[0]
        with gm.graph.inserting_before(output_node):
            ag = gm.graph.call_function(tp_allgather, args=(ret,))
        output_node.args = (ag,)

        gm.graph.lint()
        gm.recompile()

        payload = serialize_stage_as_fx(gm)
        buf = io.BytesIO()
        torch.save(payload, buf)
        loaded = torch.load(io.BytesIO(buf.getvalue()), weights_only=True)
        gm2 = deserialize_fx_stage(loaded, "cpu")

        call_fn_targets = [n.target.__name__ for n in gm2.graph.nodes if n.op == "call_function"]
        self.assertIn("tp_allreduce", call_fn_targets)
        self.assertIn("tp_allgather", call_fn_targets)

        # Markers are no-ops, so round-tripped graph still produces the same
        # output as the original (single-rank, no real sharding applied).
        x = torch.randn(2, 8)
        with torch.no_grad():
            self.assertTrue(torch.allclose(gm(x), gm2(x), atol=1e-6))


if __name__ == "__main__":
    absltest.main()
