"""Tests for the module type registry."""

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.nn.module_registry import (
    extract_layer_spec,
    is_registered,
    reconstruct_layer,
)


class TestRegisteredTypes(absltest.TestCase):
    """Verify all expected types are registered."""

    def test_core_types_registered(self) -> None:
        for t in [
            "Linear",
            "Embedding",
            "LayerNorm",
            "ReLU",
            "GELU",
            "SiLU",
            "Dropout",
            "Conv1d",
            "Conv2d",
            "Identity",
            "BatchNorm1d",
            "BatchNorm2d",
            "GroupNorm",
            "Flatten",
            "Tanh",
            "Sigmoid",
            "LeakyReLU",
            "ELU",
            "Softmax",
        ]:
            self.assertTrue(is_registered(t), f"{t} should be registered")

    def test_rmsnorm_registered_if_available(self) -> None:
        if hasattr(nn, "RMSNorm"):
            self.assertTrue(is_registered("RMSNorm"))

    def test_unknown_type_not_registered(self) -> None:
        self.assertFalse(is_registered("MagicModule"))


class TestExtractAndReconstruct(absltest.TestCase):
    """Round-trip: extract spec from module -> reconstruct -> verify shapes."""

    def _round_trip(self, module: nn.Module, name: str = "layer") -> nn.Module:
        spec = extract_layer_spec(name, module)
        self.assertEqual(spec["name"], name)
        self.assertEqual(spec["type"], type(module).__name__)
        rebuilt = reconstruct_layer(spec)
        self.assertIsInstance(rebuilt, type(module))
        return rebuilt

    def test_linear(self) -> None:
        m = nn.Linear(16, 8, bias=False)
        r = self._round_trip(m)
        self.assertEqual(r.in_features, 16)
        self.assertEqual(r.out_features, 8)
        self.assertIsNone(r.bias)

    def test_linear_with_bias(self) -> None:
        m = nn.Linear(32, 64)
        r = self._round_trip(m)
        self.assertIsNotNone(r.bias)

    def test_embedding(self) -> None:
        m = nn.Embedding(1000, 128)
        r = self._round_trip(m)
        self.assertEqual(r.num_embeddings, 1000)
        self.assertEqual(r.embedding_dim, 128)

    def test_layernorm(self) -> None:
        m = nn.LayerNorm([64], eps=1e-6)
        r = self._round_trip(m)
        self.assertEqual(list(r.normalized_shape), [64])
        self.assertAlmostEqual(r.eps, 1e-6, places=10)

    def test_batchnorm1d(self) -> None:
        m = nn.BatchNorm1d(32, eps=1e-3)
        r = self._round_trip(m)
        self.assertEqual(r.num_features, 32)

    def test_batchnorm2d(self) -> None:
        m = nn.BatchNorm2d(64)
        r = self._round_trip(m)
        self.assertEqual(r.num_features, 64)

    def test_groupnorm(self) -> None:
        m = nn.GroupNorm(4, 32)
        r = self._round_trip(m)
        self.assertEqual(r.num_groups, 4)
        self.assertEqual(r.num_channels, 32)

    def test_rmsnorm(self) -> None:
        if not hasattr(nn, "RMSNorm"):
            self.skipTest("nn.RMSNorm not available")
        m = nn.RMSNorm([128], eps=1e-5)
        r = self._round_trip(m)
        self.assertEqual(list(r.normalized_shape), [128])

    def test_relu(self) -> None:
        self._round_trip(nn.ReLU())

    def test_gelu(self) -> None:
        m = nn.GELU(approximate="tanh")
        r = self._round_trip(m)
        self.assertEqual(r.approximate, "tanh")

    def test_silu(self) -> None:
        self._round_trip(nn.SiLU())

    def test_tanh(self) -> None:
        self._round_trip(nn.Tanh())

    def test_sigmoid(self) -> None:
        self._round_trip(nn.Sigmoid())

    def test_leakyrelu(self) -> None:
        m = nn.LeakyReLU(negative_slope=0.2)
        r = self._round_trip(m)
        self.assertAlmostEqual(r.negative_slope, 0.2)

    def test_elu(self) -> None:
        m = nn.ELU(alpha=0.5)
        r = self._round_trip(m)
        self.assertAlmostEqual(r.alpha, 0.5)

    def test_dropout(self) -> None:
        m = nn.Dropout(p=0.3)
        r = self._round_trip(m)
        self.assertAlmostEqual(r.p, 0.3)

    def test_softmax(self) -> None:
        m = nn.Softmax(dim=-1)
        r = self._round_trip(m)
        self.assertEqual(r.dim, -1)

    def test_conv1d(self) -> None:
        m = nn.Conv1d(16, 32, kernel_size=3, padding=1, bias=False)
        r = self._round_trip(m)
        self.assertEqual(r.in_channels, 16)
        self.assertEqual(r.out_channels, 32)
        self.assertIsNone(r.bias)

    def test_conv2d(self) -> None:
        m = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        r = self._round_trip(m)
        self.assertEqual(r.in_channels, 3)
        self.assertEqual(r.out_channels, 64)

    def test_flatten(self) -> None:
        m = nn.Flatten(start_dim=1, end_dim=-1)
        r = self._round_trip(m)
        self.assertEqual(r.start_dim, 1)

    def test_identity(self) -> None:
        self._round_trip(nn.Identity())


class TestReconstructUnknown(absltest.TestCase):
    """Reconstructing unknown types raises ValueError."""

    def test_unknown_type_raises(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            reconstruct_layer({"type": "MagicModule", "name": "x"})
        self.assertIn("MagicModule", str(ctx.exception))


class TestStateDictRoundTrip(absltest.TestCase):
    """Verify state_dict survives serialize → reconstruct → load."""

    def test_layernorm_weights_roundtrip(self) -> None:
        m = nn.LayerNorm([64])
        nn.init.constant_(m.weight, 2.0)
        nn.init.constant_(m.bias, 0.5)
        state = m.state_dict()

        spec = extract_layer_spec("ln", m)
        rebuilt = reconstruct_layer(spec)
        rebuilt.load_state_dict(state)

        self.assertTrue(torch.allclose(m.weight, rebuilt.weight))
        self.assertTrue(torch.allclose(m.bias, rebuilt.bias))

    def test_conv1d_weights_roundtrip(self) -> None:
        m = nn.Conv1d(8, 16, kernel_size=3, padding=1)
        state = m.state_dict()

        spec = extract_layer_spec("conv", m)
        rebuilt = reconstruct_layer(spec)
        rebuilt.load_state_dict(state)

        x = torch.randn(2, 8, 32)
        m.eval()
        rebuilt.eval()
        self.assertTrue(torch.allclose(m(x), rebuilt(x)))


if __name__ == "__main__":
    absltest.main()
