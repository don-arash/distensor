"""Tests for dtype preservation in distensor.nn.module_registry.

The ``extract_layer_spec`` / ``reconstruct_layer`` round trip must
preserve the original module's parameter dtype. Before the fix,
builders constructed layers at their PyTorch default (fp32) and
``load_state_dict`` on the receiving module silently cast bf16/fp16
weights back up to fp32. This file nails down the preserved-dtype
contract for every stateful module type we ship.

The bf16/fp16 cases are skipped when the local PyTorch build cannot
execute ``nn.Linear`` in that dtype — this happens on some linux/arm64
wheels where the CPU linear kernel hits an illegal instruction. fp64
is always tested as a proxy for non-default dtypes.
"""

from __future__ import annotations

import subprocess
import sys

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.nn.module_registry import extract_layer_spec, reconstruct_layer


def _dtype_supported(dtype_name: str) -> bool:
    """Return True if nn.Linear forward works for this dtype on this host."""
    code = (
        "import torch, torch.nn as nn; "
        f"m = nn.Linear(8, 8).to(torch.{dtype_name}); "
        "y = m(torch.zeros(2, 8).to(m.weight.dtype))"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            timeout=30,
            check=False,
        )
    except Exception:
        return False
    return result.returncode == 0


def _roundtrip(module: nn.Module) -> nn.Module:
    """Serialize through extract/reconstruct and return the rebuilt module."""
    spec = extract_layer_spec("m", module)
    return reconstruct_layer(spec)


class LinearDtypeRoundTripTest(absltest.TestCase):
    def test_fp32_identity(self) -> None:
        src = nn.Linear(8, 4)
        rebuilt = _roundtrip(src)
        self.assertEqual(rebuilt.weight.dtype, torch.float32)

    def test_fp64_preserved(self) -> None:
        src = nn.Linear(8, 4).to(torch.float64)
        rebuilt = _roundtrip(src)
        self.assertEqual(rebuilt.weight.dtype, torch.float64)
        self.assertEqual(rebuilt.bias.dtype, torch.float64)

    def test_bf16_preserved(self) -> None:
        if not _dtype_supported("bfloat16"):
            self.skipTest("PyTorch build cannot execute bf16 nn.Linear on this host")
        src = nn.Linear(8, 4).to(torch.bfloat16)
        rebuilt = _roundtrip(src)
        self.assertEqual(rebuilt.weight.dtype, torch.bfloat16)
        # Load the original state dict — this is the moment the old bug
        # silently upcast weights back to fp32. Now it must preserve.
        rebuilt.load_state_dict(src.state_dict())
        self.assertEqual(rebuilt.weight.dtype, torch.bfloat16)
        # Forward parity on the rebuilt module
        x = torch.randn(2, 8, dtype=torch.bfloat16)
        self.assertTrue(torch.equal(src(x), rebuilt(x)))


class EmbeddingDtypeRoundTripTest(absltest.TestCase):
    def test_fp64_preserved(self) -> None:
        src = nn.Embedding(16, 8).to(torch.float64)
        rebuilt = _roundtrip(src)
        self.assertEqual(rebuilt.weight.dtype, torch.float64)

    def test_bf16_preserved(self) -> None:
        if not _dtype_supported("bfloat16"):
            self.skipTest("PyTorch build cannot execute bf16 on this host")
        src = nn.Embedding(16, 8).to(torch.bfloat16)
        rebuilt = _roundtrip(src)
        self.assertEqual(rebuilt.weight.dtype, torch.bfloat16)


class LayerNormDtypeRoundTripTest(absltest.TestCase):
    def test_fp64_preserved(self) -> None:
        src = nn.LayerNorm(8).to(torch.float64)
        rebuilt = _roundtrip(src)
        self.assertEqual(rebuilt.weight.dtype, torch.float64)
        self.assertEqual(rebuilt.bias.dtype, torch.float64)


class BackwardsCompatibilityTest(absltest.TestCase):
    """Specs from older checkpoints don't carry the dtype key."""

    def test_spec_without_dtype_key_builds_at_default(self) -> None:
        spec = {
            "name": "m",
            "type": "Linear",
            "in_features": 8,
            "out_features": 4,
            "bias": True,
            # intentionally no "dtype" key — simulates a legacy spec
        }
        m = reconstruct_layer(spec)
        self.assertEqual(m.weight.dtype, torch.get_default_dtype())

    def test_spec_with_unknown_dtype_falls_back_to_default(self) -> None:
        spec = {
            "name": "m",
            "type": "Linear",
            "in_features": 8,
            "out_features": 4,
            "bias": True,
            "dtype": "not_a_real_dtype",
        }
        m = reconstruct_layer(spec)
        # Unknown dtype strings become a warning + default-dtype fallback.
        self.assertEqual(m.weight.dtype, torch.get_default_dtype())


if __name__ == "__main__":
    absltest.main()
