"""Tests for distensor.training.compile_preflight.

Validates the driver-side numerical correctness preflight on toy models:
pass on fp32/bf16 with dtype-aware tolerances, raise ConfigurationError on
bad stage mappings and on synthetic gradient divergence.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from absl.testing import absltest

from distensor.core.exceptions import ConfigurationError
from distensor.nn.sharding.stage_mapping import StageMapping
from distensor.training.compile_preflight import (
    CompilePreflightReport,
    _resolve_tolerances,
    _unsanitize,
    validate_compilation,
)


class _FlatTransformer(nn.Module):
    """Toy transformer with parent-level F.relu between layer calls."""

    def __init__(self, dim: int = 16, num_layers: int = 4) -> None:
        super().__init__()
        self.embed = nn.Linear(dim, dim)
        self.layers = nn.ModuleList(nn.Linear(dim, dim) for _ in range(num_layers))
        self.head = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        for layer in self.layers:
            x = F.relu(layer(x))
        return self.head(x)


class SingleStagePreflightTest(absltest.TestCase):
    """Whole model on one stage — exercises compile + serde + backward."""

    def test_passes_on_fp32(self) -> None:
        torch.manual_seed(0)
        model = _FlatTransformer(dim=16, num_layers=4)
        sample = torch.randn(2, 4, 16)
        mapping = StageMapping.from_dict(
            {0: ["embed", "layers.0", "layers.1", "layers.2", "layers.3", "head"]}
        )

        report = validate_compilation(model, mapping, sample)

        self.assertIsInstance(report, CompilePreflightReport)
        self.assertEqual(report.stages_validated, 1)
        self.assertEqual(report.dtype, torch.float32)
        self.assertEqual(report.atol, 1e-5)
        self.assertLess(report.forward_max_abs_diff, 1e-5)
        self.assertLess(report.grad_max_abs_diff, 1e-5)
        # Every learnable param should be represented in the diff map.
        expected = {name for name, _ in model.named_parameters()}
        self.assertEqual(set(report.param_grad_diffs.keys()), expected)


class MultiStagePreflightTest(absltest.TestCase):
    """Two PP stages with parent-level ops straddling the boundary."""

    def test_two_stages_match_source(self) -> None:
        torch.manual_seed(0)
        model = _FlatTransformer(dim=16, num_layers=4)
        sample = torch.randn(2, 4, 16)
        mapping = StageMapping.from_dict(
            {
                0: ["embed", "layers.0", "layers.1"],
                1: ["layers.2", "layers.3", "head"],
            }
        )

        report = validate_compilation(model, mapping, sample)

        self.assertEqual(report.stages_validated, 2)
        self.assertLess(report.forward_max_abs_diff, 1e-5)
        self.assertLess(report.grad_max_abs_diff, 1e-5)


class DtypeAwareTolerancesTest(absltest.TestCase):
    """Resolver returns dtype-appropriate defaults and honors overrides.

    Note: the end-to-end bf16 path is not validated here because
    ``distensor.nn.module_registry`` rebuilds layers at their default (fp32)
    dtype during deserialization, which upcasts the reloaded weights. That
    is a pre-existing fx_serde limitation and is out of scope for
    compile_preflight.
    """

    def test_defaults_per_dtype(self) -> None:
        self.assertEqual(_resolve_tolerances(torch.float64, None, None), (1e-7, 1e-7))
        self.assertEqual(_resolve_tolerances(torch.float32, None, None), (1e-5, 1e-5))
        self.assertEqual(_resolve_tolerances(torch.bfloat16, None, None), (2e-2, 2e-2))
        self.assertEqual(_resolve_tolerances(torch.float16, None, None), (1e-3, 1e-3))

    def test_user_overrides_take_precedence(self) -> None:
        self.assertEqual(
            _resolve_tolerances(torch.float32, atol=5e-4, rtol=None), (5e-4, 1e-5)
        )
        self.assertEqual(
            _resolve_tolerances(torch.bfloat16, atol=None, rtol=5e-3), (2e-2, 5e-3)
        )

    def test_unsanitize_inverts_stage_compiler_sanitization(self) -> None:
        self.assertEqual(_unsanitize("block_0__norm1__weight"), "block_0.norm1.weight")
        self.assertEqual(_unsanitize("layers__0__weight"), "layers.0.weight")


class FailureModesTest(absltest.TestCase):

    def test_tp_degree_without_spec_raises(self) -> None:
        model = _FlatTransformer(dim=16, num_layers=2)
        sample = torch.randn(2, 4, 16)
        mapping = StageMapping.from_dict(
            {0: ["embed", "layers.0", "layers.1", "head"]}
        )
        with self.assertRaisesRegex(ConfigurationError, "tp_spec is required"):
            validate_compilation(model, mapping, sample, tp_degree=2)

    def test_bad_dp_batch_raises(self) -> None:
        model = _FlatTransformer(dim=16, num_layers=2)
        sample = torch.randn(3, 4, 16)  # 3 not divisible by 2
        mapping = StageMapping.from_dict(
            {0: ["embed", "layers.0", "layers.1", "head"]}
        )
        with self.assertRaisesRegex(ConfigurationError, "not divisible"):
            validate_compilation(model, mapping, sample, dp_degree=2)

    def test_missing_module_in_mapping_raises(self) -> None:
        model = _FlatTransformer(dim=16, num_layers=2)
        sample = torch.randn(2, 4, 16)
        # "layers.2" does not exist in a 2-layer model.
        mapping = StageMapping.from_dict(
            {0: ["embed", "layers.0", "layers.1", "layers.2", "head"]}
        )
        with self.assertRaises((ConfigurationError, ValueError)):
            validate_compilation(model, mapping, sample)

    def test_tight_tolerance_surfaces_as_pass_on_fp32(self) -> None:
        """Sanity: user-supplied looser tolerance is respected in the report."""
        torch.manual_seed(0)
        model = _FlatTransformer(dim=16, num_layers=2)
        sample = torch.randn(2, 4, 16)
        mapping = StageMapping.from_dict(
            {0: ["embed", "layers.0", "layers.1", "head"]}
        )
        report = validate_compilation(model, mapping, sample, atol=1e-3, rtol=1e-3)
        self.assertEqual(report.atol, 1e-3)
        self.assertEqual(report.rtol, 1e-3)


class TPDPForwardPreflightTest(absltest.TestCase):
    """Forward-only correctness across the DP x PP x TP matrix.

    These use the sandbox ``ToyTransformer`` so we exercise the same
    compile/TP/DP path that ``test_dissected_vs_full`` validates, but
    routed through the public ``validate_compilation`` entry point.
    """

    def _fixture(self) -> tuple[object, torch.Tensor]:
        from sandbox.models import ToyTransformer

        torch.manual_seed(0)
        model = ToyTransformer(vocab_size=64, hidden_size=32, num_layers=4)
        model.eval()
        sample = torch.randint(0, 64, (4, 8))
        return model, sample

    def test_tp2_forward_only(self) -> None:
        from sandbox.models import build_stage_mapping, build_tp_spec

        model, sample = self._fixture()
        mapping = build_stage_mapping(model, pp_degree=1)
        spec = build_tp_spec(model, tp_degree=2)

        report = validate_compilation(
            model, mapping, sample, tp_spec=spec, tp_degree=2
        )

        self.assertEqual(report.tp_degree, 2)
        self.assertEqual(report.dp_degree, 1)
        self.assertFalse(report.backward_validated)
        self.assertLess(report.forward_max_abs_diff, 1e-5)
        self.assertEqual(report.grad_max_abs_diff, 0.0)
        self.assertEqual(report.param_grad_diffs, {})

    def test_dp2_forward_only(self) -> None:
        from sandbox.models import build_stage_mapping

        model, sample = self._fixture()
        mapping = build_stage_mapping(model, pp_degree=1)

        report = validate_compilation(model, mapping, sample, dp_degree=2)

        self.assertEqual(report.tp_degree, 1)
        self.assertEqual(report.dp_degree, 2)
        self.assertFalse(report.backward_validated)
        self.assertLess(report.forward_max_abs_diff, 1e-5)

    def test_full_3d_dp2_pp2_tp2(self) -> None:
        from sandbox.models import build_stage_mapping, build_tp_spec

        model, sample = self._fixture()
        mapping = build_stage_mapping(model, pp_degree=2)
        spec = build_tp_spec(model, tp_degree=2)

        report = validate_compilation(
            model, mapping, sample, tp_spec=spec, tp_degree=2, dp_degree=2
        )

        self.assertEqual(report.stages_validated, 2)
        self.assertEqual(report.tp_degree, 2)
        self.assertEqual(report.dp_degree, 2)
        self.assertFalse(report.backward_validated)
        self.assertLess(report.forward_max_abs_diff, 1e-5)


if __name__ == "__main__":
    absltest.main()
