"""Tests for utils.visualization module."""

from __future__ import annotations

from absl.testing import absltest

from distensor.utils.visualization import (
    format_bytes,
    format_flops,
    format_shape,
    make_node_id,
    sanitize_dot_id,
    short_id,
)


class FormatBytesTest(absltest.TestCase):
    def test_bytes(self) -> None:
        self.assertEqual(format_bytes(500), "500B")

    def test_kilobytes(self) -> None:
        self.assertEqual(format_bytes(1536), "1.5KB")

    def test_megabytes(self) -> None:
        self.assertEqual(format_bytes(1_500_000), "1.4MB")

    def test_gigabytes(self) -> None:
        self.assertEqual(format_bytes(1_500_000_000), "1.40GB")


class FormatFlopsTest(absltest.TestCase):
    def test_small(self) -> None:
        self.assertEqual(format_flops(500), "500 FLOPs")

    def test_thousands(self) -> None:
        self.assertEqual(format_flops(1500), "1.5K FLOPs")

    def test_millions(self) -> None:
        self.assertEqual(format_flops(1_500_000), "1.5M FLOPs")

    def test_billions(self) -> None:
        self.assertEqual(format_flops(1_500_000_000), "1.50G FLOPs")


class FormatShapeTest(absltest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(format_shape(()), "?")

    def test_single_dim(self) -> None:
        self.assertEqual(format_shape((512,)), "512")

    def test_multi_dim(self) -> None:
        self.assertEqual(format_shape((512, 256, 10)), "512x256x10")


class SanitizeDotIdTest(absltest.TestCase):
    def test_dots(self) -> None:
        self.assertEqual(sanitize_dot_id("layer.0.weight"), "layer_0_weight")

    def test_dashes(self) -> None:
        self.assertEqual(sanitize_dot_id("worker-123"), "worker_123")

    def test_slashes(self) -> None:
        self.assertEqual(sanitize_dot_id("path/to/module"), "path_to_module")

    def test_mixed(self) -> None:
        self.assertEqual(sanitize_dot_id("model.layer-0/weight"), "model_layer_0_weight")

    def test_already_safe(self) -> None:
        self.assertEqual(sanitize_dot_id("simple_name"), "simple_name")


class ShortIdTest(absltest.TestCase):
    def test_short_enough(self) -> None:
        self.assertEqual(short_id("abc", max_len=10), "abc")

    def test_truncate(self) -> None:
        self.assertEqual(short_id("very-long-identifier", max_len=10), "very-long-")

    def test_exact_length(self) -> None:
        self.assertEqual(short_id("1234567890", max_len=10), "1234567890")


class MakeNodeIdTest(absltest.TestCase):
    def test_all_coords(self) -> None:
        self.assertEqual(make_node_id(dp_rank=0, tp_rank=1, pp_stage=2), "D0_P2_T1")

    def test_dp_only(self) -> None:
        self.assertEqual(make_node_id(dp_rank=3), "D3")

    def test_pp_only(self) -> None:
        self.assertEqual(make_node_id(pp_stage=5), "P5")

    def test_empty(self) -> None:
        self.assertEqual(make_node_id(), "node")


if __name__ == "__main__":
    absltest.main()
