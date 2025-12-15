"""Tests for graph.estimator module."""

import torch
from absl.testing import absltest

from distensor.graph.estimator import (
    estimate_activation_flops,
    estimate_attention_flops,
    estimate_conv2d_flops,
    estimate_linear_flops,
    estimate_matmul_flops,
    estimate_norm_flops,
    estimate_tensor_memory,
    get_dtype_bytes,
)


class GetDtypeBytesTest(absltest.TestCase):
    def test_float32(self) -> None:
        self.assertEqual(get_dtype_bytes(torch.float32), 4)

    def test_float16(self) -> None:
        self.assertEqual(get_dtype_bytes(torch.float16), 2)

    def test_bfloat16(self) -> None:
        self.assertEqual(get_dtype_bytes(torch.bfloat16), 2)

    def test_float64(self) -> None:
        self.assertEqual(get_dtype_bytes(torch.float64), 8)

    def test_int8(self) -> None:
        self.assertEqual(get_dtype_bytes(torch.int8), 1)


class EstimateLinearFlopsTest(absltest.TestCase):
    def test_simple_linear(self) -> None:
        # Linear(10, 5) with batch=1, seq=1
        # FLOPs = 2 * 1 * 1 * 10 * 5 = 100
        flops = estimate_linear_flops(10, 5, batch_size=1, seq_len=1)
        self.assertEqual(flops, 100)

    def test_batched_linear(self) -> None:
        # Linear(512, 256) with batch=32
        # FLOPs = 2 * 32 * 1 * 512 * 256
        flops = estimate_linear_flops(512, 256, batch_size=32, seq_len=1)
        expected = 2 * 32 * 512 * 256
        self.assertEqual(flops, expected)

    def test_sequence_linear(self) -> None:
        # Linear(768, 768) with batch=8, seq=512
        # FLOPs = 2 * 8 * 512 * 768 * 768
        flops = estimate_linear_flops(768, 768, batch_size=8, seq_len=512)
        expected = 2 * 8 * 512 * 768 * 768
        self.assertEqual(flops, expected)


class EstimateMatmulFlopsTest(absltest.TestCase):
    def test_2d_matmul(self) -> None:
        # (10, 20) @ (20, 30) = 2 * 10 * 20 * 30
        flops = estimate_matmul_flops((10, 20), (20, 30))
        expected = 2 * 1 * 10 * 20 * 30
        self.assertEqual(flops, expected)

    def test_batched_matmul(self) -> None:
        # (4, 10, 20) @ (4, 20, 30)
        flops = estimate_matmul_flops((4, 10, 20), (4, 20, 30))
        expected = 2 * 4 * 10 * 20 * 30
        self.assertEqual(flops, expected)


class EstimateAttentionFlopsTest(absltest.TestCase):
    def test_self_attention(self) -> None:
        # batch=1, seq=128, hidden=768, heads=12
        flops = estimate_attention_flops(1, 128, 768, 12)

        # Should be a positive large number
        self.assertGreater(flops, 0)

        # Rough order of magnitude check
        # QKV: 3 * 2 * 1 * 128 * 768 * 768 ~ 453M
        # Attn: 2 * 1 * 128^2 * 768 ~ 25M
        # Proj: 2 * 1 * 128 * 768 * 768 ~ 151M
        # Total should be in hundreds of millions
        self.assertGreater(flops, 1e8)  # Should be at least 100M FLOPs


class EstimateNormFlopsTest(absltest.TestCase):
    def test_layernorm(self) -> None:
        # batch=32, seq=512, hidden=768
        # 5 ops per element
        flops = estimate_norm_flops(32, 512, 768)
        expected = 5 * 32 * 512 * 768
        self.assertEqual(flops, expected)


class EstimateActivationFlopsTest(absltest.TestCase):
    def test_relu(self) -> None:
        # ReLU: 1 op per element
        flops = estimate_activation_flops(32, 512, 768, "relu")
        expected = 1 * 32 * 512 * 768
        self.assertEqual(flops, expected)

    def test_gelu(self) -> None:
        # GELU: ~8 ops per element
        flops = estimate_activation_flops(32, 512, 768, "gelu")
        expected = 8 * 32 * 512 * 768
        self.assertEqual(flops, expected)


class EstimateConv2dFlopsTest(absltest.TestCase):
    def test_conv2d(self) -> None:
        # Conv2d(3, 64, 3x3) with output 32x32
        flops = estimate_conv2d_flops(
            batch_size=1,
            in_channels=3,
            out_channels=64,
            kernel_size=(3, 3),
            output_size=(32, 32),
        )

        # 2 * 3 * 9 * 1 * 64 * 32 * 32
        expected = 2 * 3 * 9 * 1 * 64 * 32 * 32
        self.assertEqual(flops, expected)


class EstimateTensorMemoryTest(absltest.TestCase):
    def test_float32_tensor(self) -> None:
        # (32, 512, 768) float32
        mem = estimate_tensor_memory((32, 512, 768), torch.float32)
        expected = 32 * 512 * 768 * 4
        self.assertEqual(mem, expected)

    def test_float16_tensor(self) -> None:
        # (32, 512, 768) float16
        mem = estimate_tensor_memory((32, 512, 768), torch.float16)
        expected = 32 * 512 * 768 * 2
        self.assertEqual(mem, expected)

    def test_empty_shape(self) -> None:
        mem = estimate_tensor_memory((), torch.float32)
        self.assertEqual(mem, 4)  # 1 element


if __name__ == "__main__":
    absltest.main()

