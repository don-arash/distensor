"""Tests for gradient compression."""

import torch
from absl.testing import absltest

from distensor.primitives import (
    CollectiveContext,
    CompressedAllReduce,
    OneBitCompressor,
    Participant,
    QuantizationCompressor,
    RandomKCompressor,
    RingAllReduce,
    TopKCompressor,
    create_compressed_allreduce,
    create_compressor,
)


class TestTopKCompressor(absltest.TestCase):
    """Tests for TopKCompressor."""

    def test_name(self):
        comp = TopKCompressor(ratio=0.1)
        self.assertEqual(comp.name, "topk_0.1")

    def test_compress_decompress(self):
        comp = TopKCompressor(ratio=0.5, error_feedback=False)
        tensor = torch.randn(100)

        compressed = comp.compress(tensor)
        decompressed = comp.decompress(compressed)

        self.assertEqual(decompressed.shape, tensor.shape)
        # With 50% sparsification, ~50 values should be non-zero
        non_zero = (decompressed != 0).sum().item()
        self.assertGreater(non_zero, 0)
        self.assertLessEqual(non_zero, 50)

    def test_compression_ratio(self):
        comp = TopKCompressor(ratio=0.01)
        tensor = torch.randn(10000)
        compressed = comp.compress(tensor)

        # Should achieve ~50x compression (100 values + 100 indices = 200)
        # Original: 10000 elements, compressed: ~200 elements
        self.assertGreater(compressed.compression_ratio, 10)

    def test_error_feedback(self):
        comp = TopKCompressor(ratio=0.1, error_feedback=True)
        tensor1 = torch.randn(100)
        tensor2 = torch.randn(100)

        # First compression
        comp.compress(tensor1)
        # Error buffer should be set
        self.assertIsNotNone(comp._error_buffer)

        # Second compression should incorporate error
        comp.compress(tensor2)

        # Reset should clear buffer
        comp.reset_state()
        self.assertIsNone(comp._error_buffer)

    def test_invalid_ratio(self):
        with self.assertRaises(ValueError):
            TopKCompressor(ratio=0.0)
        with self.assertRaises(ValueError):
            TopKCompressor(ratio=1.5)


class TestRandomKCompressor(absltest.TestCase):
    """Tests for RandomKCompressor."""

    def test_name(self):
        comp = RandomKCompressor(ratio=0.05)
        self.assertEqual(comp.name, "randomk_0.05")

    def test_compress_decompress(self):
        comp = RandomKCompressor(ratio=0.1, error_feedback=False)
        tensor = torch.randn(1000)

        compressed = comp.compress(tensor)
        decompressed = comp.decompress(compressed)

        self.assertEqual(decompressed.shape, tensor.shape)


class TestQuantizationCompressor(absltest.TestCase):
    """Tests for QuantizationCompressor."""

    def test_name(self):
        comp = QuantizationCompressor(bits=8)
        self.assertEqual(comp.name, "quantize_8bit")

    def test_8bit_quantization(self):
        comp = QuantizationCompressor(bits=8)
        tensor = torch.randn(100)

        compressed = comp.compress(tensor)
        decompressed = comp.decompress(compressed)

        self.assertEqual(decompressed.shape, tensor.shape)
        # Should be close but not exact
        error = (tensor - decompressed).abs().max()
        self.assertLess(error, 0.1)

    def test_compression_ratio(self):
        comp = QuantizationCompressor(bits=8)
        tensor = torch.randn(100)
        compressed = comp.compress(tensor)

        self.assertAlmostEqual(compressed.compression_ratio, 4.0)  # 32/8

    def test_invalid_bits(self):
        with self.assertRaises(ValueError):
            QuantizationCompressor(bits=3)

    def test_stateless_across_calls(self):
        """QuantizationCompressor is stateless: compressing the same tensor
        after other compressions must produce byte-identical output.

        Locks the invariant that motivates the inherited no-op reset_state.
        If someone adds an error-feedback buffer or running scale to this
        compressor, this test fails until they also override reset_state
        and drop the docstring promise of statelessness.
        """
        comp = QuantizationCompressor(bits=8)
        torch.manual_seed(0)
        target = torch.randn(64)

        baseline = comp.compress(target)
        # Interleave with other tensors that exercise different min/max/scale.
        comp.compress(torch.ones(32) * 1000.0)
        comp.compress(torch.zeros(16))
        comp.compress(torch.linspace(-5.0, 5.0, 128))

        again = comp.compress(target)

        self.assertTrue(torch.equal(again.data, baseline.data))
        self.assertEqual(again.metadata, baseline.metadata)
        self.assertEqual(again.original_shape, baseline.original_shape)
        self.assertEqual(again.original_dtype, baseline.original_dtype)
        self.assertEqual(again.compression_ratio, baseline.compression_ratio)

    def test_reset_state_is_a_safe_noop(self):
        """Base class no-op reset_state must remain callable on quantizer.

        No state to reset, but the contract on Compressor.reset_state still
        requires the method to be callable without raising.
        """
        comp = QuantizationCompressor(bits=8)
        torch.manual_seed(0)
        target = torch.randn(64)

        before = comp.compress(target)
        comp.reset_state()  # must not raise
        after = comp.compress(target)

        self.assertTrue(torch.equal(after.data, before.data))
        self.assertEqual(after.metadata, before.metadata)


class TestOneBitCompressor(absltest.TestCase):
    """Tests for OneBitCompressor."""

    def test_name(self):
        comp = OneBitCompressor()
        self.assertEqual(comp.name, "1bit")

    def test_compress_decompress(self):
        comp = OneBitCompressor(error_feedback=False)
        tensor = torch.randn(128)

        compressed = comp.compress(tensor)
        decompressed = comp.decompress(compressed)

        self.assertEqual(decompressed.shape, tensor.shape)
        # Signs should be preserved
        original_signs = tensor >= 0
        decompressed_signs = decompressed >= 0
        # Allow small tolerance for edge cases
        sign_match = (original_signs == decompressed_signs).float().mean()
        self.assertGreater(sign_match, 0.9)

    def test_compression_ratio(self):
        comp = OneBitCompressor()
        tensor = torch.randn(100)
        compressed = comp.compress(tensor)

        self.assertAlmostEqual(compressed.compression_ratio, 32.0)


class TestCreateCompressor(absltest.TestCase):
    """Tests for create_compressor factory."""

    def test_create_topk(self):
        comp = create_compressor("topk", ratio=0.1)
        self.assertIsInstance(comp, TopKCompressor)

    def test_create_quantize(self):
        comp = create_compressor("quantize", bits=4)
        self.assertIsInstance(comp, QuantizationCompressor)

    def test_create_1bit(self):
        comp = create_compressor("1bit")
        self.assertIsInstance(comp, OneBitCompressor)

    def test_create_unknown_raises(self):
        with self.assertRaises(ValueError):
            create_compressor("unknown")


class TestCompressedAllReduce(absltest.TestCase):
    """Tests for CompressedAllReduce."""

    def test_name(self):
        base = RingAllReduce()
        comp = TopKCompressor(ratio=0.1)
        op = CompressedAllReduce(base, comp)

        self.assertIn("ring", op.name)
        self.assertIn("topk", op.name)

    def test_supports_compression(self):
        base = RingAllReduce()
        comp = TopKCompressor()
        op = CompressedAllReduce(base, comp)

        self.assertTrue(op.supports_compression)

    def test_simulation_mode(self):
        base = RingAllReduce()
        comp = TopKCompressor(ratio=0.5, error_feedback=False)
        op = CompressedAllReduce(base, comp)

        participants = [Participant(worker_id=f"w{i}", rank=i) for i in range(2)]
        context = CollectiveContext(participants=participants)

        all_tensors = [torch.ones(10) * i for i in range(2)]
        result = op.execute(torch.zeros(10), context, all_tensors=all_tensors)

        # Result should be sum (compressed and decompressed, so lossy)
        self.assertEqual(result.shape, (10,))

    def test_estimate_time(self):
        base = RingAllReduce()
        comp = TopKCompressor(ratio=0.01)
        op = CompressedAllReduce(base, comp)

        participants = [Participant(worker_id=f"w{i}", rank=i) for i in range(4)]
        context = CollectiveContext(participants=participants)

        time = op.estimate_time(1024 * 1024, context)
        self.assertGreater(time, 0)


class TestCreateCompressedAllreduce(absltest.TestCase):
    """Tests for create_compressed_allreduce."""

    def test_create_ring_topk(self):
        op = create_compressed_allreduce(
            algorithm="ring",
            compressor="topk",
            compression_ratio=0.1,
        )
        self.assertIsInstance(op, CompressedAllReduce)
        self.assertIsInstance(op.base_allreduce, RingAllReduce)
        self.assertIsInstance(op.compressor, TopKCompressor)

    def test_create_tree_quantize(self):
        op = create_compressed_allreduce(
            algorithm="tree",
            compressor="quantize",
            bits=8,
        )
        self.assertIsInstance(op, CompressedAllReduce)


if __name__ == "__main__":
    absltest.main()
