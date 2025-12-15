"""Tests for communication backend."""

import torch
from absl.testing import absltest

from distensor.sync.comm_backend import (
    tensor_from_bytes,
    tensor_to_bytes,
    tensor_to_metadata,
)


class TestTensorSerialization(absltest.TestCase):
    """Tests for tensor serialization utilities."""

    def test_roundtrip_float32(self):
        tensor = torch.randn(10, 20)
        data = tensor_to_bytes(tensor)
        result = tensor_from_bytes(data)
        torch.testing.assert_close(result, tensor)

    def test_roundtrip_float16(self):
        tensor = torch.randn(5, 5).half()
        data = tensor_to_bytes(tensor)
        result = tensor_from_bytes(data)
        torch.testing.assert_close(result, tensor)

    def test_roundtrip_int64(self):
        tensor = torch.randint(0, 100, (10,))
        data = tensor_to_bytes(tensor)
        result = tensor_from_bytes(data)
        torch.testing.assert_close(result, tensor)

    def test_roundtrip_multidimensional(self):
        tensor = torch.randn(2, 3, 4, 5)
        data = tensor_to_bytes(tensor)
        result = tensor_from_bytes(data)
        torch.testing.assert_close(result, tensor)


class TestTensorMetadata(absltest.TestCase):
    """Tests for tensor metadata creation."""

    def test_basic_metadata(self):
        tensor = torch.randn(4, 16, 512)
        meta = tensor_to_metadata(tensor)

        self.assertEqual(list(meta.shape), [4, 16, 512])
        self.assertEqual(meta.dtype, "torch.float32")
        self.assertEqual(meta.numel, 4 * 16 * 512)
        self.assertEqual(meta.size_bytes, 4 * 16 * 512 * 4)  # 4 bytes per float32

    def test_metadata_different_dtypes(self):
        # Float16
        tensor = torch.randn(10).half()
        meta = tensor_to_metadata(tensor)
        self.assertEqual(meta.dtype, "torch.float16")
        self.assertEqual(meta.size_bytes, 10 * 2)  # 2 bytes per float16

        # Int64
        tensor = torch.randint(0, 100, (10,))
        meta = tensor_to_metadata(tensor)
        self.assertEqual(meta.dtype, "torch.int64")
        self.assertEqual(meta.size_bytes, 10 * 8)  # 8 bytes per int64


# Note: DistributedAllReduce and DistributedPPTransfer require actual P2P connections
# and are tested in integration tests with the sandbox mesh emulator.


if __name__ == "__main__":
    absltest.main()

