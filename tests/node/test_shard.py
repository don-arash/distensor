"""Tests for model shard."""

import unittest

import torch
import torch.nn as nn

from distensor.node import (
    BackwardResult,
    ForwardResult,
    ModelShard,
    ShardMetadata,
    deserialize_tensor,
    serialize_tensor,
)


class TestModelShard(unittest.TestCase):
    """Tests for ModelShard."""

    def test_create_empty_shard(self) -> None:
        """Test creating an empty shard."""
        shard = ModelShard()
        self.assertIsNone(shard.module)
        self.assertEqual(shard.metadata.param_count, 0)

    def test_load_module(self) -> None:
        """Test loading a module."""
        module = nn.Linear(10, 5)
        metadata = ShardMetadata(job_id="test", stage_id=0)
        shard = ModelShard(metadata=metadata, device="cpu")

        shard.load_module(module)

        self.assertIsNotNone(shard.module)
        self.assertEqual(shard.metadata.param_count, 10 * 5 + 5)  # weights + bias

    def test_forward_pass(self) -> None:
        """Test forward pass execution."""
        module = nn.Linear(10, 5)
        metadata = ShardMetadata(job_id="test", stage_id=0)
        shard = ModelShard(metadata=metadata, device="cpu")
        shard.load_module(module)

        input_tensor = torch.randn(2, 10)
        result = shard.forward(input_tensor, micro_batch_id=0)

        self.assertIsInstance(result, ForwardResult)
        self.assertEqual(result.output.shape, (2, 5))
        self.assertTrue(result.activations_saved)

    def test_forward_backward_pass(self) -> None:
        """Test forward and backward pass."""
        module = nn.Linear(10, 5)
        metadata = ShardMetadata(job_id="test", stage_id=0)
        shard = ModelShard(metadata=metadata, device="cpu")
        shard.load_module(module)

        input_tensor = torch.randn(2, 10)
        shard.forward(input_tensor, micro_batch_id=0)

        grad_output = torch.randn(2, 5)
        bwd_result = shard.backward(grad_output, micro_batch_id=0)

        self.assertIsInstance(bwd_result, BackwardResult)
        self.assertIsNotNone(bwd_result.grad_input)
        self.assertEqual(bwd_result.grad_input.shape, (2, 10))
        self.assertGreater(len(bwd_result.grad_norms), 0)

    def test_get_gradients(self) -> None:
        """Test getting gradients after backward."""
        module = nn.Linear(10, 5)
        metadata = ShardMetadata(job_id="test", stage_id=0)
        shard = ModelShard(metadata=metadata, device="cpu")
        shard.load_module(module)

        # Forward and backward
        input_tensor = torch.randn(2, 10)
        shard.forward(input_tensor, micro_batch_id=0)
        shard.backward(torch.randn(2, 5), micro_batch_id=0)

        gradients = shard.get_gradients()
        self.assertIn("weight", gradients)
        self.assertIn("bias", gradients)

    def test_zero_grad(self) -> None:
        """Test zeroing gradients."""
        module = nn.Linear(10, 5)
        metadata = ShardMetadata(job_id="test", stage_id=0)
        shard = ModelShard(metadata=metadata, device="cpu")
        shard.load_module(module)

        # Forward and backward to create gradients
        shard.forward(torch.randn(2, 10), micro_batch_id=0)
        shard.backward(torch.randn(2, 5), micro_batch_id=0)

        # Zero gradients
        shard.zero_grad()

        # Check gradients are zeroed
        for param in shard.parameters():
            if param.grad is not None:
                self.assertTrue(torch.all(param.grad == 0))

    def test_state_dict(self) -> None:
        """Test getting state dict."""
        module = nn.Linear(10, 5)
        shard = ModelShard(device="cpu")
        shard.load_module(module)

        state_dict = shard.state_dict()
        self.assertIn("weight", state_dict)
        self.assertIn("bias", state_dict)

    def test_serialization(self) -> None:
        """Test shard serialization."""
        module = nn.Linear(10, 5)
        metadata = ShardMetadata(job_id="test", stage_id=1)
        shard = ModelShard(metadata=metadata, device="cpu")
        shard.load_module(module)

        # Serialize
        data = shard.to_bytes()
        self.assertGreater(len(data), 0)

        # Deserialize into new shard
        new_shard = ModelShard(device="cpu")
        new_shard.load_from_bytes(data)

        self.assertIsNotNone(new_shard.module)
        self.assertEqual(new_shard.metadata.stage_id, 1)


class TestTensorSerialization(unittest.TestCase):
    """Tests for tensor serialization utilities."""

    def test_serialize_deserialize(self) -> None:
        """Test serializing and deserializing tensors."""
        tensor = torch.randn(3, 4)
        data = serialize_tensor(tensor)
        restored = deserialize_tensor(data, device="cpu")

        self.assertTrue(torch.allclose(tensor, restored))

    def test_different_dtypes(self) -> None:
        """Test different tensor dtypes."""
        for dtype in [torch.float32, torch.float16, torch.int64]:
            if dtype == torch.int64:
                tensor = torch.randint(0, 100, (3, 4), dtype=dtype)
            else:
                tensor = torch.randn(3, 4, dtype=dtype)

            data = serialize_tensor(tensor)
            restored = deserialize_tensor(data, device="cpu")

            self.assertEqual(tensor.dtype, restored.dtype)
            self.assertTrue(torch.equal(tensor, restored))


if __name__ == "__main__":
    unittest.main()
