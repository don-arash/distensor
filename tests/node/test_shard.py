"""Tests for model shard."""

import pickle
import threading
import unittest

import torch
import torch.nn as nn
from absl.testing import absltest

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


class TestModelShardGradients(absltest.TestCase):
    """Tests for set_gradients on ModelShard."""

    def test_set_gradients_fresh(self) -> None:
        """Test set_gradients when parameters have no existing gradients."""
        module = nn.Linear(8, 4)
        shard = ModelShard(metadata=ShardMetadata(job_id="test", stage_id=0), device="cpu")
        shard.load_module(module)

        # No gradients yet
        for p in shard.parameters():
            self.assertIsNone(p.grad)

        # Create synthetic gradients
        grads = {}
        for name, param in module.named_parameters():
            grads[name] = torch.ones_like(param) * 2.0

        shard.set_gradients(grads)

        # Verify gradients were set with correct values
        for _name, param in module.named_parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.allclose(param.grad, torch.ones_like(param) * 2.0))

    def test_set_gradients_existing(self) -> None:
        """Test set_gradients overwrites existing gradients numerically."""
        module = nn.Linear(8, 4)
        shard = ModelShard(metadata=ShardMetadata(job_id="test", stage_id=0), device="cpu")
        shard.load_module(module)

        # Create initial gradients via forward/backward
        inp = torch.randn(2, 8)
        shard.forward(inp, micro_batch_id=0)
        shard.backward(torch.randn(2, 4), micro_batch_id=0)

        # Now overwrite with known values
        grads = {}
        for name, param in module.named_parameters():
            grads[name] = torch.full_like(param, 3.14)

        shard.set_gradients(grads)

        for _name, param in module.named_parameters():
            self.assertTrue(torch.allclose(param.grad, torch.full_like(param, 3.14)))


class TestModelShardLoadFromBytes(absltest.TestCase):
    """Tests for load_from_bytes safety."""

    def test_load_from_bytes_rejects_unsafe_pickle(self) -> None:
        """Test load_from_bytes rejects hand-crafted malicious pickle payload."""
        # Create a pickle payload that is NOT a valid torch save
        malicious = pickle.dumps({"evil": "payload"})

        shard = ModelShard(device="cpu")
        with self.assertRaises(Exception):  # noqa: B017 — blanket catch is intentional, we just want to reject
            shard.load_from_bytes(malicious)


class TestModelShardTPWiring(absltest.TestCase):
    """Verify forward() rewires FX TP markers to a live executor."""

    def test_forward_wires_tp_executor_into_fx_graph(self) -> None:
        from unittest.mock import MagicMock

        from distensor.graph.tp_ops import tp_allreduce
        from distensor.graph.tracer import trace_model

        class _Wrapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc = nn.Linear(4, 4)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fc(x)

        gm = trace_model(_Wrapper())
        linear_node = next(n for n in gm.graph.nodes if n.op == "call_module")
        with gm.graph.inserting_after(linear_node):
            ar = gm.graph.call_function(tp_allreduce, args=(linear_node,))
        linear_node.replace_all_uses_with(ar)
        ar.args = (linear_node,)
        gm.graph.lint()
        gm.recompile()

        executor = MagicMock()
        executor.allreduce.side_effect = lambda t, **_kwargs: t

        shard = ModelShard(
            metadata=ShardMetadata(stage_id=0),
            device="cpu",
            tp_executor=executor,
        )
        shard.load_module(gm)

        shard.forward(torch.randn(2, 4), micro_batch_id=7)

        executor.allreduce.assert_called_once()
        self.assertEqual(executor.allreduce.call_args.kwargs["sync_id"], "tp_mb7_ar0")


class TestModelShardClearActivations(absltest.TestCase):
    """Tests for activation memory management."""

    def test_clear_activations_after_backward(self) -> None:
        """Test that backward consumes saved activations."""
        module = nn.Linear(8, 4)
        shard = ModelShard(metadata=ShardMetadata(job_id="test", stage_id=0), device="cpu")
        shard.load_module(module)

        inp = torch.randn(2, 8)
        shard.forward(inp, micro_batch_id=0)

        # Activations should be stored
        self.assertIn(0, shard._saved_activations)

        # Backward should consume them
        shard.backward(torch.randn(2, 4), micro_batch_id=0)
        self.assertNotIn(0, shard._saved_activations)

    def test_multiple_micro_batches_independent(self) -> None:
        """Test that activations for different micro-batches are independent."""
        module = nn.Linear(8, 4)
        shard = ModelShard(metadata=ShardMetadata(job_id="test", stage_id=0), device="cpu")
        shard.load_module(module)

        # Forward two micro-batches
        shard.forward(torch.randn(2, 8), micro_batch_id=0)
        shard.forward(torch.randn(2, 8), micro_batch_id=1)

        self.assertIn(0, shard._saved_activations)
        self.assertIn(1, shard._saved_activations)

        # Backward for micro_batch 0 only
        shard.backward(torch.randn(2, 4), micro_batch_id=0)
        self.assertNotIn(0, shard._saved_activations)
        self.assertIn(1, shard._saved_activations)


class TestBackwardDoneConcurrency(absltest.TestCase):
    """Tests for _backward_done thread safety."""

    def test_concurrent_forward_backward(self) -> None:
        """Test concurrent forward/backward on different micro-batches."""
        module = nn.Linear(8, 4)
        shard = ModelShard(metadata=ShardMetadata(job_id="test", stage_id=0), device="cpu")
        shard.load_module(module)

        errors: list[Exception] = []
        num_micro_batches = 8

        def run_micro_batch(mb_id: int) -> None:
            try:
                inp = torch.randn(2, 8)
                shard.forward(inp, micro_batch_id=mb_id)
                shard.backward(torch.randn(2, 4), micro_batch_id=mb_id)
            except Exception as e:
                errors.append(e)

        # Run forward/backward sequentially (shared module prevents true parallel)
        # but use threads to stress _backward_done set access
        threads = []
        for i in range(num_micro_batches):
            # Forward all first
            shard.forward(torch.randn(2, 8), micro_batch_id=i)

        # Then backward concurrently
        for i in range(num_micro_batches):
            t = threading.Thread(target=lambda mb=i: run_micro_batch_bwd(shard, mb, errors))
            threads.append(t)

        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        # No errors should have occurred
        self.assertEqual(len(errors), 0, f"Errors: {errors}")


def run_micro_batch_bwd(shard: ModelShard, mb_id: int, errors: list[Exception]) -> None:
    """Run backward for a micro-batch, collecting errors."""
    try:
        shard.backward(torch.randn(2, 4), micro_batch_id=mb_id)
    except Exception as e:
        errors.append(e)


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
