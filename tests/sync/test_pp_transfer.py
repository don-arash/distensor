"""Tests for PP activation/gradient transfer."""

import torch
from absl.testing import absltest

from distensor.core.config import ParallelConfig
from distensor.core.exceptions import CommunicationError
from distensor.sync.groups import WorkerTopology
from distensor.sync.pp_transfer import (
    ActivationMetadata,
    PPTransferBuffer,
    PPTransferExecutor,
    deserialize_tensor,
    serialize_tensor,
)


class TestTensorSerialization(absltest.TestCase):
    """Tests for tensor serialization."""

    def test_roundtrip(self):
        tensor = torch.randn(10, 20)
        data = serialize_tensor(tensor)
        result = deserialize_tensor(data)
        torch.testing.assert_close(result, tensor)

    def test_different_dtypes(self):
        for dtype in [torch.float32, torch.float16, torch.int64]:
            tensor = torch.ones(5, dtype=dtype)
            data = serialize_tensor(tensor)
            result = deserialize_tensor(data)
            torch.testing.assert_close(result, tensor)


class TestActivationMetadata(absltest.TestCase):
    """Tests for ActivationMetadata."""

    def test_from_tensor(self):
        tensor = torch.randn(4, 16, 512)
        meta = ActivationMetadata.from_tensor(tensor, micro_batch_id=0, stage_id=1)
        self.assertEqual(meta.micro_batch_id, 0)
        self.assertEqual(meta.stage_id, 1)
        self.assertEqual(meta.shape, (4, 16, 512))
        self.assertEqual(meta.dtype, "torch.float32")

    def test_to_dict(self):
        meta = ActivationMetadata(
            micro_batch_id=0,
            stage_id=1,
            shape=(4, 16, 512),
            dtype="torch.float32",
        )
        d = meta.to_dict()
        self.assertEqual(d["micro_batch_id"], 0)
        self.assertEqual(d["stage_id"], 1)
        self.assertEqual(d["shape"], [4, 16, 512])


class TestPPTransferBuffer(absltest.TestCase):
    """Tests for PPTransferBuffer."""

    def test_store_and_get_activation(self):
        buffer = PPTransferBuffer()
        tensor = torch.randn(10)
        buffer.store_activation(0, tensor)

        result = buffer.get_activation(0)
        self.assertIsNotNone(result)
        torch.testing.assert_close(result, tensor)

    def test_pop_activation(self):
        buffer = PPTransferBuffer()
        tensor = torch.randn(10)
        buffer.store_activation(0, tensor)

        result = buffer.pop_activation(0)
        self.assertIsNotNone(result)
        torch.testing.assert_close(result, tensor)

        # Should be gone now
        self.assertIsNone(buffer.get_activation(0))

    def test_store_and_get_gradient(self):
        buffer = PPTransferBuffer()
        tensor = torch.randn(10)
        buffer.store_gradient(0, tensor)

        result = buffer.get_gradient(0)
        self.assertIsNotNone(result)
        torch.testing.assert_close(result, tensor)

    def test_capacity_eviction(self):
        buffer = PPTransferBuffer(capacity=2)
        buffer.store_activation(0, torch.randn(10))
        buffer.store_activation(1, torch.randn(10))
        buffer.store_activation(2, torch.randn(10))  # Should evict 0

        self.assertIsNone(buffer.get_activation(0))
        self.assertIsNotNone(buffer.get_activation(1))
        self.assertIsNotNone(buffer.get_activation(2))

    def test_clear(self):
        buffer = PPTransferBuffer()
        buffer.store_activation(0, torch.randn(10))
        buffer.store_gradient(0, torch.randn(10))
        buffer.clear()

        self.assertEqual(buffer.num_activations, 0)
        self.assertEqual(buffer.num_gradients, 0)


class TestPPTransferExecutor(absltest.TestCase):
    """Tests for PPTransferExecutor."""

    def setUp(self):
        self.config = ParallelConfig(pipeline_parallel=4)
        self.worker_ids = [f"w{i}" for i in range(4)]
        self.topology = WorkerTopology.from_worker_ids(self.worker_ids, self.config)

    def test_first_stage_properties(self):
        stage = self.topology.get_pp_stage(dp_rank=0, stage_id=0)
        executor = PPTransferExecutor(stage=stage, topology=self.topology)

        self.assertFalse(executor.has_prev_stage)
        self.assertTrue(executor.has_next_stage)
        self.assertEqual(executor.stage_id, 0)

    def test_last_stage_properties(self):
        stage = self.topology.get_pp_stage(dp_rank=0, stage_id=3)
        executor = PPTransferExecutor(stage=stage, topology=self.topology)

        self.assertTrue(executor.has_prev_stage)
        self.assertFalse(executor.has_next_stage)
        self.assertEqual(executor.stage_id, 3)

    def test_middle_stage_properties(self):
        stage = self.topology.get_pp_stage(dp_rank=0, stage_id=1)
        executor = PPTransferExecutor(stage=stage, topology=self.topology)

        self.assertTrue(executor.has_prev_stage)
        self.assertTrue(executor.has_next_stage)

    def test_send_activation_no_next_raises(self):
        stage = self.topology.get_pp_stage(dp_rank=0, stage_id=3)  # Last stage
        executor = PPTransferExecutor(stage=stage, topology=self.topology)

        with self.assertRaises(CommunicationError):
            executor.send_activation(torch.randn(10), micro_batch_id=0)

    def test_recv_activation_no_prev_raises(self):
        stage = self.topology.get_pp_stage(dp_rank=0, stage_id=0)  # First stage
        executor = PPTransferExecutor(stage=stage, topology=self.topology)

        with self.assertRaises(CommunicationError):
            executor.recv_activation(micro_batch_id=0)

    def test_send_gradient_no_prev_raises(self):
        stage = self.topology.get_pp_stage(dp_rank=0, stage_id=0)  # First stage
        executor = PPTransferExecutor(stage=stage, topology=self.topology)

        with self.assertRaises(CommunicationError):
            executor.send_gradient(torch.randn(10), micro_batch_id=0)

    def test_recv_gradient_no_next_raises(self):
        stage = self.topology.get_pp_stage(dp_rank=0, stage_id=3)  # Last stage
        executor = PPTransferExecutor(stage=stage, topology=self.topology)

        with self.assertRaises(CommunicationError):
            executor.recv_gradient(micro_batch_id=0)

    def test_simulation_mode_send_stores_locally(self):
        stage = self.topology.get_pp_stage(dp_rank=0, stage_id=1)
        executor = PPTransferExecutor(stage=stage, topology=self.topology)

        tensor = torch.randn(10)
        executor.send_activation(tensor, micro_batch_id=0)

        # Should be stored in buffer
        stored = executor.buffer.get_activation(0)
        self.assertIsNotNone(stored)
        torch.testing.assert_close(stored, tensor)


if __name__ == "__main__":
    absltest.main()

