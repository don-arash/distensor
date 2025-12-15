"""Tests for primitives base types."""

import torch
from absl.testing import absltest

from distensor.primitives import (
    CollectiveContext,
    ConnectionInfo,
    DeviceInfo,
    Participant,
    ReduceOp,
)


class TestDeviceInfo(absltest.TestCase):
    """Tests for DeviceInfo."""

    def test_device_str_cuda(self):
        info = DeviceInfo(device_type="cuda", device_index=0)
        self.assertEqual(info.device_str, "cuda:0")

    def test_device_str_cpu(self):
        info = DeviceInfo(device_type="cpu", device_index=0)
        self.assertEqual(info.device_str, "cpu")

    def test_default_values(self):
        info = DeviceInfo()
        self.assertEqual(info.device_type, "cuda")
        self.assertEqual(info.device_index, 0)
        self.assertEqual(info.gpu_type, "unknown")


class TestConnectionInfo(absltest.TestCase):
    """Tests for ConnectionInfo."""

    def test_default_values(self):
        info = ConnectionInfo()
        self.assertEqual(info.bandwidth_gbps, 10.0)
        self.assertEqual(info.latency_ms, 1.0)
        self.assertFalse(info.is_local)
        self.assertFalse(info.is_nvlink)


class TestParticipant(absltest.TestCase):
    """Tests for Participant."""

    def test_creation(self):
        p = Participant(worker_id="worker_0", rank=0)
        self.assertEqual(p.worker_id, "worker_0")
        self.assertEqual(p.rank, 0)

    def test_hash(self):
        p1 = Participant(worker_id="worker_0", rank=0)
        p2 = Participant(worker_id="worker_0", rank=0)
        p3 = Participant(worker_id="worker_1", rank=1)

        self.assertEqual(hash(p1), hash(p2))
        self.assertNotEqual(hash(p1), hash(p3))


class TestCollectiveContext(absltest.TestCase):
    """Tests for CollectiveContext."""

    def test_world_size(self):
        participants = [
            Participant(worker_id=f"w{i}", rank=i)
            for i in range(4)
        ]
        context = CollectiveContext(participants=participants)
        self.assertEqual(context.world_size, 4)

    def test_ranks(self):
        participants = [
            Participant(worker_id=f"w{i}", rank=i)
            for i in range(3)
        ]
        context = CollectiveContext(participants=participants)
        self.assertEqual(context.ranks, [0, 1, 2])

    def test_get_participant(self):
        participants = [
            Participant(worker_id=f"w{i}", rank=i)
            for i in range(2)
        ]
        context = CollectiveContext(participants=participants)

        p = context.get_participant(1)
        self.assertEqual(p.worker_id, "w1")
        self.assertEqual(p.rank, 1)

    def test_get_participant_not_found(self):
        participants = [Participant(worker_id="w0", rank=0)]
        context = CollectiveContext(participants=participants)

        with self.assertRaises(ValueError):
            context.get_participant(99)

    def test_dtype_default(self):
        context = CollectiveContext(participants=[])
        self.assertEqual(context.dtype, torch.float32)


class TestReduceOp(absltest.TestCase):
    """Tests for ReduceOp enum."""

    def test_values(self):
        self.assertEqual(ReduceOp.SUM.value, "sum")
        self.assertEqual(ReduceOp.AVG.value, "avg")
        self.assertEqual(ReduceOp.MIN.value, "min")
        self.assertEqual(ReduceOp.MAX.value, "max")
        self.assertEqual(ReduceOp.PRODUCT.value, "product")


if __name__ == "__main__":
    absltest.main()

