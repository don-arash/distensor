"""Tests for ReduceScatter implementations."""

import torch
from absl.testing import absltest

from distensor.primitives import (
    CollectiveContext,
    DirectReduceScatter,
    Participant,
    RecursiveHalvingReduceScatter,
    ReduceOp,
    RingReduceScatter,
    create_reducescatter,
)


class TestRingReduceScatter(absltest.TestCase):
    """Tests for RingReduceScatter."""

    def test_name(self):
        op = RingReduceScatter()
        self.assertEqual(op.name, "ring_reducescatter")

    def test_single_participant(self):
        op = RingReduceScatter()
        tensor = torch.randn(10)
        context = CollectiveContext(
            participants=[Participant(worker_id="w0", rank=0)]
        )
        result = op.execute(tensor, context)
        torch.testing.assert_close(result, tensor)

    def test_simulation_mode(self):
        op = RingReduceScatter()
        participants = [Participant(worker_id=f"w{i}", rank=i) for i in range(4)]
        context = CollectiveContext(participants=participants)

        # Each participant has full tensor
        all_tensors = [torch.ones(8) * (i + 1) for i in range(4)]

        # Rank 0 gets first chunk of reduced tensor
        result0 = op.execute(
            torch.zeros(8), context, all_tensors=all_tensors, my_rank=0
        )
        # Rank 1 gets second chunk
        result1 = op.execute(
            torch.zeros(8), context, all_tensors=all_tensors, my_rank=1
        )

        # Sum = 1+2+3+4 = 10 for each element
        # Chunk size = 8/4 = 2
        torch.testing.assert_close(result0, torch.ones(2) * 10)
        torch.testing.assert_close(result1, torch.ones(2) * 10)

    def test_supports_async(self):
        op = RingReduceScatter()
        self.assertTrue(op.supports_async)


class TestDirectReduceScatter(absltest.TestCase):
    """Tests for DirectReduceScatter."""

    def test_name(self):
        op = DirectReduceScatter()
        self.assertEqual(op.name, "direct_reducescatter")


class TestRecursiveHalvingReduceScatter(absltest.TestCase):
    """Tests for RecursiveHalvingReduceScatter."""

    def test_name(self):
        op = RecursiveHalvingReduceScatter()
        self.assertEqual(op.name, "recursive_halving_reducescatter")


class TestCreateReducescatter(absltest.TestCase):
    """Tests for create_reducescatter factory."""

    def test_create_ring(self):
        op = create_reducescatter("ring")
        self.assertIsInstance(op, RingReduceScatter)

    def test_create_direct(self):
        op = create_reducescatter("direct")
        self.assertIsInstance(op, DirectReduceScatter)

    def test_create_with_reduce_op(self):
        op = create_reducescatter("ring", reduce_op=ReduceOp.AVG)
        self.assertEqual(op.reduce_op, ReduceOp.AVG)

    def test_create_unknown_raises(self):
        with self.assertRaises(ValueError):
            create_reducescatter("unknown")


if __name__ == "__main__":
    absltest.main()

