"""Tests for AllGather implementations."""

import torch
from absl.testing import absltest

from distensor.primitives import (
    CollectiveContext,
    DirectAllGather,
    Participant,
    RecursiveHalvingAllGather,
    RingAllGather,
    TreeAllGather,
    create_allgather,
)


class TestRingAllGather(absltest.TestCase):
    """Tests for RingAllGather."""

    def test_name(self):
        op = RingAllGather()
        self.assertEqual(op.name, "ring_allgather")

    def test_single_participant(self):
        op = RingAllGather()
        tensor = torch.randn(10)
        context = CollectiveContext(
            participants=[Participant(worker_id="w0", rank=0)]
        )
        result = op.execute(tensor, context)
        torch.testing.assert_close(result, tensor)

    def test_simulation_mode(self):
        op = RingAllGather()
        participants = [Participant(worker_id=f"w{i}", rank=i) for i in range(4)]
        context = CollectiveContext(participants=participants)

        # Each participant has a chunk
        all_tensors = [torch.ones(3) * i for i in range(4)]
        result = op.execute(torch.zeros(3), context, all_tensors=all_tensors)

        # Result should be concatenated
        expected = torch.cat(all_tensors, dim=0)
        torch.testing.assert_close(result, expected)

    def test_gather_dim(self):
        op = RingAllGather()
        participants = [Participant(worker_id=f"w{i}", rank=i) for i in range(2)]
        context = CollectiveContext(participants=participants)

        # 2D tensors, gather along dim 1
        all_tensors = [torch.ones(2, 3) * i for i in range(2)]
        result = op.execute(torch.zeros(2, 3), context, all_tensors=all_tensors, gather_dim=1)

        expected = torch.cat(all_tensors, dim=1)
        self.assertEqual(result.shape, (2, 6))
        torch.testing.assert_close(result, expected)

    def test_supports_async(self):
        op = RingAllGather()
        self.assertTrue(op.supports_async)


class TestTreeAllGather(absltest.TestCase):
    """Tests for TreeAllGather."""

    def test_name(self):
        op = TreeAllGather()
        self.assertEqual(op.name, "tree_allgather")

    def test_branching_factor(self):
        op = TreeAllGather(branching_factor=4)
        self.assertEqual(op.branching_factor, 4)


class TestDirectAllGather(absltest.TestCase):
    """Tests for DirectAllGather."""

    def test_name(self):
        op = DirectAllGather()
        self.assertEqual(op.name, "direct_allgather")


class TestRecursiveHalvingAllGather(absltest.TestCase):
    """Tests for RecursiveHalvingAllGather."""

    def test_name(self):
        op = RecursiveHalvingAllGather()
        self.assertEqual(op.name, "recursive_halving_allgather")


class TestCreateAllgather(absltest.TestCase):
    """Tests for create_allgather factory."""

    def test_create_ring(self):
        op = create_allgather("ring")
        self.assertIsInstance(op, RingAllGather)

    def test_create_tree(self):
        op = create_allgather("tree", branching_factor=4)
        self.assertIsInstance(op, TreeAllGather)
        self.assertEqual(op.branching_factor, 4)

    def test_create_direct(self):
        op = create_allgather("direct")
        self.assertIsInstance(op, DirectAllGather)

    def test_create_unknown_raises(self):
        with self.assertRaises(ValueError):
            create_allgather("unknown")


if __name__ == "__main__":
    absltest.main()

