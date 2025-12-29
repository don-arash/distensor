"""Tests for Scatter and Broadcast implementations."""

import torch
from absl.testing import absltest

from distensor.primitives import (
    CollectiveContext,
    DirectBroadcast,
    DirectScatter,
    Participant,
    RingBroadcast,
    TreeBroadcast,
    TreeScatter,
    create_broadcast,
    create_scatter,
)


class TestDirectScatter(absltest.TestCase):
    """Tests for DirectScatter."""

    def test_name(self):
        op = DirectScatter()
        self.assertEqual(op.name, "direct_scatter")

    def test_single_participant(self):
        op = DirectScatter()
        tensor = torch.randn(10)
        context = CollectiveContext(participants=[Participant(worker_id="w0", rank=0)])
        result = op.execute(tensor, context)
        torch.testing.assert_close(result, tensor)

    def test_scatter_chunks(self):
        op = DirectScatter(root=0)
        participants = [Participant(worker_id=f"w{i}", rank=i) for i in range(4)]
        context = CollectiveContext(participants=participants)

        # Full tensor to scatter
        tensor = torch.arange(12).float()
        all_tensors = [tensor, torch.empty(0), torch.empty(0), torch.empty(0)]

        # Each rank gets its chunk
        result0 = op.execute(tensor, context, my_rank=0, all_tensors=all_tensors)
        result1 = op.execute(tensor, context, my_rank=1, all_tensors=all_tensors)
        result2 = op.execute(tensor, context, my_rank=2, all_tensors=all_tensors)
        result3 = op.execute(tensor, context, my_rank=3, all_tensors=all_tensors)

        torch.testing.assert_close(result0, torch.tensor([0.0, 1.0, 2.0]))
        torch.testing.assert_close(result1, torch.tensor([3.0, 4.0, 5.0]))
        torch.testing.assert_close(result2, torch.tensor([6.0, 7.0, 8.0]))
        torch.testing.assert_close(result3, torch.tensor([9.0, 10.0, 11.0]))

    def test_scatter_dim(self):
        op = DirectScatter()
        participants = [Participant(worker_id=f"w{i}", rank=i) for i in range(2)]
        context = CollectiveContext(participants=participants)

        # 2D tensor, scatter along dim 1
        tensor = torch.arange(8).float().reshape(2, 4)
        all_tensors = [tensor, torch.empty(0)]
        result = op.execute(tensor, context, my_rank=0, scatter_dim=1, all_tensors=all_tensors)

        self.assertEqual(result.shape, (2, 2))


class TestTreeScatter(absltest.TestCase):
    """Tests for TreeScatter."""

    def test_name(self):
        op = TreeScatter()
        self.assertEqual(op.name, "tree_scatter")


class TestDirectBroadcast(absltest.TestCase):
    """Tests for DirectBroadcast."""

    def test_name(self):
        op = DirectBroadcast()
        self.assertEqual(op.name, "direct_broadcast")

    def test_broadcast_returns_same(self):
        op = DirectBroadcast(root=0)
        tensor = torch.randn(10)
        context = CollectiveContext(
            participants=[Participant(worker_id=f"w{i}", rank=i) for i in range(4)]
        )

        all_tensors = [tensor, torch.empty(0), torch.empty(0), torch.empty(0)]
        result = op.execute(tensor, context, all_tensors=all_tensors)
        torch.testing.assert_close(result, tensor)


class TestTreeBroadcast(absltest.TestCase):
    """Tests for TreeBroadcast."""

    def test_name(self):
        op = TreeBroadcast()
        self.assertEqual(op.name, "tree_broadcast")


class TestRingBroadcast(absltest.TestCase):
    """Tests for RingBroadcast."""

    def test_name(self):
        op = RingBroadcast()
        self.assertEqual(op.name, "ring_broadcast")

    def test_supports_async(self):
        op = RingBroadcast()
        self.assertTrue(op.supports_async)


class TestCreateScatter(absltest.TestCase):
    """Tests for create_scatter factory."""

    def test_create_direct(self):
        op = create_scatter("direct", root=1)
        self.assertIsInstance(op, DirectScatter)
        self.assertEqual(op.root, 1)

    def test_create_tree(self):
        op = create_scatter("tree", root=0, branching_factor=4)
        self.assertIsInstance(op, TreeScatter)
        self.assertEqual(op.branching_factor, 4)

    def test_create_unknown_raises(self):
        with self.assertRaises(ValueError):
            create_scatter("unknown")


class TestCreateBroadcast(absltest.TestCase):
    """Tests for create_broadcast factory."""

    def test_create_tree(self):
        op = create_broadcast("tree", root=0)
        self.assertIsInstance(op, TreeBroadcast)

    def test_create_direct(self):
        op = create_broadcast("direct")
        self.assertIsInstance(op, DirectBroadcast)

    def test_create_ring(self):
        op = create_broadcast("ring")
        self.assertIsInstance(op, RingBroadcast)

    def test_create_unknown_raises(self):
        with self.assertRaises(ValueError):
            create_broadcast("unknown")


if __name__ == "__main__":
    absltest.main()
