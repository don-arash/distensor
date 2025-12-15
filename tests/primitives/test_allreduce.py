"""Tests for AllReduce implementations."""

import torch
from absl.testing import absltest

from distensor.primitives import (
    ButterflyAllReduce,
    CollectiveContext,
    DirectAllReduce,
    HierarchicalAllReduce,
    NetworkTopology,
    Participant,
    RecursiveHalvingDoublingAllReduce,
    ReduceOp,
    RingAllReduce,
    TreeAllReduce,
    create_allreduce,
    select_allreduce_algorithm,
)


class TestRingAllReduce(absltest.TestCase):
    """Tests for RingAllReduce."""

    def test_name(self):
        op = RingAllReduce()
        self.assertEqual(op.name, "ring_allreduce")

    def test_single_participant(self):
        op = RingAllReduce()
        tensor = torch.randn(10)
        context = CollectiveContext(
            participants=[Participant(worker_id="w0", rank=0)]
        )
        result = op.execute(tensor, context)
        torch.testing.assert_close(result, tensor)

    def test_simulation_mode_sum(self):
        op = RingAllReduce(reduce_op=ReduceOp.SUM)
        participants = [Participant(worker_id=f"w{i}", rank=i) for i in range(4)]
        context = CollectiveContext(participants=participants)

        all_tensors = [torch.ones(5) * (i + 1) for i in range(4)]
        result = op.execute(torch.zeros(5), context, all_tensors=all_tensors)

        expected = torch.ones(5) * 10  # 1+2+3+4
        torch.testing.assert_close(result, expected)

    def test_simulation_mode_avg(self):
        op = RingAllReduce(reduce_op=ReduceOp.AVG)
        participants = [Participant(worker_id=f"w{i}", rank=i) for i in range(4)]
        context = CollectiveContext(participants=participants)

        all_tensors = [torch.ones(5) * (i + 1) for i in range(4)]
        result = op.execute(torch.zeros(5), context, all_tensors=all_tensors)

        expected = torch.ones(5) * 2.5  # (1+2+3+4)/4
        torch.testing.assert_close(result, expected)

    def test_estimate_time(self):
        op = RingAllReduce()
        participants = [Participant(worker_id=f"w{i}", rank=i) for i in range(4)]
        context = CollectiveContext(participants=participants)

        time = op.estimate_time(1024 * 1024, context)
        self.assertGreater(time, 0)

    def test_supports_async(self):
        op = RingAllReduce()
        self.assertTrue(op.supports_async)


class TestTreeAllReduce(absltest.TestCase):
    """Tests for TreeAllReduce."""

    def test_name(self):
        op = TreeAllReduce()
        self.assertEqual(op.name, "tree_allreduce")

    def test_simulation_mode(self):
        op = TreeAllReduce()
        participants = [Participant(worker_id=f"w{i}", rank=i) for i in range(3)]
        context = CollectiveContext(participants=participants)

        all_tensors = [torch.ones(5) for _ in range(3)]
        result = op.execute(torch.zeros(5), context, all_tensors=all_tensors)

        expected = torch.ones(5) * 3
        torch.testing.assert_close(result, expected)

    def test_branching_factor(self):
        op = TreeAllReduce(branching_factor=4)
        self.assertEqual(op.branching_factor, 4)


class TestHierarchicalAllReduce(absltest.TestCase):
    """Tests for HierarchicalAllReduce."""

    def test_name(self):
        op = HierarchicalAllReduce()
        self.assertEqual(op.name, "hierarchical_allreduce")

    def test_local_size(self):
        op = HierarchicalAllReduce(local_size=4)
        self.assertEqual(op.local_size, 4)

    def test_simulation_mode(self):
        op = HierarchicalAllReduce()
        participants = [Participant(worker_id=f"w{i}", rank=i) for i in range(8)]
        context = CollectiveContext(participants=participants)

        all_tensors = [torch.ones(5) for _ in range(8)]
        result = op.execute(torch.zeros(5), context, all_tensors=all_tensors)

        expected = torch.ones(5) * 8
        torch.testing.assert_close(result, expected)


class TestDirectAllReduce(absltest.TestCase):
    """Tests for DirectAllReduce."""

    def test_name(self):
        op = DirectAllReduce()
        self.assertEqual(op.name, "direct_allreduce")

    def test_simulation_mode(self):
        op = DirectAllReduce()
        participants = [Participant(worker_id=f"w{i}", rank=i) for i in range(2)]
        context = CollectiveContext(participants=participants)

        all_tensors = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]
        result = op.execute(torch.zeros(2), context, all_tensors=all_tensors)

        expected = torch.tensor([4.0, 6.0])
        torch.testing.assert_close(result, expected)


class TestButterflyAllReduce(absltest.TestCase):
    """Tests for ButterflyAllReduce."""

    def test_name(self):
        op = ButterflyAllReduce()
        self.assertEqual(op.name, "butterfly_allreduce")


class TestRecursiveHalvingDoublingAllReduce(absltest.TestCase):
    """Tests for RecursiveHalvingDoublingAllReduce."""

    def test_name(self):
        op = RecursiveHalvingDoublingAllReduce()
        self.assertEqual(op.name, "recursive_halving_doubling_allreduce")


class TestCreateAllreduce(absltest.TestCase):
    """Tests for create_allreduce factory."""

    def test_create_ring(self):
        op = create_allreduce("ring")
        self.assertIsInstance(op, RingAllReduce)

    def test_create_tree(self):
        op = create_allreduce("tree")
        self.assertIsInstance(op, TreeAllReduce)

    def test_create_hierarchical(self):
        op = create_allreduce("hierarchical", local_size=4)
        self.assertIsInstance(op, HierarchicalAllReduce)
        self.assertEqual(op.local_size, 4)

    def test_create_with_reduce_op(self):
        op = create_allreduce("ring", reduce_op=ReduceOp.AVG)
        self.assertEqual(op.reduce_op, ReduceOp.AVG)

    def test_create_unknown_raises(self):
        with self.assertRaises(ValueError):
            create_allreduce("unknown_algorithm")


class TestSelectAllreduceAlgorithm(absltest.TestCase):
    """Tests for select_allreduce_algorithm."""

    def test_selection(self):
        topology = NetworkTopology.homogeneous(4)
        algo = select_allreduce_algorithm(1024 * 1024 * 10, topology)
        self.assertIn(algo, ["ring", "tree", "hierarchical", "direct", "butterfly"])


if __name__ == "__main__":
    absltest.main()

