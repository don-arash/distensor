"""Tests for network topology handling."""

import numpy as np
from absl.testing import absltest

from distensor.primitives import NetworkTopology, Participant, select_optimal_algorithm


class TestNetworkTopology(absltest.TestCase):
    """Tests for NetworkTopology."""

    def test_homogeneous_creation(self):
        topology = NetworkTopology.homogeneous(4, bandwidth_gbps=10.0, latency_ms=1.0)
        self.assertEqual(topology.n_participants, 4)
        self.assertEqual(topology.get_bandwidth(0, 1), 10.0)
        self.assertEqual(topology.get_latency(0, 1), 1.0)

    def test_self_connection(self):
        topology = NetworkTopology.homogeneous(2)
        self.assertEqual(topology.get_latency(0, 0), 0.0)
        self.assertEqual(topology.get_bandwidth(0, 0), np.inf)

    def test_from_participants(self):
        participants = [
            Participant(worker_id=f"w{i}", rank=i)
            for i in range(3)
        ]
        topology = NetworkTopology.from_participants(
            participants, default_bandwidth_gbps=25.0, default_latency_ms=0.5
        )
        self.assertEqual(topology.n_participants, 3)
        self.assertEqual(topology.get_bandwidth(0, 1), 25.0)
        self.assertEqual(topology.get_latency(0, 1), 0.5)

    def test_is_homogeneous_true(self):
        topology = NetworkTopology.homogeneous(4)
        self.assertTrue(topology.is_homogeneous())

    def test_is_homogeneous_false(self):
        topology = NetworkTopology.homogeneous(4)
        # Modify one connection
        topology.bandwidth_matrix[0, 1] = 100.0
        self.assertFalse(topology.is_homogeneous())

    def test_ring_order_homogeneous(self):
        topology = NetworkTopology.homogeneous(4)
        ring = topology.get_ring_order()
        self.assertEqual(ring, [0, 1, 2, 3])

    def test_ring_order_cached(self):
        topology = NetworkTopology.homogeneous(4)
        ring1 = topology.get_ring_order()
        ring2 = topology.get_ring_order()
        self.assertIs(ring1, ring2)

    def test_get_tree_root(self):
        topology = NetworkTopology.homogeneous(4)
        root = topology.get_tree_root()
        # With homogeneous latency, should pick first (0)
        self.assertIn(root, range(4))

    def test_get_tree_structure(self):
        topology = NetworkTopology.homogeneous(7)
        tree = topology.get_tree_structure(root=0, branching_factor=2)

        # Root should have children
        self.assertIn(0, tree)
        self.assertEqual(len(tree[0]), 2)

    def test_estimate_ring_time(self):
        topology = NetworkTopology.homogeneous(4, bandwidth_gbps=100.0, latency_ms=0.1)
        time = topology.estimate_ring_time(data_size_bytes=1024 * 1024)  # 1MB
        self.assertGreater(time, 0)

    def test_estimate_tree_time(self):
        topology = NetworkTopology.homogeneous(4, bandwidth_gbps=100.0, latency_ms=0.1)
        time = topology.estimate_tree_time(data_size_bytes=1024 * 1024)
        self.assertGreater(time, 0)

    def test_update_measurements(self):
        topology = NetworkTopology.homogeneous(4)
        topology.update_measurements(0, 1, bandwidth_gbps=50.0, latency_ms=2.0)
        self.assertEqual(topology.get_bandwidth(0, 1), 50.0)
        self.assertEqual(topology.get_latency(0, 1), 2.0)

    def test_avg_bandwidth(self):
        topology = NetworkTopology.homogeneous(4, bandwidth_gbps=20.0)
        avg = topology.avg_bandwidth()
        self.assertAlmostEqual(avg, 20.0)

    def test_min_bandwidth(self):
        topology = NetworkTopology.homogeneous(4, bandwidth_gbps=20.0)
        topology.bandwidth_matrix[0, 1] = 5.0
        self.assertEqual(topology.min_bandwidth(), 5.0)


class TestSelectOptimalAlgorithm(absltest.TestCase):
    """Tests for algorithm selection."""

    def test_small_tensor_prefers_tree(self):
        topology = NetworkTopology.homogeneous(4)
        algo = select_optimal_algorithm(
            tensor_size_bytes=100 * 1024,  # 100KB
            topology=topology,
        )
        self.assertEqual(algo, "tree")

    def test_large_tensor_prefers_ring(self):
        topology = NetworkTopology.homogeneous(4)
        algo = select_optimal_algorithm(
            tensor_size_bytes=100 * 1024 * 1024,  # 100MB
            topology=topology,
        )
        self.assertEqual(algo, "ring")

    def test_single_participant(self):
        topology = NetworkTopology.homogeneous(1)
        algo = select_optimal_algorithm(
            tensor_size_bytes=1024,
            topology=topology,
        )
        self.assertEqual(algo, "direct")

    def test_heterogeneous_prefers_hierarchical(self):
        topology = NetworkTopology.homogeneous(4)
        # Make it heterogeneous
        topology.bandwidth_matrix[0, 1] = 100.0
        topology.bandwidth_matrix[2, 3] = 1.0

        algo = select_optimal_algorithm(
            tensor_size_bytes=10 * 1024 * 1024,
            topology=topology,
            available_algorithms=["ring", "hierarchical"],
        )
        self.assertEqual(algo, "hierarchical")


if __name__ == "__main__":
    absltest.main()

