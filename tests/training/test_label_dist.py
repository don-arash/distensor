"""Tests for LabelDistributor."""

from unittest.mock import MagicMock

import torch
from absl.testing import absltest

from distensor.training.label_dist import (
    LabelDistributor,
    LabelDistStats,
    LabelSendResult,
)


class MockTopology:
    """Mock topology for testing."""

    def __init__(self, pp: int = 2, dp: int = 1):
        self.pp_degree = pp
        self.dp_degree = dp
        self.tp_degree = 1
        self.job_id = "test-job"

        # Create mock positions (like NodePosition)
        self.positions = []
        worker_idx = 0
        for dp_rank in range(dp):
            for pp_stage in range(pp):
                pos = MagicMock()
                pos.node_id = f"worker_{worker_idx}"
                pos.dp_rank = dp_rank
                pos.pp_stage = pp_stage
                pos.tp_rank = 0
                self.positions.append(pos)
                worker_idx += 1


class TestLabelSendResult(absltest.TestCase):
    """Tests for LabelSendResult dataclass."""

    def test_default_values(self):
        """Test default result values."""
        result = LabelSendResult(worker_id="worker_0", micro_batch_id=0)

        self.assertEqual(result.worker_id, "worker_0")
        self.assertEqual(result.micro_batch_id, 0)
        self.assertTrue(result.success)
        self.assertEqual(result.error, "")

    def test_failed_result(self):
        """Test failed send result."""
        result = LabelSendResult(
            worker_id="worker_0",
            micro_batch_id=0,
            success=False,
            error="Connection failed",
        )

        self.assertFalse(result.success)
        self.assertEqual(result.error, "Connection failed")


class TestLabelDistStats(absltest.TestCase):
    """Tests for LabelDistStats dataclass."""

    def test_default_values(self):
        """Test default stats values."""
        stats = LabelDistStats()

        self.assertEqual(stats.total_sends, 0)
        self.assertEqual(stats.successful_sends, 0)
        self.assertEqual(stats.failed_sends, 0)
        self.assertEqual(stats.total_bytes, 0)

    def test_avg_latency_empty(self):
        """Test average latency with no sends."""
        stats = LabelDistStats()
        self.assertEqual(stats.avg_latency_ms, 0.0)

    def test_avg_latency_computed(self):
        """Test average latency computation."""
        stats = LabelDistStats(
            successful_sends=10,
            total_latency_ms=100.0,
        )
        self.assertEqual(stats.avg_latency_ms, 10.0)


class TestLabelDistributor(absltest.TestCase):
    """Tests for LabelDistributor."""

    def test_initialization(self):
        """Test distributor initialization."""
        topology = MockTopology(pp=2, dp=2)
        client_managers = {pos.node_id: MagicMock() for pos in topology.positions}

        distributor = LabelDistributor(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
        )

        # Last stage is stage 1 (pp=2 means stages 0, 1)
        self.assertEqual(distributor._last_stage, 1)
        # Should have dp=2 workers at last stage
        self.assertEqual(len(distributor.last_stage_workers), 2)

    def test_get_last_stage_workers(self):
        """Test getting last stage workers."""
        topology = MockTopology(pp=3, dp=2)
        client_managers = {pos.node_id: MagicMock() for pos in topology.positions}

        distributor = LabelDistributor(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
        )

        # Last stage is 2 (pp=3 means stages 0, 1, 2)
        self.assertEqual(distributor._last_stage, 2)

    def test_reset_stats(self):
        """Test resetting distributor stats."""
        topology = MockTopology(pp=2)
        client_managers = {pos.node_id: MagicMock() for pos in topology.positions}

        distributor = LabelDistributor(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
        )

        # Modify stats
        distributor._stats.total_sends = 100
        distributor._stats.successful_sends = 90

        # Reset
        distributor.reset_stats()

        self.assertEqual(distributor._stats.total_sends, 0)
        self.assertEqual(distributor._stats.successful_sends, 0)

    def test_send_labels_empty_workers(self):
        """Test sending labels with no workers at last stage."""
        # Create topology with only stage 0
        topology = MagicMock()
        topology.pp_degree = 1
        topology.positions = []

        distributor = LabelDistributor(
            topology=topology,
            client_managers={},
            job_id="test-job",
        )

        labels = torch.randint(0, 10, (4,))
        results = distributor.send_labels(micro_batch_id=0, labels=labels)

        # Should return empty list when no workers
        self.assertEqual(results, [])


if __name__ == "__main__":
    absltest.main()

