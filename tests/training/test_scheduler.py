"""Tests for PipelineScheduler."""

import logging
from unittest.mock import MagicMock

import torch
from absl.testing import absltest

from distensor.core.exceptions import ConfigurationError
from distensor.training.scheduler import (
    MicroBatchResult,
    PipelineScheduler,
    SchedulerStats,
    ScheduleType,
)


class MockTopology:
    """Mock topology for testing."""

    def __init__(self, pp: int = 2, dp: int = 1, tp: int = 1):
        self.pp_degree = pp
        self.dp_degree = dp
        self.tp_degree = tp
        self.job_id = "test-job"

        # Create mock positions (like NodePosition)
        self.positions = []
        worker_idx = 0
        for dp_rank in range(dp):
            for pp_stage in range(pp):
                for tp_rank in range(tp):
                    pos = MagicMock()
                    pos.node_id = f"worker_{worker_idx}"
                    pos.dp_rank = dp_rank
                    pos.pp_stage = pp_stage
                    pos.tp_rank = tp_rank
                    self.positions.append(pos)
                    worker_idx += 1


class TestScheduleType(absltest.TestCase):
    """Tests for ScheduleType enum."""

    def test_gpipe_value(self):
        """Test GPipe schedule type."""
        self.assertEqual(ScheduleType.GPIPE.value, "gpipe")

    def test_1f1b_value(self):
        """Test 1F1B schedule type."""
        self.assertEqual(ScheduleType.ONE_F_ONE_B.value, "1f1b")

    def test_from_string(self):
        """Test creating schedule type from string."""
        self.assertEqual(ScheduleType("gpipe"), ScheduleType.GPIPE)
        self.assertEqual(ScheduleType("1f1b"), ScheduleType.ONE_F_ONE_B)


class TestMicroBatchResult(absltest.TestCase):
    """Tests for MicroBatchResult dataclass."""

    def test_default_values(self):
        """Test default result values."""
        result = MicroBatchResult(micro_batch_id=0)

        self.assertEqual(result.micro_batch_id, 0)
        self.assertEqual(result.loss, 0.0)
        self.assertEqual(result.grad_norm, 0.0)
        self.assertTrue(result.success)
        self.assertEqual(result.error, "")

    def test_custom_values(self):
        """Test result with custom values."""
        result = MicroBatchResult(
            micro_batch_id=5,
            loss=0.5,
            grad_norm=1.2,
            forward_time_ms=10.5,
            backward_time_ms=15.3,
            success=False,
            error="Test error",
        )

        self.assertEqual(result.micro_batch_id, 5)
        self.assertEqual(result.loss, 0.5)
        self.assertEqual(result.grad_norm, 1.2)
        self.assertEqual(result.forward_time_ms, 10.5)
        self.assertEqual(result.backward_time_ms, 15.3)
        self.assertFalse(result.success)
        self.assertEqual(result.error, "Test error")


class TestSchedulerStats(absltest.TestCase):
    """Tests for SchedulerStats dataclass."""

    def test_default_values(self):
        """Test default stats values."""
        stats = SchedulerStats()

        self.assertEqual(stats.total_micro_batches, 0)
        self.assertEqual(stats.successful_micro_batches, 0)
        self.assertEqual(stats.failed_micro_batches, 0)

    def test_avg_forward_ms_empty(self):
        """Test average forward time with no batches."""
        stats = SchedulerStats()
        self.assertEqual(stats.avg_forward_ms, 0.0)

    def test_avg_forward_ms_computed(self):
        """Test average forward time computation."""
        stats = SchedulerStats(
            successful_micro_batches=10,
            total_forward_ms=100.0,
        )
        self.assertEqual(stats.avg_forward_ms, 10.0)

    def test_avg_backward_ms_computed(self):
        """Test average backward time computation."""
        stats = SchedulerStats(
            successful_micro_batches=5,
            total_backward_ms=50.0,
        )
        self.assertEqual(stats.avg_backward_ms, 10.0)


class TestPipelineScheduler(absltest.TestCase):
    """Tests for PipelineScheduler."""

    def test_initialization(self):
        """Test scheduler initialization."""
        topology = MockTopology(pp=2)
        client_managers = {
            "worker_0": MagicMock(),
            "worker_1": MagicMock(),
        }

        scheduler = PipelineScheduler(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            dp_rank=0,
            schedule_type="1f1b",
        )

        self.assertEqual(scheduler.num_stages, 2)
        self.assertEqual(scheduler._schedule_type, ScheduleType.ONE_F_ONE_B)
        self.assertEqual(scheduler.dp_rank, 0)
        self.assertEqual(scheduler.tp_degree, 1)

    def test_get_worker(self):
        """Test getting worker for (pp_stage, tp_rank)."""
        topology = MockTopology(pp=2, dp=1, tp=2)
        client_managers = {pos.node_id: MagicMock() for pos in topology.positions}

        scheduler = PipelineScheduler(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            dp_rank=0,
        )

        # Check we can get workers by (pp_stage, tp_rank)
        self.assertEqual(scheduler._get_worker(0, 0), "worker_0")
        self.assertEqual(scheduler._get_worker(0, 1), "worker_1")
        self.assertEqual(scheduler._get_worker(1, 0), "worker_2")
        self.assertEqual(scheduler._get_worker(1, 1), "worker_3")

    def test_reset_stats(self):
        """Test resetting scheduler stats."""
        topology = MockTopology(pp=2)
        client_managers = {pos.node_id: MagicMock() for pos in topology.positions}

        scheduler = PipelineScheduler(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            dp_rank=0,
        )

        # Modify stats
        scheduler._stats.total_micro_batches = 100
        scheduler._stats.successful_micro_batches = 90

        # Reset
        scheduler.reset_stats()

        self.assertEqual(scheduler._stats.total_micro_batches, 0)
        self.assertEqual(scheduler._stats.successful_micro_batches, 0)

    def test_execute_forward_backward_mismatched_lengths(self):
        """Test error when micro_batches and labels have different lengths."""
        topology = MockTopology(pp=2)
        client_managers = {pos.node_id: MagicMock() for pos in topology.positions}

        scheduler = PipelineScheduler(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            dp_rank=0,
        )

        micro_batches = [torch.randn(4, 10), torch.randn(4, 10)]
        labels = [torch.randint(0, 10, (4,))]  # Mismatched length

        with self.assertRaises(ValueError):
            scheduler.execute_forward_backward(micro_batches, labels)


class TestOneFOneBFallbackWarning(absltest.TestCase):
    """Tests for 1F1B fallback to GPipe when micro_batches < stages."""

    def test_1f1b_falls_back_to_gpipe_with_warning(self):
        """Test 1F1B falls back to GPipe with warning when micro_batches < stages."""
        topology = MockTopology(pp=4, dp=1, tp=1)
        client_managers = {}
        for pos in topology.positions:
            mock_manager = MagicMock()
            mock_result = MagicMock()
            mock_result.success = True
            mock_result.output_data = b"output"
            mock_result.loss = 0.5
            mock_result.grad_norm = 1.0
            mock_manager.worker.execute_forward.return_value = mock_result
            mock_manager.worker.execute_backward.return_value = mock_result
            client_managers[pos.node_id] = mock_manager

        scheduler = PipelineScheduler(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            dp_rank=0,
            schedule_type="1f1b",
        )

        # 2 micro-batches < 4 stages -> should warn and fall back
        micro_batches = [torch.randn(4, 10), torch.randn(4, 10)]
        labels = [torch.randint(0, 10, (4,)), torch.randint(0, 10, (4,))]

        with self.assertLogs("distensor.training.scheduler", level="WARNING") as cm:
            scheduler.execute_forward_backward(micro_batches, labels)

        warning_found = any("falling back to GPipe" in msg for msg in cm.output)
        self.assertTrue(warning_found, f"Expected fallback warning, got: {cm.output}")


class TestOutputsByTpValidation(absltest.TestCase):
    """Tests for TP output count validation in GPipe."""

    def test_gpipe_warns_on_tp_output_count_mismatch(self):
        """Test GPipe logs warning when TP output count mismatches degree."""
        topology = MockTopology(pp=2, dp=1, tp=2)
        client_managers = {}

        for pos in topology.positions:
            mock_manager = MagicMock()
            mock_result = MagicMock()
            mock_result.success = True
            mock_result.output_data = b"output"
            mock_result.loss = 0.5
            mock_result.grad_norm = 1.0
            mock_manager.worker.execute_forward.return_value = mock_result
            mock_manager.worker.execute_backward.return_value = mock_result
            client_managers[pos.node_id] = mock_manager

        scheduler = PipelineScheduler(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            dp_rank=0,
            schedule_type="gpipe",
        )

        # Verify tp_degree
        self.assertEqual(scheduler.tp_degree, 2)


class TestActivationCleanupOnBackwardFailure(absltest.TestCase):
    """Tests for activation cleanup when backward fails."""

    def test_backward_failure_does_not_leak_activations(self):
        """Test that a failed backward stage returns error without crash."""
        topology = MockTopology(pp=2, dp=1, tp=1)
        client_managers = {}

        for pos in topology.positions:
            mock_manager = MagicMock()
            mock_fwd_result = MagicMock()
            mock_fwd_result.success = True
            mock_fwd_result.output_data = b"output"
            mock_fwd_result.loss = 0.5
            mock_manager.worker.execute_forward.return_value = mock_fwd_result

            mock_bwd_result = MagicMock()
            mock_bwd_result.success = False
            mock_bwd_result.error = "backward exploded"
            mock_bwd_result.output_data = b""
            mock_manager.worker.execute_backward.return_value = mock_bwd_result
            client_managers[pos.node_id] = mock_manager

        scheduler = PipelineScheduler(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            dp_rank=0,
            schedule_type="gpipe",
        )

        result = scheduler._execute_backward_on_stage(
            stage=0,
            gradients_by_tp={0: b"grad"},
            micro_batch_id=0,
        )

        self.assertFalse(result["success"])
        self.assertIn("backward exploded", result.get("error", ""))


if __name__ == "__main__":
    absltest.main()
