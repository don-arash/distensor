"""Tests for TP sharding in ShardLoader and PipelineScheduler."""

from unittest.mock import MagicMock

from absl.testing import absltest

from distensor.core.exceptions import ConfigurationError
from distensor.training.scheduler import PipelineScheduler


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


class TestSchedulerDPRankScoping(absltest.TestCase):
    """Tests for dp_rank scoping in PipelineScheduler."""

    def test_scheduler_requires_dp_rank(self):
        """Test scheduler is scoped to a specific dp_rank."""
        topology = MockTopology(pp=2, dp=2, tp=1)
        client_managers = {pos.node_id: MagicMock() for pos in topology.positions}

        scheduler = PipelineScheduler(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            dp_rank=0,
        )

        self.assertEqual(scheduler.dp_rank, 0)
        self.assertEqual(scheduler.num_stages, 2)
        self.assertEqual(scheduler.tp_degree, 1)

    def test_scheduler_only_uses_workers_for_dp_rank(self):
        """Test scheduler only accesses workers for its dp_rank."""
        topology = MockTopology(pp=2, dp=2, tp=2)
        client_managers = {pos.node_id: MagicMock() for pos in topology.positions}

        scheduler = PipelineScheduler(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            dp_rank=1,  # Use dp_rank=1
        )

        # Scheduler should only have workers for dp_rank=1
        # With pp=2, tp=2, dp=2, workers for dp_rank=1 are worker_4..7
        expected_workers = {"worker_4", "worker_5", "worker_6", "worker_7"}
        actual_workers = set(scheduler._workers.values())
        self.assertEqual(actual_workers, expected_workers)

    def test_scheduler_missing_worker_raises(self):
        """Test scheduler raises ConfigurationError if worker missing for dp_rank."""
        topology = MockTopology(pp=2, dp=1, tp=2)
        # Only provide some workers
        client_managers = {"worker_0": MagicMock(), "worker_1": MagicMock()}

        # Remove worker_2 and worker_3 from topology
        topology.positions = topology.positions[:2]

        with self.assertRaises(ConfigurationError):
            PipelineScheduler(
                topology=topology,
                client_managers=client_managers,
                job_id="test-job",
                dp_rank=0,
            )


class TestSchedulerTPShardedRouting(absltest.TestCase):
    """Tests for TP-sharded activation routing in scheduler."""

    def _make_scheduler_with_mocked_workers(self, pp: int, tp: int):
        """Helper to create scheduler with mocked worker clients."""
        topology = MockTopology(pp=pp, dp=1, tp=tp)
        client_managers = {}

        for pos in topology.positions:
            mock_manager = MagicMock()
            # Mock forward result
            mock_forward_result = MagicMock()
            mock_forward_result.success = True
            mock_forward_result.output_data = f"output_stage{pos.pp_stage}_tp{pos.tp_rank}".encode()
            mock_forward_result.loss = 0.5  # Same loss for all
            mock_manager.worker.execute_forward.return_value = mock_forward_result
            # Mock backward result
            mock_backward_result = MagicMock()
            mock_backward_result.success = True
            mock_backward_result.output_data = f"grad_stage{pos.pp_stage}_tp{pos.tp_rank}".encode()
            mock_backward_result.grad_norm = 1.0
            mock_manager.worker.execute_backward.return_value = mock_backward_result
            client_managers[pos.node_id] = mock_manager

        return PipelineScheduler(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            dp_rank=0,
        ), client_managers

    def test_forward_routes_per_tp_rank(self):
        """Test forward pass routes activations per tp_rank."""
        scheduler, clients = self._make_scheduler_with_mocked_workers(pp=2, tp=2)

        # Create activations_by_tp
        activations_by_tp = {
            0: b"input_tp0",
            1: b"input_tp1",
        }

        result = scheduler._execute_forward_on_stage(
            stage=0,
            activations_by_tp=activations_by_tp,
            labels=None,
            micro_batch_id=0,
        )

        self.assertTrue(result["success"])
        outputs_by_tp = result["outputs_by_tp"]
        self.assertEqual(len(outputs_by_tp), 2)

        # Verify each TP worker received its corresponding activation
        for tp_rank in range(2):
            worker_id = f"worker_{tp_rank}"  # stage 0, tp_rank varies
            call_args = clients[worker_id].worker.execute_forward.call_args
            self.assertEqual(call_args.kwargs["activations"], activations_by_tp[tp_rank])

    def test_backward_routes_per_tp_rank(self):
        """Test backward pass routes gradients per tp_rank."""
        scheduler, clients = self._make_scheduler_with_mocked_workers(pp=2, tp=2)

        gradients_by_tp = {
            0: b"grad_tp0",
            1: b"grad_tp1",
        }

        result = scheduler._execute_backward_on_stage(
            stage=1,
            gradients_by_tp=gradients_by_tp,
            micro_batch_id=0,
        )

        self.assertTrue(result["success"])
        outputs_by_tp = result["outputs_by_tp"]
        self.assertEqual(len(outputs_by_tp), 2)

        # Verify each TP worker received its corresponding gradient
        for tp_rank in range(2):
            worker_id = f"worker_{2 + tp_rank}"  # stage 1, tp_rank varies
            call_args = clients[worker_id].worker.execute_backward.call_args
            self.assertEqual(call_args.kwargs["gradients"], gradients_by_tp[tp_rank])


class TestSchedulerReplicatedLossInvariant(absltest.TestCase):
    """Tests for replicated-loss invariant at last stage."""

    def test_last_stage_loss_must_be_replicated(self):
        """Test last stage raises error if loss differs across TP ranks."""
        topology = MockTopology(pp=2, dp=1, tp=2)
        client_managers = {}

        for pos in topology.positions:
            mock_manager = MagicMock()
            mock_result = MagicMock()
            mock_result.success = True
            mock_result.output_data = b"output"
            # Different loss for different tp_ranks on last stage
            if pos.pp_stage == 1 and pos.tp_rank == 0:
                mock_result.loss = 0.5
            elif pos.pp_stage == 1 and pos.tp_rank == 1:
                mock_result.loss = 0.7  # Different! Should trigger error
            else:
                mock_result.loss = 0.0
            mock_manager.worker.execute_forward.return_value = mock_result
            client_managers[pos.node_id] = mock_manager

        scheduler = PipelineScheduler(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            dp_rank=0,
        )

        activations_by_tp = {0: b"input", 1: b"input"}

        with self.assertRaises(ConfigurationError) as ctx:
            scheduler._execute_forward_on_stage(
                stage=1,  # Last stage
                activations_by_tp=activations_by_tp,
                labels=b"labels",
                micro_batch_id=0,
            )

        self.assertIn("loss differs across TP ranks", str(ctx.exception))
        self.assertIn("replicated", str(ctx.exception).lower())

    def test_last_stage_same_loss_passes(self):
        """Test last stage with same loss across TP ranks succeeds."""
        topology = MockTopology(pp=2, dp=1, tp=2)
        client_managers = {}

        for pos in topology.positions:
            mock_manager = MagicMock()
            mock_result = MagicMock()
            mock_result.success = True
            mock_result.output_data = b"output"
            mock_result.loss = 0.5  # Same loss for all
            mock_manager.worker.execute_forward.return_value = mock_result
            client_managers[pos.node_id] = mock_manager

        scheduler = PipelineScheduler(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            dp_rank=0,
        )

        activations_by_tp = {0: b"input", 1: b"input"}

        result = scheduler._execute_forward_on_stage(
            stage=1,  # Last stage
            activations_by_tp=activations_by_tp,
            labels=b"labels",
            micro_batch_id=0,
        )

        self.assertTrue(result["success"])
        self.assertAlmostEqual(result["loss"], 0.5)


if __name__ == "__main__":
    absltest.main()
