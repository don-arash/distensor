"""Tests for communication groups."""

from absl.testing import absltest

from distensor.core.config import ParallelConfig
from distensor.core.exceptions import ConfigurationError
from distensor.sync.groups import (
    DPGroup,
    PPStage,
    TPGroup,
    WorkerPosition,
    WorkerTopology,
)


class TestWorkerPosition(absltest.TestCase):
    """Tests for WorkerPosition."""

    def test_basic_creation(self):
        pos = WorkerPosition(worker_id="w0", dp_rank=0, tp_rank=1, pp_stage=2)
        self.assertEqual(pos.worker_id, "w0")
        self.assertEqual(pos.dp_rank, 0)
        self.assertEqual(pos.tp_rank, 1)
        self.assertEqual(pos.pp_stage, 2)

    def test_negative_dp_rank_raises(self):
        with self.assertRaises(ConfigurationError):
            WorkerPosition(worker_id="w0", dp_rank=-1, tp_rank=0, pp_stage=0)

    def test_negative_tp_rank_raises(self):
        with self.assertRaises(ConfigurationError):
            WorkerPosition(worker_id="w0", dp_rank=0, tp_rank=-1, pp_stage=0)

    def test_negative_pp_stage_raises(self):
        with self.assertRaises(ConfigurationError):
            WorkerPosition(worker_id="w0", dp_rank=0, tp_rank=0, pp_stage=-1)

    def test_to_dict(self):
        pos = WorkerPosition(worker_id="w0", dp_rank=1, tp_rank=2, pp_stage=3)
        d = pos.to_dict()
        self.assertEqual(d["worker_id"], "w0")
        self.assertEqual(d["dp_rank"], 1)
        self.assertEqual(d["tp_rank"], 2)
        self.assertEqual(d["pp_stage"], 3)


class TestTPGroup(absltest.TestCase):
    """Tests for TPGroup."""

    def test_empty_group(self):
        group = TPGroup(dp_rank=0, pp_stage=0)
        self.assertEqual(group.size, 0)
        self.assertEqual(group.worker_ids, [])

    def test_group_with_workers(self):
        workers = tuple(
            WorkerPosition(worker_id=f"w{i}", dp_rank=0, tp_rank=i, pp_stage=0) for i in range(4)
        )
        group = TPGroup(dp_rank=0, pp_stage=0, workers=workers)
        self.assertEqual(group.size, 4)
        self.assertEqual(group.worker_ids, ["w0", "w1", "w2", "w3"])

    def test_get_worker_by_rank(self):
        workers = tuple(
            WorkerPosition(worker_id=f"w{i}", dp_rank=0, tp_rank=i, pp_stage=0) for i in range(4)
        )
        group = TPGroup(dp_rank=0, pp_stage=0, workers=workers)
        w = group.get_worker_by_rank(2)
        self.assertIsNotNone(w)
        self.assertEqual(w.worker_id, "w2")
        self.assertIsNone(group.get_worker_by_rank(10))


class TestPPStage(absltest.TestCase):
    """Tests for PPStage."""

    def test_first_stage(self):
        stage = PPStage(stage_id=0, dp_rank=0, prev_stage=None, next_stage=1)
        self.assertTrue(stage.is_first)
        self.assertFalse(stage.is_last)

    def test_last_stage(self):
        stage = PPStage(stage_id=3, dp_rank=0, prev_stage=2, next_stage=None)
        self.assertFalse(stage.is_first)
        self.assertTrue(stage.is_last)

    def test_middle_stage(self):
        stage = PPStage(stage_id=1, dp_rank=0, prev_stage=0, next_stage=2)
        self.assertFalse(stage.is_first)
        self.assertFalse(stage.is_last)


class TestDPGroup(absltest.TestCase):
    """Tests for DPGroup."""

    def test_empty_group(self):
        group = DPGroup(tp_rank=0, pp_stage=0)
        self.assertEqual(group.size, 0)
        self.assertEqual(group.worker_ids, [])

    def test_group_with_workers(self):
        workers = tuple(
            WorkerPosition(worker_id=f"w{i}", dp_rank=i, tp_rank=0, pp_stage=0) for i in range(4)
        )
        group = DPGroup(tp_rank=0, pp_stage=0, workers=workers)
        self.assertEqual(group.size, 4)
        self.assertEqual(group.worker_ids, ["w0", "w1", "w2", "w3"])


class TestWorkerTopology(absltest.TestCase):
    """Tests for WorkerTopology."""

    def test_simple_topology_dp_only(self):
        config = ParallelConfig(data_parallel=4)
        worker_ids = [f"w{i}" for i in range(4)]
        topology = WorkerTopology.from_worker_ids(worker_ids, config)

        self.assertEqual(topology.num_workers, 4)
        for i, pos in enumerate(topology.positions):
            self.assertEqual(pos.dp_rank, i)
            self.assertEqual(pos.tp_rank, 0)
            self.assertEqual(pos.pp_stage, 0)

    def test_simple_topology_tp_only(self):
        config = ParallelConfig(tensor_parallel=4)
        worker_ids = [f"w{i}" for i in range(4)]
        topology = WorkerTopology.from_worker_ids(worker_ids, config)

        self.assertEqual(topology.num_workers, 4)
        for i, pos in enumerate(topology.positions):
            self.assertEqual(pos.dp_rank, 0)
            self.assertEqual(pos.tp_rank, i)
            self.assertEqual(pos.pp_stage, 0)

    def test_simple_topology_pp_only(self):
        config = ParallelConfig(pipeline_parallel=4)
        worker_ids = [f"w{i}" for i in range(4)]
        topology = WorkerTopology.from_worker_ids(worker_ids, config)

        self.assertEqual(topology.num_workers, 4)
        for i, pos in enumerate(topology.positions):
            self.assertEqual(pos.dp_rank, 0)
            self.assertEqual(pos.tp_rank, 0)
            self.assertEqual(pos.pp_stage, i)

    def test_full_4d_topology(self):
        # DP=2, TP=2, PP=2 = 8 workers
        config = ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)
        worker_ids = [f"w{i}" for i in range(8)]
        topology = WorkerTopology.from_worker_ids(worker_ids, config)

        self.assertEqual(topology.num_workers, 8)

        # Verify ordering: TP varies fastest, then PP, then DP
        # w0: dp=0, tp=0, pp=0
        # w1: dp=0, tp=1, pp=0
        # w2: dp=0, tp=0, pp=1
        # w3: dp=0, tp=1, pp=1
        # w4: dp=1, tp=0, pp=0
        # ...
        expected = [
            (0, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
            (0, 1, 1),
            (1, 0, 0),
            (1, 1, 0),
            (1, 0, 1),
            (1, 1, 1),
        ]
        for i, (dp, tp, pp) in enumerate(expected):
            pos = topology.positions[i]
            self.assertEqual(pos.dp_rank, dp, f"Worker {i} dp_rank")
            self.assertEqual(pos.tp_rank, tp, f"Worker {i} tp_rank")
            self.assertEqual(pos.pp_stage, pp, f"Worker {i} pp_stage")

    def test_wrong_worker_count_raises(self):
        config = ParallelConfig(data_parallel=2, tensor_parallel=2)
        worker_ids = ["w0", "w1", "w2"]  # Should be 4
        with self.assertRaises(ConfigurationError):
            WorkerTopology.from_worker_ids(worker_ids, config)

    def test_get_position(self):
        config = ParallelConfig(data_parallel=2, tensor_parallel=2)
        worker_ids = [f"w{i}" for i in range(4)]
        topology = WorkerTopology.from_worker_ids(worker_ids, config)

        pos = topology.get_position("w1")
        self.assertIsNotNone(pos)
        self.assertEqual(pos.worker_id, "w1")
        self.assertIsNone(topology.get_position("nonexistent"))

    def test_get_worker_at(self):
        config = ParallelConfig(data_parallel=2, tensor_parallel=2)
        worker_ids = [f"w{i}" for i in range(4)]
        topology = WorkerTopology.from_worker_ids(worker_ids, config)

        pos = topology.get_worker_at(dp_rank=1, tp_rank=0, pp_stage=0)
        self.assertIsNotNone(pos)
        self.assertEqual(pos.worker_id, "w2")

    def test_get_tp_group(self):
        config = ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)
        worker_ids = [f"w{i}" for i in range(8)]
        topology = WorkerTopology.from_worker_ids(worker_ids, config)

        tp_group = topology.get_tp_group(dp_rank=0, pp_stage=0)
        self.assertEqual(tp_group.size, 2)
        self.assertEqual(tp_group.dp_rank, 0)
        self.assertEqual(tp_group.pp_stage, 0)

    def test_get_pp_stage(self):
        config = ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)
        worker_ids = [f"w{i}" for i in range(8)]
        topology = WorkerTopology.from_worker_ids(worker_ids, config)

        pp_stage = topology.get_pp_stage(dp_rank=0, stage_id=1)
        self.assertEqual(pp_stage.stage_id, 1)
        self.assertEqual(pp_stage.prev_stage, 0)
        self.assertIsNone(pp_stage.next_stage)

    def test_get_dp_group(self):
        config = ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)
        worker_ids = [f"w{i}" for i in range(8)]
        topology = WorkerTopology.from_worker_ids(worker_ids, config)

        dp_group = topology.get_dp_group(tp_rank=0, pp_stage=0)
        self.assertEqual(dp_group.size, 2)
        self.assertEqual(dp_group.tp_rank, 0)
        self.assertEqual(dp_group.pp_stage, 0)

    def test_get_all_tp_groups(self):
        config = ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)
        worker_ids = [f"w{i}" for i in range(8)]
        topology = WorkerTopology.from_worker_ids(worker_ids, config)

        groups = topology.get_all_tp_groups()
        # DP=2, PP=2 -> 4 TP groups
        self.assertEqual(len(groups), 4)

    def test_get_all_pp_stages(self):
        config = ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)
        worker_ids = [f"w{i}" for i in range(8)]
        topology = WorkerTopology.from_worker_ids(worker_ids, config)

        stages = topology.get_all_pp_stages()
        # DP=2, PP=2 -> 4 stages
        self.assertEqual(len(stages), 4)

    def test_get_all_dp_groups(self):
        config = ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)
        worker_ids = [f"w{i}" for i in range(8)]
        topology = WorkerTopology.from_worker_ids(worker_ids, config)

        groups = topology.get_all_dp_groups()
        # TP=2, PP=2 -> 4 DP groups
        self.assertEqual(len(groups), 4)

    def test_dp_neighbors_wrap_and_no_wrap(self):
        config = ParallelConfig(data_parallel=3)
        worker_ids = [f"w{i}" for i in range(3)]
        topology = WorkerTopology.from_worker_ids(worker_ids, config)

        left, right = topology.get_dp_neighbors(dp_rank=0, tp_rank=0, pp_stage=0, wrap=True)
        self.assertEqual(left.worker_id if left else None, "w2")
        self.assertEqual(right.worker_id if right else None, "w1")

        left, right = topology.get_dp_neighbors(dp_rank=0, tp_rank=0, pp_stage=0, wrap=False)
        self.assertIsNone(left)
        self.assertEqual(right.worker_id if right else None, "w1")

    def test_tp_neighbors_wrap_and_no_wrap(self):
        config = ParallelConfig(tensor_parallel=3)
        worker_ids = [f"w{i}" for i in range(3)]
        topology = WorkerTopology.from_worker_ids(worker_ids, config)

        left, right = topology.get_tp_neighbors(dp_rank=0, tp_rank=0, pp_stage=0, wrap=True)
        self.assertEqual(left.worker_id if left else None, "w2")
        self.assertEqual(right.worker_id if right else None, "w1")

        left, right = topology.get_tp_neighbors(dp_rank=0, tp_rank=0, pp_stage=0, wrap=False)
        self.assertIsNone(left)
        self.assertEqual(right.worker_id if right else None, "w1")

    def test_pp_neighbors_linear(self):
        config = ParallelConfig(pipeline_parallel=3)
        worker_ids = [f"w{i}" for i in range(3)]
        topology = WorkerTopology.from_worker_ids(worker_ids, config)

        left, right = topology.get_pp_neighbors(dp_rank=0, tp_rank=0, pp_stage=0)
        self.assertIsNone(left)
        self.assertEqual(right.worker_id if right else None, "w1")

        left, right = topology.get_pp_neighbors(dp_rank=0, tp_rank=0, pp_stage=1)
        self.assertEqual(left.worker_id if left else None, "w0")
        self.assertEqual(right.worker_id if right else None, "w2")

        left, right = topology.get_pp_neighbors(dp_rank=0, tp_rank=0, pp_stage=2)
        self.assertEqual(left.worker_id if left else None, "w1")
        self.assertIsNone(right)

    def test_neighbors_for(self):
        config = ParallelConfig(data_parallel=3)
        worker_ids = [f"w{i}" for i in range(3)]
        topology = WorkerTopology.from_worker_ids(worker_ids, config)

        info = topology.neighbors_for("w0", wrap_dp=True, wrap_tp=True)
        self.assertEqual(info["position"]["worker_id"], "w0")
        self.assertEqual(info["dp"]["left"], "w2")
        self.assertEqual(info["dp"]["right"], "w1")
        self.assertIsNone(info["tp"]["left"])
        self.assertIsNone(info["tp"]["right"])
        self.assertIsNone(info["pp"]["left"])
        self.assertIsNone(info["pp"]["right"])


if __name__ == "__main__":
    absltest.main()
