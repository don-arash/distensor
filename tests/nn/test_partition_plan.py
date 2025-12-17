"""Tests for PartitionPlan class."""

from absl.testing import absltest

from distensor.core.config import ParallelConfig
from distensor.nn import PartitionPlan, StageInfo, StageMapping, TensorParallelSpec
from distensor.nn.sharding import Shard


class StageInfoTest(absltest.TestCase):
    """Tests for StageInfo dataclass."""

    def test_create_stage_info(self) -> None:
        """Test basic StageInfo creation."""
        info = StageInfo(
            stage_id=0,
            modules=("layer.0", "layer.1"),
            estimated_memory_gb=8.5,
            estimated_params=1_000_000,
        )
        self.assertEqual(info.stage_id, 0)
        self.assertEqual(info.modules, ("layer.0", "layer.1"))
        self.assertEqual(info.estimated_memory_gb, 8.5)
        self.assertEqual(info.estimated_params, 1_000_000)

    def test_to_dict(self) -> None:
        """Test serialization."""
        info = StageInfo(stage_id=0, modules=("layer.0",))
        d = info.to_dict()
        self.assertEqual(d["stage_id"], 0)
        self.assertEqual(d["modules"], ["layer.0"])


class PartitionPlanCreationTest(absltest.TestCase):
    """Tests for creating PartitionPlan instances."""

    def test_from_sharding_basic(self) -> None:
        """Test creation from sharding config."""
        mapping = StageMapping.from_dict(
            {
                0: ["layer.0", "layer.1"],
                1: ["layer.2", "layer.3"],
            }
        )
        config = ParallelConfig(pipeline_parallel=2, data_parallel=2)

        plan = PartitionPlan.from_sharding(mapping, config)

        self.assertEqual(plan.num_stages, 2)
        self.assertEqual(plan.total_workers, 4)  # 2 PP * 2 DP
        self.assertEqual(plan.dp_replicas, 2)
        self.assertEqual(plan.workers_per_replica, 2)

    def test_from_sharding_with_tp(self) -> None:
        """Test creation with tensor parallelism."""
        mapping = StageMapping.from_dict(
            {
                0: ["layer.0"],
                1: ["layer.1"],
            }
        )
        config = ParallelConfig(
            pipeline_parallel=2,
            tensor_parallel=2,
            data_parallel=4,
        )
        tp_spec = TensorParallelSpec({"layer.*.weight": Shard(dim=0)})

        plan = PartitionPlan.from_sharding(mapping, config, tp_spec)

        self.assertEqual(plan.num_stages, 2)
        self.assertEqual(plan.total_workers, 16)  # 2 PP * 2 TP * 4 DP
        self.assertEqual(plan.workers_per_replica, 4)  # 2 PP * 2 TP
        self.assertEqual(plan.dp_replicas, 4)

    def test_from_sharding_with_stats(self) -> None:
        """Test creation with stage statistics."""
        mapping = StageMapping.from_dict(
            {
                0: ["layer.0"],
                1: ["layer.1"],
            }
        )
        config = ParallelConfig(pipeline_parallel=2)
        stats = {
            0: {"memory_gb": 8.0, "params": 1_000_000, "flops": 1_000_000_000},
            1: {"memory_gb": 7.5, "params": 900_000, "flops": 900_000_000},
        }

        plan = PartitionPlan.from_sharding(mapping, config, stage_stats=stats)

        self.assertAlmostEqual(plan.stages[0].estimated_memory_gb, 8.0)
        self.assertEqual(plan.stages[0].estimated_params, 1_000_000)
        self.assertAlmostEqual(plan.stages[1].estimated_memory_gb, 7.5)


class PartitionPlanPropertiesTest(absltest.TestCase):
    """Tests for PartitionPlan properties."""

    def test_total_params(self) -> None:
        """Test total_params aggregation."""
        plan = PartitionPlan(
            stages=(
                StageInfo(stage_id=0, modules=(), estimated_params=100),
                StageInfo(stage_id=1, modules=(), estimated_params=200),
            ),
        )
        self.assertEqual(plan.total_params, 300)

    def test_total_memory_gb(self) -> None:
        """Test total_memory_gb aggregation."""
        plan = PartitionPlan(
            stages=(
                StageInfo(stage_id=0, modules=(), estimated_memory_gb=8.0),
                StageInfo(stage_id=1, modules=(), estimated_memory_gb=7.0),
            ),
        )
        self.assertAlmostEqual(plan.total_memory_gb, 15.0)


class PartitionPlanVisualizationTest(absltest.TestCase):
    """Tests for visualization methods."""

    def test_summary(self) -> None:
        """Test summary generation."""
        mapping = StageMapping.from_dict(
            {
                0: ["layer.0"],
                1: ["layer.1"],
            }
        )
        config = ParallelConfig(pipeline_parallel=2, data_parallel=2)
        plan = PartitionPlan.from_sharding(mapping, config)

        summary = plan.summary()

        self.assertIn("Partition Plan Summary", summary)
        self.assertIn("Stage 0", summary)
        self.assertIn("Stage 1", summary)
        self.assertIn("Total workers", summary)

    def test_visualize(self) -> None:
        """Test ASCII visualization."""
        mapping = StageMapping.from_dict(
            {
                0: ["embed", "layer.0"],
                1: ["layer.1", "head"],
            }
        )
        config = ParallelConfig(
            pipeline_parallel=2,
            tensor_parallel=2,
            data_parallel=4,
        )
        plan = PartitionPlan.from_sharding(mapping, config)

        viz = plan.visualize()

        self.assertIn("Pipeline Stage Layout", viz)
        self.assertIn("TP=2", viz)
        self.assertIn("PP=2", viz)
        self.assertIn("DP=4", viz)
        self.assertIn("Stage 0", viz)
        self.assertIn("embed", viz)

    def test_to_dict(self) -> None:
        """Test serialization."""
        mapping = StageMapping.from_dict(
            {
                0: ["layer.0"],
                1: ["layer.1"],
            }
        )
        config = ParallelConfig(pipeline_parallel=2)
        plan = PartitionPlan.from_sharding(mapping, config)

        d = plan.to_dict()

        self.assertEqual(len(d["stages"]), 2)
        self.assertEqual(d["total_workers"], 2)
        self.assertIsNotNone(d["parallel_config"])


if __name__ == "__main__":
    absltest.main()
