"""Tests for core.config module."""

from absl.testing import absltest

from distensor.core.config import (
    AllReduceOp,
    JobConfig,
    OptimizerStrategy,
    ParallelConfig,
    PipelineSchedule,
    Requirements,
)
from distensor.core.exceptions import ConfigurationError


class ParallelConfigTest(absltest.TestCase):
    def test_default_config(self) -> None:
        config = ParallelConfig()
        self.assertEqual(config.data_parallel, 1)
        self.assertEqual(config.tensor_parallel, 1)
        self.assertEqual(config.pipeline_parallel, 1)
        self.assertEqual(config.sequence_parallel, 1)
        self.assertEqual(config.allreduce_op, "ring")

    def test_custom_config(self) -> None:
        # ``sequence_parallel`` omitted — SP > 1 is explicitly unsupported
        # (see test_sequence_parallel_gt_one_not_implemented). This test
        # just exercises the other three non-default degrees.
        config = ParallelConfig(
            data_parallel=8,
            tensor_parallel=2,
            pipeline_parallel=4,
            allreduce_op="tree",
        )
        self.assertEqual(config.data_parallel, 8)
        self.assertEqual(config.tensor_parallel, 2)
        self.assertEqual(config.pipeline_parallel, 4)
        self.assertEqual(config.sequence_parallel, 1)
        self.assertEqual(config.allreduce_op, "tree")

    def test_total_workers_calculation(self) -> None:
        config = ParallelConfig(
            data_parallel=8,
            tensor_parallel=2,
            pipeline_parallel=4,
        )
        self.assertEqual(config.total_workers, 64)

    def test_invalid_data_parallel(self) -> None:
        with self.assertRaises(ConfigurationError) as cm:
            ParallelConfig(data_parallel=0)
        self.assertIn("data_parallel must be >= 1", str(cm.exception))

    def test_invalid_tensor_parallel(self) -> None:
        with self.assertRaises(ConfigurationError) as cm:
            ParallelConfig(tensor_parallel=-1)
        self.assertIn("tensor_parallel must be >= 1", str(cm.exception))

    def test_invalid_pipeline_parallel(self) -> None:
        with self.assertRaises(ConfigurationError) as cm:
            ParallelConfig(pipeline_parallel=0)
        self.assertIn("pipeline_parallel must be >= 1", str(cm.exception))

    def test_invalid_sequence_parallel(self) -> None:
        with self.assertRaises(ConfigurationError) as cm:
            ParallelConfig(sequence_parallel=0)
        self.assertIn("sequence_parallel must be >= 1", str(cm.exception))

    def test_sequence_parallel_gt_one_not_implemented(self) -> None:
        """SP is declared in proto + config but not wired end-to-end.

        The worker-side topology drops sp_rank, the sync layer has no SP
        collectives, and no kernel partitions activations along the
        sequence dim. Accepting ``sequence_parallel > 1`` silently would
        ship misconfigured runs that still look like DP x TP x PP — the
        silent-stub shape the 2026-04-17 audit was chasing. Fail loud
        until SP lands.
        """
        with self.assertRaises(ConfigurationError) as cm:
            ParallelConfig(sequence_parallel=2)
        msg = str(cm.exception)
        self.assertIn("sequence_parallel", msg)
        self.assertIn("not yet implemented", msg)

    def test_allreduce_op_accepts_valid_string(self) -> None:
        # Strings are coerced to AllReduceOp enum at construction time
        config = ParallelConfig(allreduce_op="tree")
        self.assertEqual(config.allreduce_op, AllReduceOp.TREE)
        self.assertEqual(config.allreduce_op, "tree")  # StrEnum compares to str

    def test_allreduce_op_accepts_enum(self) -> None:
        config = ParallelConfig(allreduce_op=AllReduceOp.BUTTERFLY)
        self.assertEqual(config.allreduce_op, AllReduceOp.BUTTERFLY)

    def test_invalid_allreduce_op_raises(self) -> None:
        with self.assertRaises(ConfigurationError):
            ParallelConfig(allreduce_op="typo")

    def test_invalid_pipeline_schedule_raises(self) -> None:
        with self.assertRaises(ConfigurationError):
            ParallelConfig(pipeline_schedule="invalid")

    def test_invalid_optimizer_strategy_raises(self) -> None:
        with self.assertRaises(ConfigurationError):
            ParallelConfig(optimizer_strategy="invalid")

    def test_total_workers_excludes_sequence_parallel(self) -> None:
        # ``sequence_parallel`` > 1 is not yet implemented end-to-end;
        # the hub's TopologyRegistry iterates over sp_degree as a
        # forward-compat hook. Keep the invariant documented: the
        # worker-count ignores SP regardless.
        config = ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)
        self.assertEqual(config.total_workers, 8)

    def test_optimizer_strategy_enum(self) -> None:
        config = ParallelConfig(optimizer_strategy=OptimizerStrategy.ZERO3)
        self.assertEqual(config.optimizer_strategy, "zero3")

    def test_pipeline_schedule_enum(self) -> None:
        config = ParallelConfig(pipeline_schedule=PipelineSchedule.GPIPE)
        self.assertEqual(config.pipeline_schedule, "gpipe")

    def test_config_is_frozen(self) -> None:
        config = ParallelConfig(data_parallel=4)
        with self.assertRaises(AttributeError):
            config.data_parallel = 8  # type: ignore[misc]

    def test_to_dict(self) -> None:
        config = ParallelConfig(data_parallel=8, tensor_parallel=2)
        result = config.to_dict()
        self.assertEqual(result["data_parallel"], 8)
        self.assertEqual(result["tensor_parallel"], 2)
        self.assertEqual(result["pipeline_parallel"], 1)


class RequirementsTest(absltest.TestCase):
    def test_default_requirements(self) -> None:
        req = Requirements()
        self.assertIsNone(req.min_gpu_memory_gb)
        self.assertIsNone(req.gpu_types)
        self.assertIsNone(req.regions)
        self.assertIsNone(req.max_workers)

    def test_custom_requirements(self) -> None:
        req = Requirements(
            min_gpu_memory_gb=24.0,
            gpu_types=["A100", "H100"],
            regions=["us-west-2"],
            max_workers=64,
        )
        self.assertEqual(req.min_gpu_memory_gb, 24.0)
        self.assertEqual(req.gpu_types, ["A100", "H100"])
        self.assertEqual(req.regions, ["us-west-2"])
        self.assertEqual(req.max_workers, 64)

    def test_invalid_gpu_memory(self) -> None:
        with self.assertRaises(ConfigurationError) as cm:
            Requirements(min_gpu_memory_gb=-1.0)
        self.assertIn("min_gpu_memory_gb must be positive", str(cm.exception))

    def test_invalid_max_workers(self) -> None:
        with self.assertRaises(ConfigurationError) as cm:
            Requirements(max_workers=0)
        self.assertIn("max_workers must be >= 1", str(cm.exception))

    def test_requirements_is_frozen(self) -> None:
        req = Requirements(min_gpu_memory_gb=24.0)
        with self.assertRaises(AttributeError):
            req.min_gpu_memory_gb = 48.0  # type: ignore[misc]

    def test_to_dict(self) -> None:
        req = Requirements(min_gpu_memory_gb=24.0, gpu_types=["A100"])
        result = req.to_dict()
        self.assertEqual(result["min_gpu_memory_gb"], 24.0)
        self.assertEqual(result["gpu_types"], ["A100"])


class JobConfigTest(absltest.TestCase):
    def test_default_job_config(self) -> None:
        config = JobConfig()
        self.assertEqual(config.timeout_hours, 24.0)
        self.assertEqual(config.packages, [])
        self.assertEqual(config.environment, {})

    def test_custom_job_config(self) -> None:
        config = JobConfig(
            timeout_hours=48.0,
            packages=["transformers>=4.35"],
            environment={"CUDA_VISIBLE_DEVICES": "0,1"},
        )
        self.assertEqual(config.timeout_hours, 48.0)
        self.assertEqual(config.packages, ["transformers>=4.35"])
        self.assertEqual(config.environment, {"CUDA_VISIBLE_DEVICES": "0,1"})

    def test_invalid_timeout(self) -> None:
        with self.assertRaises(ConfigurationError) as cm:
            JobConfig(timeout_hours=0)
        self.assertIn("timeout_hours must be positive", str(cm.exception))

    def test_job_config_is_frozen(self) -> None:
        config = JobConfig(timeout_hours=48.0)
        with self.assertRaises(AttributeError):
            config.timeout_hours = 24.0  # type: ignore[misc]

    def test_to_dict(self) -> None:
        config = JobConfig(
            timeout_hours=48.0,
            packages=["torch>=2.0"],
            environment={"DEBUG": "1"},
        )
        result = config.to_dict()
        self.assertEqual(result["timeout_hours"], 48.0)
        self.assertEqual(result["packages"], ["torch>=2.0"])
        self.assertEqual(result["environment"], {"DEBUG": "1"})


if __name__ == "__main__":
    absltest.main()
