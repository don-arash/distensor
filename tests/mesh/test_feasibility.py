"""Tests for mesh.feasibility module."""

from absl.testing import absltest

import distensor as ds
from distensor.core.config import ParallelConfig
from distensor.mesh.feasibility import analyze_config_feasibility
from distensor.mesh.types import ModelProfile


class AnalyzeConfigFeasibilityTest(absltest.TestCase):
    def setUp(self) -> None:
        ds.reset()
        ds.init(mode="local")

    def tearDown(self) -> None:
        ds.reset()

    def test_feasible_config(self) -> None:
        profile = ModelProfile(
            total_params=10_000_000,
            trainable_params=10_000_000,
            param_memory_bytes=40_000_000,
            estimated_activation_memory_bytes=80_000_000,
        )
        config = ParallelConfig(data_parallel=4)

        report = analyze_config_feasibility(profile, config)

        # Local mode is always feasible
        self.assertTrue(report.feasible)
        self.assertEqual(report.workers_required, 4)

    def test_workers_required_calculation(self) -> None:
        profile = ModelProfile(
            total_params=10_000_000,
            trainable_params=10_000_000,
            param_memory_bytes=40_000_000,
        )
        config = ParallelConfig(
            data_parallel=4,
            tensor_parallel=2,
            pipeline_parallel=2,
        )

        report = analyze_config_feasibility(profile, config)

        # 4 * 2 * 2 = 16 workers
        self.assertEqual(report.workers_required, 16)

    def test_memory_per_stage(self) -> None:
        profile = ModelProfile(
            total_params=10_000_000,
            trainable_params=10_000_000,
            param_memory_bytes=40_000_000,
        )
        config = ParallelConfig(pipeline_parallel=2)

        report = analyze_config_feasibility(profile, config)

        # Should have memory estimates for each stage
        self.assertEqual(len(report.estimated_memory_per_stage), 2)

    def test_throughput_estimate(self) -> None:
        profile = ModelProfile(
            total_params=10_000_000,
            trainable_params=10_000_000,
            param_memory_bytes=40_000_000,
            estimated_flops_per_sample=100_000_000,
        )
        config = ParallelConfig(data_parallel=4)

        report = analyze_config_feasibility(profile, config)

        self.assertGreater(report.estimated_throughput, 0)

    def test_cost_estimate(self) -> None:
        profile = ModelProfile(
            total_params=10_000_000,
            trainable_params=10_000_000,
            param_memory_bytes=40_000_000,
        )
        config = ParallelConfig(data_parallel=4)

        report = analyze_config_feasibility(profile, config)

        # Local mode may return 0 or simulated cost
        self.assertIsInstance(report.estimated_cost_per_hour, float)

    def test_session_required(self) -> None:
        ds.reset()
        profile = ModelProfile(
            total_params=1000,
            trainable_params=1000,
            param_memory_bytes=4000,
        )
        config = ParallelConfig()

        with self.assertRaises(ds.SessionError):
            analyze_config_feasibility(profile, config)

    def test_to_dict_serializable(self) -> None:
        import json

        profile = ModelProfile(
            total_params=10_000_000,
            trainable_params=10_000_000,
            param_memory_bytes=40_000_000,
        )
        config = ParallelConfig(data_parallel=4)

        report = analyze_config_feasibility(profile, config)
        d = report.to_dict()

        # Should be JSON serializable
        json_str = json.dumps(d)
        self.assertIsInstance(json_str, str)


if __name__ == "__main__":
    absltest.main()
