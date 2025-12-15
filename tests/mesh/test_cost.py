"""Tests for mesh.cost module."""

from datetime import timedelta

from absl.testing import absltest

import distensor as ds
from distensor.core.config import ParallelConfig
from distensor.mesh.cost import estimate_cost
from distensor.mesh.types import ModelProfile


class EstimateCostTest(absltest.TestCase):
    def setUp(self) -> None:
        ds.reset()
        ds.init(mode="local")

    def tearDown(self) -> None:
        ds.reset()

    def test_local_mode_zero_cost(self) -> None:
        profile = ModelProfile(
            total_params=10_000_000,
            trainable_params=10_000_000,
            param_memory_bytes=40_000_000,
        )
        config = ParallelConfig(data_parallel=4)

        estimate = estimate_cost(profile, config, num_steps=1000)

        # Local mode returns zero cost
        self.assertEqual(estimate.total_cost, 0.0)
        self.assertEqual(estimate.currency, "USD")

    def test_local_mode_assumptions(self) -> None:
        profile = ModelProfile(
            total_params=10_000_000,
            trainable_params=10_000_000,
            param_memory_bytes=40_000_000,
        )
        config = ParallelConfig()

        estimate = estimate_cost(profile, config, num_steps=100)

        # Should have assumption about local mode
        self.assertGreater(len(estimate.assumptions), 0)

    def test_with_model_profile(self) -> None:
        profile = ModelProfile(
            total_params=10_000_000,
            trainable_params=10_000_000,
            param_memory_bytes=40_000_000,
            estimated_flops_per_sample=100_000_000,
        )
        config = ParallelConfig(data_parallel=4)

        estimate = estimate_cost(profile, config, num_steps=1000)

        self.assertEqual(estimate.currency, "USD")
        self.assertIsInstance(estimate.duration, timedelta)

    def test_breakdown_structure(self) -> None:
        profile = ModelProfile(
            total_params=10_000_000,
            trainable_params=10_000_000,
            param_memory_bytes=40_000_000,
        )
        config = ParallelConfig()

        estimate = estimate_cost(profile, config, num_steps=100)
        breakdown = estimate.breakdown

        # Check breakdown has expected fields
        self.assertIsInstance(breakdown.compute_cost, float)
        self.assertIsInstance(breakdown.network_cost, float)
        self.assertIsInstance(breakdown.storage_cost, float)

    def test_session_required(self) -> None:
        ds.reset()
        profile = ModelProfile(
            total_params=1000,
            trainable_params=1000,
            param_memory_bytes=4000,
        )
        config = ParallelConfig()

        with self.assertRaises(ds.SessionError):
            estimate_cost(profile, config, num_steps=100)

    def test_to_dict_serializable(self) -> None:
        import json

        profile = ModelProfile(
            total_params=10_000_000,
            trainable_params=10_000_000,
            param_memory_bytes=40_000_000,
        )
        config = ParallelConfig()

        estimate = estimate_cost(profile, config, num_steps=100)
        d = estimate.to_dict()

        # Should be JSON serializable
        json_str = json.dumps(d)
        self.assertIsInstance(json_str, str)


if __name__ == "__main__":
    absltest.main()
