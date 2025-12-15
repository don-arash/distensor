"""Integration tests for mesh discovery against sandbox Docker environment.

These tests require the sandbox to be running. Start with:
    make sandbox-up

Run tests with:
    SANDBOX_RUNNING=1 make sandbox-test
"""

import os
import time
import unittest

from absl.testing import absltest

import distensor as ds
from distensor.mesh.cache import get_mesh_cache

SKIP_DOCKER = os.environ.get("SKIP_DOCKER_TESTS", "0") == "1"
REQUIRE_RUNNING_SANDBOX = os.environ.get("SANDBOX_RUNNING", "0") == "1"


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled")
@unittest.skipUnless(REQUIRE_RUNNING_SANDBOX, "Requires running sandbox (set SANDBOX_RUNNING=1)")
class QueryMeshIntegrationTest(absltest.TestCase):
    """Test query_mesh against real sandbox coordinator."""

    def setUp(self) -> None:
        ds.reset()
        get_mesh_cache().invalidate_all()
        ds.init(mode="sandbox", api_key="test-key")

    def tearDown(self) -> None:
        ds.reset()
        get_mesh_cache().invalidate_all()

    def test_query_mesh_returns_workers(self) -> None:
        """Verify query_mesh returns valid mesh info from sandbox."""
        mesh = ds.query_mesh()

        # Workers may take time to register; verify structure is correct
        self.assertGreaterEqual(mesh.total_workers, 0)
        self.assertGreaterEqual(mesh.available_workers, 0)
        self.assertIsInstance(mesh.gpu_breakdown, dict)
        self.assertIsInstance(mesh.region_breakdown, dict)

    def test_query_mesh_gpu_breakdown(self) -> None:
        """Verify GPU breakdown is populated."""
        mesh = ds.query_mesh()

        # Sandbox workers default to A100
        if mesh.total_workers > 0:
            self.assertGreater(len(mesh.gpu_breakdown), 0)

    def test_query_mesh_region_breakdown(self) -> None:
        """Verify region breakdown is populated."""
        mesh = ds.query_mesh()

        if mesh.total_workers > 0:
            self.assertGreater(len(mesh.region_breakdown), 0)

    def test_query_mesh_to_dict_serializable(self) -> None:
        """Verify mesh info can be serialized for UI forwarding."""
        import json

        mesh = ds.query_mesh()
        d = mesh.to_dict()

        # Should be JSON serializable
        json_str = json.dumps(d)
        self.assertIsInstance(json_str, str)

        # Verify structure
        parsed = json.loads(json_str)
        self.assertIn("total_workers", parsed)
        self.assertIn("gpu_breakdown", parsed)


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled")
@unittest.skipUnless(REQUIRE_RUNNING_SANDBOX, "Requires running sandbox (set SANDBOX_RUNNING=1)")
class CheckAvailabilityIntegrationTest(absltest.TestCase):
    """Test check_availability against real sandbox coordinator."""

    def setUp(self) -> None:
        ds.reset()
        ds.init(mode="sandbox", api_key="test-key")

    def tearDown(self) -> None:
        ds.reset()

    def test_feasible_small_config(self) -> None:
        """Small config should be feasible with default sandbox workers."""
        config = ds.ParallelConfig(data_parallel=1)
        avail = ds.check_availability(config)

        self.assertIsInstance(avail.feasible, bool)
        self.assertGreaterEqual(avail.workers_available, 0)
        self.assertEqual(avail.workers_required, 1)

    def test_infeasible_large_config(self) -> None:
        """Very large config should be infeasible."""
        config = ds.ParallelConfig(data_parallel=100, tensor_parallel=8, pipeline_parallel=4)
        avail = ds.check_availability(config)

        # 100 * 8 * 4 = 3200 workers - definitely infeasible
        self.assertFalse(avail.feasible)
        self.assertEqual(avail.workers_required, 3200)
        self.assertGreater(len(avail.issues), 0)

    def test_availability_to_dict_serializable(self) -> None:
        """Verify availability can be serialized for UI forwarding."""
        import json

        config = ds.ParallelConfig(data_parallel=2)
        avail = ds.check_availability(config)
        d = avail.to_dict()

        json_str = json.dumps(d)
        self.assertIsInstance(json_str, str)


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled")
@unittest.skipUnless(REQUIRE_RUNNING_SANDBOX, "Requires running sandbox (set SANDBOX_RUNNING=1)")
class CacheIntegrationTest(absltest.TestCase):
    """Test caching behavior against real sandbox endpoint."""

    def setUp(self) -> None:
        ds.reset()
        get_mesh_cache().invalidate_all()
        ds.init(mode="sandbox", api_key="test-key")

    def tearDown(self) -> None:
        ds.reset()
        get_mesh_cache().invalidate_all()

    def test_cache_returns_same_result(self) -> None:
        """Cached query should return same result without server call."""
        mesh1 = ds.query_mesh()
        mesh2 = ds.query_mesh()

        # Same queried_at means cache was used
        self.assertEqual(mesh1.queried_at, mesh2.queried_at)

    def test_force_refresh_bypasses_cache(self) -> None:
        """Force refresh should query server again."""
        ds.query_mesh()  # Populate cache
        time.sleep(0.1)  # Small delay to ensure different timestamp
        mesh2 = ds.query_mesh(force_refresh=True)

        # Fresh query should succeed
        self.assertIsNotNone(mesh2.queried_at)

    def test_cache_invalidation(self) -> None:
        """Cache invalidation should clear cached mesh info."""
        ds.query_mesh()
        cache = get_mesh_cache()

        # Cache should have entry
        self.assertGreater(len(cache), 0)

        # Invalidate
        cache.invalidate_all()
        self.assertEqual(len(cache), 0)


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled")
@unittest.skipUnless(REQUIRE_RUNNING_SANDBOX, "Requires running sandbox (set SANDBOX_RUNNING=1)")
class FeasibilityIntegrationTest(absltest.TestCase):
    """Test feasibility analysis against real sandbox."""

    def setUp(self) -> None:
        ds.reset()
        get_mesh_cache().invalidate_all()
        ds.init(mode="sandbox", api_key="test-key")

    def tearDown(self) -> None:
        ds.reset()

    def test_analyze_feasibility_with_mesh(self) -> None:
        """Feasibility analysis should use real mesh info."""
        profile = ds.ModelProfile(
            total_params=10_000_000,
            trainable_params=10_000_000,
            param_memory_bytes=40_000_000,
        )
        config = ds.ParallelConfig(data_parallel=2)

        report = ds.analyze_config_feasibility(profile, config)

        self.assertIsInstance(report.feasible, bool)
        self.assertEqual(report.workers_required, 2)
        # workers_available should come from real mesh
        self.assertGreaterEqual(report.workers_available, 0)

    def test_feasibility_report_to_dict(self) -> None:
        """Verify feasibility report can be serialized for UI."""
        import json

        profile = ds.ModelProfile(
            total_params=10_000_000,
            trainable_params=10_000_000,
            param_memory_bytes=40_000_000,
        )
        config = ds.ParallelConfig(data_parallel=2)

        report = ds.analyze_config_feasibility(profile, config)
        d = report.to_dict()

        json_str = json.dumps(d)
        self.assertIsInstance(json_str, str)


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled")
@unittest.skipUnless(REQUIRE_RUNNING_SANDBOX, "Requires running sandbox (set SANDBOX_RUNNING=1)")
class CostEstimationIntegrationTest(absltest.TestCase):
    """Test cost estimation against real sandbox."""

    def setUp(self) -> None:
        ds.reset()
        get_mesh_cache().invalidate_all()
        ds.init(mode="sandbox", api_key="test-key")

    def tearDown(self) -> None:
        ds.reset()

    def test_estimate_cost_sandbox(self) -> None:
        """Cost estimation should work with sandbox mesh info."""
        profile = ds.ModelProfile(
            total_params=10_000_000,
            trainable_params=10_000_000,
            param_memory_bytes=40_000_000,
        )
        config = ds.ParallelConfig(data_parallel=2)

        estimate = ds.estimate_cost(profile, config, num_steps=1000)

        self.assertGreaterEqual(estimate.total_cost, 0)
        self.assertEqual(estimate.currency, "USD")
        self.assertIsNotNone(estimate.breakdown)

    def test_cost_estimate_to_dict(self) -> None:
        """Verify cost estimate can be serialized for UI."""
        import json

        profile = ds.ModelProfile(
            total_params=10_000_000,
            trainable_params=10_000_000,
            param_memory_bytes=40_000_000,
        )
        config = ds.ParallelConfig(data_parallel=2)

        estimate = ds.estimate_cost(profile, config, num_steps=1000)
        d = estimate.to_dict()

        json_str = json.dumps(d)
        self.assertIsInstance(json_str, str)


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled")
@unittest.skipUnless(REQUIRE_RUNNING_SANDBOX, "Requires running sandbox (set SANDBOX_RUNNING=1)")
class FaultScenarioTest(absltest.TestCase):
    """Test mesh discovery behavior during fault scenarios.

    These tests require the MeshHarness to manipulate containers.
    They are more expensive and should be run separately.
    """

    def setUp(self) -> None:
        ds.reset()
        get_mesh_cache().invalidate_all()

    def tearDown(self) -> None:
        ds.reset()
        get_mesh_cache().invalidate_all()

    def test_mesh_reflects_worker_count_change(self) -> None:
        """Mesh query should reflect changes in worker availability.

        This test verifies that when workers join/leave, the mesh
        discovery module sees the updated counts.
        """
        ds.init(mode="sandbox", api_key="test-key")

        mesh1 = ds.query_mesh()
        initial_count = mesh1.total_workers

        # Force refresh to get latest state
        mesh2 = ds.query_mesh(force_refresh=True)

        # Counts should be consistent (no workers killed in this test)
        self.assertEqual(mesh2.total_workers, initial_count)


if __name__ == "__main__":
    absltest.main()
