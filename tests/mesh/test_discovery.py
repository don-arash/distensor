"""Tests for mesh.discovery module."""

from absl.testing import absltest

import distensor as ds
from distensor.core.config import ParallelConfig, Requirements
from distensor.mesh.cache import get_mesh_cache
from distensor.mesh.discovery import check_availability, query_mesh


class QueryMeshTest(absltest.TestCase):
    def setUp(self) -> None:
        ds.reset()
        get_mesh_cache().invalidate_all()
        ds.init(mode="local")

    def tearDown(self) -> None:
        ds.reset()
        get_mesh_cache().invalidate_all()

    def test_local_mode_returns_simulated(self) -> None:
        mesh = query_mesh()

        self.assertEqual(mesh.total_workers, 8)
        self.assertEqual(mesh.available_workers, 8)
        self.assertIn("simulated", mesh.gpu_breakdown)
        self.assertIn("local", mesh.region_breakdown)

    def test_caching(self) -> None:
        mesh1 = query_mesh()
        mesh2 = query_mesh()

        # Both should return same queried_at if cached
        self.assertEqual(mesh1.queried_at, mesh2.queried_at)

    def test_force_refresh(self) -> None:
        query_mesh()  # First call to populate cache
        mesh2 = query_mesh(force_refresh=True)

        # Force refresh should get new data
        self.assertIsNotNone(mesh2.queried_at)

    def test_with_requirements(self) -> None:
        requirements = Requirements(min_gpu_memory_gb=24.0)
        mesh = query_mesh(requirements=requirements)

        # Should still return simulated data in local mode
        self.assertEqual(mesh.total_workers, 8)

    def test_session_required(self) -> None:
        ds.reset()
        with self.assertRaises(ds.SessionError):
            query_mesh()

    def test_to_dict_serializable(self) -> None:
        import json

        mesh = query_mesh()
        d = mesh.to_dict()

        # Should be JSON serializable
        json_str = json.dumps(d)
        self.assertIsInstance(json_str, str)


class CheckAvailabilityTest(absltest.TestCase):
    def setUp(self) -> None:
        ds.reset()
        ds.init(mode="local")

    def tearDown(self) -> None:
        ds.reset()

    def test_feasible_config(self) -> None:
        config = ParallelConfig(data_parallel=4)
        avail = check_availability(config)

        # Local mode is always feasible
        self.assertTrue(avail.feasible)
        self.assertEqual(avail.workers_required, 4)
        self.assertEqual(avail.workers_available, 8)

    def test_workers_required_calculation(self) -> None:
        config = ParallelConfig(
            data_parallel=2,
            tensor_parallel=2,
            pipeline_parallel=2,
        )
        avail = check_availability(config)

        # 2 * 2 * 2 = 8 workers
        self.assertEqual(avail.workers_required, 8)

    def test_with_requirements(self) -> None:
        config = ParallelConfig(data_parallel=4)
        requirements = Requirements(gpu_types=["A100"])
        avail = check_availability(config, requirements)

        # Should still work in local mode
        self.assertTrue(avail.feasible)

    def test_no_issues_when_feasible(self) -> None:
        config = ParallelConfig(data_parallel=4)
        avail = check_availability(config)

        # Local mode should have no issues
        self.assertEqual(len(avail.issues), 0)

    def test_session_required(self) -> None:
        ds.reset()
        config = ParallelConfig()
        with self.assertRaises(ds.SessionError):
            check_availability(config)

    def test_to_dict_serializable(self) -> None:
        import json

        config = ParallelConfig(data_parallel=4)
        avail = check_availability(config)
        d = avail.to_dict()

        # Should be JSON serializable
        json_str = json.dumps(d)
        self.assertIsInstance(json_str, str)


class LocalDistributedModeTest(absltest.TestCase):
    def setUp(self) -> None:
        ds.reset()
        ds.init(mode="local_distributed")

    def tearDown(self) -> None:
        ds.reset()

    def test_query_mesh_simulated(self) -> None:
        mesh = query_mesh()
        self.assertEqual(mesh.total_workers, 8)

    def test_check_availability_feasible(self) -> None:
        config = ParallelConfig(data_parallel=4)
        avail = check_availability(config)
        self.assertTrue(avail.feasible)


if __name__ == "__main__":
    absltest.main()
