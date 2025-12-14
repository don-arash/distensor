"""Tests for core.modes module."""

from absl.testing import absltest

from distensor.core.modes import (
    LocalBackend,
    LocalDistributedBackend,
    LocalWorkersBackend,
    Mode,
    ProductionBackend,
    SandboxBackend,
    get_backend_for_mode,
)


class ModesTest(absltest.TestCase):
    def test_mode_enum_values(self) -> None:
        self.assertEqual(Mode.LOCAL.value, "local")
        self.assertEqual(Mode.LOCAL_DISTRIBUTED.value, "local_distributed")
        self.assertEqual(Mode.LOCAL_WORKERS.value, "local_workers")
        self.assertEqual(Mode.SANDBOX.value, "sandbox")
        self.assertEqual(Mode.PRODUCTION.value, "production")

    def test_local_backend(self) -> None:
        backend = LocalBackend()
        self.assertFalse(backend.is_cloud())
        self.assertFalse(backend.requires_api_key())

    def test_local_distributed_backend(self) -> None:
        backend = LocalDistributedBackend()
        self.assertFalse(backend.is_cloud())
        self.assertFalse(backend.requires_api_key())

    def test_local_workers_backend(self) -> None:
        backend = LocalWorkersBackend()
        self.assertFalse(backend.is_cloud())
        self.assertFalse(backend.requires_api_key())

    def test_sandbox_backend(self) -> None:
        backend = SandboxBackend()
        self.assertTrue(backend.is_cloud())
        self.assertTrue(backend.requires_api_key())

    def test_production_backend(self) -> None:
        backend = ProductionBackend()
        self.assertTrue(backend.is_cloud())
        self.assertTrue(backend.requires_api_key())

    def test_get_backend_for_mode_local(self) -> None:
        backend = get_backend_for_mode(Mode.LOCAL)
        self.assertIsInstance(backend, LocalBackend)

    def test_get_backend_for_mode_local_distributed(self) -> None:
        backend = get_backend_for_mode(Mode.LOCAL_DISTRIBUTED)
        self.assertIsInstance(backend, LocalDistributedBackend)

    def test_get_backend_for_mode_local_workers(self) -> None:
        backend = get_backend_for_mode(Mode.LOCAL_WORKERS)
        self.assertIsInstance(backend, LocalWorkersBackend)

    def test_get_backend_for_mode_sandbox(self) -> None:
        backend = get_backend_for_mode(Mode.SANDBOX)
        self.assertIsInstance(backend, SandboxBackend)

    def test_get_backend_for_mode_production(self) -> None:
        backend = get_backend_for_mode(Mode.PRODUCTION)
        self.assertIsInstance(backend, ProductionBackend)


if __name__ == "__main__":
    absltest.main()
