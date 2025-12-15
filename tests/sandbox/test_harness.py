"""Tests for MeshHarness bring-up and teardown."""

import os
import unittest

from absl.testing import absltest

SKIP_DOCKER = os.environ.get("SKIP_DOCKER_TESTS", "0") == "1"


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled")
class HarnessConfigTest(absltest.TestCase):
    def test_default_config(self) -> None:
        from sandbox.harness import HarnessConfig

        config = HarnessConfig()
        self.assertEqual(config.coordinator_port, 50051)
        self.assertEqual(config.default_workers, 2)
        self.assertGreater(config.startup_timeout, 0)

    def test_custom_config(self) -> None:
        from sandbox.harness import HarnessConfig

        config = HarnessConfig(
            coordinator_port=50052,
            default_workers=4,
            startup_timeout=60.0,
        )
        self.assertEqual(config.coordinator_port, 50052)
        self.assertEqual(config.default_workers, 4)
        self.assertEqual(config.startup_timeout, 60.0)


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled")
class HarnessCreationTest(absltest.TestCase):
    def test_create_harness(self) -> None:
        from sandbox.harness import HarnessConfig, MeshHarness

        config = HarnessConfig()
        harness = MeshHarness(config)
        self.assertIsNotNone(harness)
        self.assertEqual(harness.coordinator_endpoint(), "localhost:50051")

    def test_harness_not_running_initially(self) -> None:
        from sandbox.harness import MeshHarness

        harness = MeshHarness()
        self.assertFalse(harness.is_running())


if __name__ == "__main__":
    absltest.main()
