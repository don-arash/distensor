"""Tests for fault injection in sandbox mesh."""

import os
import unittest

from absl.testing import absltest

SKIP_DOCKER = os.environ.get("SKIP_DOCKER_TESTS", "0") == "1"
REQUIRE_RUNNING_SANDBOX = os.environ.get("SANDBOX_RUNNING", "0") == "1"


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled")
@unittest.skipUnless(REQUIRE_RUNNING_SANDBOX, "Requires running sandbox (set SANDBOX_RUNNING=1)")
class WorkerFaultInjectionTest(absltest.TestCase):
    def setUp(self) -> None:
        from sandbox.harness import MeshHarness

        self.harness = MeshHarness()

    def test_get_worker_containers(self) -> None:
        workers = self.harness.get_worker_containers()
        self.assertIsNotNone(workers)

    def test_get_coordinator_container(self) -> None:
        coord = self.harness.get_coordinator_container()
        self.assertIsNotNone(coord)

    def test_kill_and_restart_worker(self) -> None:
        workers = self.harness.get_worker_containers()
        if not workers:
            self.skipTest("No workers found")

        import time

        initial_count = len(workers)
        worker_name = workers[0].name

        self.harness.kill_worker(worker_name)
        time.sleep(1)

        self.harness.restart_worker(worker_name)
        time.sleep(5)

        workers_after = self.harness.get_worker_containers()
        self.assertEqual(len(workers_after), initial_count)


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled")
@unittest.skipUnless(REQUIRE_RUNNING_SANDBOX, "Requires running sandbox (set SANDBOX_RUNNING=1)")
class CoordinatorFaultInjectionTest(absltest.TestCase):
    def setUp(self) -> None:
        from sandbox.harness import MeshHarness

        self.harness = MeshHarness()

    def test_coordinator_restart(self) -> None:
        coord = self.harness.get_coordinator_container()
        if not coord:
            self.skipTest("Coordinator not found")

        self.harness.restart_coordinator()

        import time

        time.sleep(3)

        coord_after = self.harness.get_coordinator_container()
        self.assertIsNotNone(coord_after)
        self.assertEqual(coord_after.status, "running")


if __name__ == "__main__":
    absltest.main()
