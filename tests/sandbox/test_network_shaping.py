"""Tests for network shaping in sandbox mesh."""

import os
import unittest

from absl.testing import absltest

SKIP_DOCKER = os.environ.get("SKIP_DOCKER_TESTS", "0") == "1"
REQUIRE_RUNNING_SANDBOX = os.environ.get("SANDBOX_RUNNING", "0") == "1"


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled")
class NetworkConfigTest(absltest.TestCase):
    def test_network_config_defaults(self) -> None:
        from sandbox.network import NetworkConfig

        config = NetworkConfig()
        self.assertEqual(config.latency_ms, 0)
        self.assertEqual(config.bandwidth_kbps, 0)
        self.assertEqual(config.packet_loss_percent, 0.0)
        self.assertEqual(config.jitter_ms, 0)

    def test_network_config_custom(self) -> None:
        from sandbox.network import NetworkConfig

        config = NetworkConfig(
            latency_ms=50,
            bandwidth_kbps=1000,
            packet_loss_percent=1.0,
            jitter_ms=10,
        )
        self.assertEqual(config.latency_ms, 50)
        self.assertEqual(config.bandwidth_kbps, 1000)
        self.assertEqual(config.packet_loss_percent, 1.0)
        self.assertEqual(config.jitter_ms, 10)


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled")
@unittest.skipUnless(REQUIRE_RUNNING_SANDBOX, "Requires running sandbox (set SANDBOX_RUNNING=1)")
class NetworkShapingTest(absltest.TestCase):
    def setUp(self) -> None:
        from sandbox.harness import MeshHarness

        self.harness = MeshHarness()

    def tearDown(self) -> None:
        self.harness.heal_network()

    def test_add_latency(self) -> None:
        workers = self.harness.get_worker_containers()
        if not workers:
            self.skipTest("No workers found")

        self.harness.add_latency(workers[0].name, 100)
        self.harness.remove_latency(workers[0].name)

    def test_add_packet_loss(self) -> None:
        workers = self.harness.get_worker_containers()
        if not workers:
            self.skipTest("No workers found")

        self.harness.add_packet_loss(workers[0].name, 5.0)
        self.harness.heal_network()

    def test_heal_network(self) -> None:
        workers = self.harness.get_worker_containers()
        if not workers:
            self.skipTest("No workers found")

        self.harness.add_latency(workers[0].name, 100)
        self.harness.heal_network()


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled")
@unittest.skipUnless(REQUIRE_RUNNING_SANDBOX, "Requires running sandbox (set SANDBOX_RUNNING=1)")
class NetworkPartitionTest(absltest.TestCase):
    def setUp(self) -> None:
        from sandbox.harness import MeshHarness

        self.harness = MeshHarness()

    def tearDown(self) -> None:
        self.harness.heal_network()

    def test_partition_network(self) -> None:
        workers = self.harness.get_worker_containers()
        if len(workers) < 2:
            self.skipTest("Need at least 2 workers for partition test")

        group_a = [workers[0].name]
        group_b = [w.name for w in workers[1:]]
        self.harness.partition_network([group_a, group_b])
        self.harness.heal_network()


if __name__ == "__main__":
    absltest.main()
