"""Tests for worker-side health snapshot."""

import time

from absl.testing import absltest

from distensor.node.health import collect_health


class CollectHealthTest(absltest.TestCase):
    def test_returns_expected_check_names(self):
        snap = collect_health(hub_endpoint="localhost:50051", hub_connected=True)
        names = {c.name for c in snap.checks}
        self.assertIn("platform", names)
        self.assertIn("python", names)
        self.assertIn("distensor", names)
        self.assertIn("torch_mps", names)
        self.assertIn("mlx", names)
        self.assertIn("hub_reachable", names)
        self.assertIn("keychain", names)

    def test_hub_reachable_reflects_connected_arg(self):
        ok = collect_health(hub_endpoint="x:1", hub_connected=True)
        bad = collect_health(hub_endpoint="x:1", hub_connected=False)
        ok_check = next(c for c in ok.checks if c.name == "hub_reachable")
        bad_check = next(c for c in bad.checks if c.name == "hub_reachable")
        self.assertTrue(ok_check.ok)
        self.assertFalse(bad_check.ok)

    def test_captured_at_is_recent(self):
        before = time.time()
        snap = collect_health(hub_endpoint="x:1", hub_connected=True)
        after = time.time()
        # Timestamp is a proto message with seconds + nanos.
        captured = snap.captured_at.seconds + snap.captured_at.nanos / 1e9
        self.assertGreaterEqual(captured, before - 0.1)
        self.assertLessEqual(captured, after + 0.1)


if __name__ == "__main__":
    absltest.main()
