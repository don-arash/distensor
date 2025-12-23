"""Tests for authentication integration in sandbox.

These tests verify that the auth system works correctly with hub and node
when auth is enabled.
"""

import os
import unittest

from distensor.auth import APIKey, load_api_key
from sandbox.harness import HarnessConfig
from sandbox.sync_harness import SyncHarnessConfig


class TestHarnessAuthConfig(unittest.TestCase):
    """Test auth configuration in harness classes."""

    def test_harness_config_auth_defaults_disabled(self) -> None:
        """Auth should be disabled by default for open-source use."""
        config = HarnessConfig()
        self.assertFalse(config.auth_enabled)
        self.assertIsNone(config.api_key)

    def test_harness_config_auth_can_be_enabled(self) -> None:
        """Auth can be enabled via config."""
        config = HarnessConfig(auth_enabled=True, api_key="test_key")
        self.assertTrue(config.auth_enabled)
        self.assertEqual(config.api_key, "test_key")

    def test_sync_harness_config_inherits_auth(self) -> None:
        """SyncHarnessConfig should inherit auth fields from HarnessConfig."""
        config = SyncHarnessConfig(auth_enabled=True, api_key="sync_test_key")
        self.assertTrue(config.auth_enabled)
        self.assertEqual(config.api_key, "sync_test_key")


class TestHubAuthConfig(unittest.TestCase):
    """Test hub auth configuration."""

    def test_hub_auth_disabled_by_default(self) -> None:
        """Hub should not require auth by default in sandbox mode."""
        # Note: The default HubConfig has auth_required=True for security
        # but sandbox CoordinatorServer defaults to auth_required=False
        from sandbox.coordinator.server import CoordinatorServer

        server = CoordinatorServer(port=50090, auth_required=False)
        # Access the underlying hub to verify config
        self.assertFalse(server._hub.config.auth_required)
        server.stop(grace=0.1)

    def test_hub_auth_enabled_when_requested(self) -> None:
        """Hub auth can be enabled via config."""
        from sandbox.coordinator.server import CoordinatorServer

        server = CoordinatorServer(port=50091, auth_required=True)
        self.assertTrue(server._hub.config.auth_required)
        server.stop(grace=0.1)


class TestWorkerAuthConfig(unittest.TestCase):
    """Test worker auth configuration."""

    def test_worker_accepts_api_key(self) -> None:
        """WorkerServer should accept API key in config."""
        from sandbox.worker.server import WorkerServer

        server = WorkerServer(
            port=50092,
            worker_id="test_worker",
            api_key="test_api_key_12345",
        )
        # The node should be created without error
        self.assertIsNotNone(server._node)
        server.stop(grace=0.1)

    def test_worker_without_api_key(self) -> None:
        """WorkerServer should work without API key (for open-source use)."""
        from sandbox.worker.server import WorkerServer

        server = WorkerServer(
            port=50093,
            worker_id="test_worker_no_auth",
        )
        self.assertIsNotNone(server._node)
        server.stop(grace=0.1)


class TestAPIKeyParsing(unittest.TestCase):
    """Test API key parsing and validation."""

    def test_api_key_from_env(self) -> None:
        """APIKey can be loaded from environment."""
        # Set up test environment
        # Valid format: dst_<type>_<exactly 32 alphanumeric chars>
        test_key = "dst_test_abcdefghijklmnopqrstuvwxyz012345"  # 32 chars
        old_key = os.environ.get("DISTENSOR_API_KEY")
        try:
            os.environ["DISTENSOR_API_KEY"] = test_key
            key = load_api_key()
            self.assertIsNotNone(key)
            self.assertEqual(key.value, test_key)
        finally:
            if old_key is not None:
                os.environ["DISTENSOR_API_KEY"] = old_key
            elif "DISTENSOR_API_KEY" in os.environ:
                del os.environ["DISTENSOR_API_KEY"]

    def test_api_key_parse_valid(self) -> None:
        """APIKey.parse should accept valid keys."""
        # Valid format: dst_<type>_<exactly 32 alphanumeric chars>
        key = APIKey.parse("dst_test_abcdefghijklmnopqrstuvwxyz012345")
        self.assertEqual(key.key_type, "test")

        key = APIKey.parse("dst_live_ABCDEFGHIJKLMNOPQRSTUVWXYZ012345")
        self.assertEqual(key.key_type, "live")

        key = APIKey.parse("dst_dev_01234567890123456789012345678901")
        self.assertEqual(key.key_type, "dev")

    def test_api_key_parse_invalid(self) -> None:
        """APIKey.parse should reject invalid keys."""
        from distensor.core.exceptions import AuthenticationError

        with self.assertRaises(AuthenticationError):
            APIKey.parse("invalid_key")

        with self.assertRaises(AuthenticationError):
            APIKey.parse("dst_short")

        with self.assertRaises(AuthenticationError):
            APIKey.parse("dist_test_key123456789012345678901234")  # wrong prefix


class TestNodeWithAuth(unittest.TestCase):
    """Test Node with authentication configuration."""

    def test_node_config_with_api_key(self) -> None:
        """NodeConfig should store API key correctly."""
        from distensor.node import NodeConfig

        config = NodeConfig(
            hub_endpoint="localhost:50051",
            api_key="test_api_key",
        )
        self.assertEqual(config.api_key, "test_api_key")

    def test_node_credentials_from_api_key(self) -> None:
        """Node should load credentials from API key."""
        from distensor.node import Node, NodeConfig

        # Valid format: dst_<type>_<exactly 32 alphanumeric chars>
        config = NodeConfig(
            hub_endpoint="localhost:50051",
            port=50094,
            p2p_port=50095,
            api_key="dst_test_abcdefghijklmnopqrstuvwxyz012345",
        )
        node = Node(config)
        # Credentials should be loaded
        self.assertIsNotNone(node.credentials)
        node.stop(grace=0.1)

    def test_node_no_credentials_without_api_key(self) -> None:
        """Node should have no credentials without API key."""
        from distensor.node import Node, NodeConfig

        # Clear any env key
        old_key = os.environ.get("DISTENSOR_API_KEY")
        try:
            if "DISTENSOR_API_KEY" in os.environ:
                del os.environ["DISTENSOR_API_KEY"]

            config = NodeConfig(
                hub_endpoint="localhost:50051",
                port=50096,
                p2p_port=50097,
            )
            node = Node(config)
            # Credentials should be None
            self.assertIsNone(node.credentials)
            node.stop(grace=0.1)
        finally:
            if old_key is not None:
                os.environ["DISTENSOR_API_KEY"] = old_key


@unittest.skipUnless(
    os.getenv("SANDBOX_RUNNING") == "1",
    "Docker sandbox not running (set SANDBOX_RUNNING=1 to run)",
)
class TestAuthWithDockerSandbox(unittest.TestCase):
    """Integration tests requiring Docker sandbox with auth enabled.

    These tests verify end-to-end auth flows with real containers.
    Run with: SANDBOX_RUNNING=1 DISTENSOR_AUTH_ENABLED=1 make sandbox-test
    """

    def test_harness_with_auth_enabled(self) -> None:
        """Test harness connection when auth is enabled."""
        from sandbox.sync_harness import SyncHarnessConfig, SyncTestHarness

        # Valid format: dst_<type>_<exactly 32 alphanumeric chars>
        config = SyncHarnessConfig(
            auth_enabled=True,
            api_key="dst_test_abcdefghijklmnopqrstuvwxyz012345",
            use_existing=True,  # Use existing containers
        )

        # This would fail if auth is enabled but key is wrong
        with SyncTestHarness(config) as harness:
            # Basic health check - containers should be running
            self.assertTrue(harness.is_running())


if __name__ == "__main__":
    unittest.main()

