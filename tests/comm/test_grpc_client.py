"""Tests for gRPC client module."""

from absl.testing import absltest

from distensor.comm.grpc_client import (
    ClientConfig,
    ClientManager,
)
from distensor.comm.security import Credentials, TLSConfig


class ClientConfigTest(absltest.TestCase):
    def test_default_values(self) -> None:
        config = ClientConfig(endpoint="localhost:50051")
        self.assertEqual(config.endpoint, "localhost:50051")
        self.assertEqual(config.timeout_seconds, 30.0)
        self.assertEqual(config.max_retries, 3)
        self.assertEqual(config.keepalive_seconds, 60)
        self.assertIsNone(config.tls_config)
        self.assertFalse(config.insecure)

    def test_custom_values(self) -> None:
        tls = TLSConfig()
        config = ClientConfig(
            endpoint="api.distensor.dev:443",
            timeout_seconds=60.0,
            max_retries=5,
            keepalive_seconds=120,
            tls_config=tls,
            insecure=False,
        )
        self.assertEqual(config.timeout_seconds, 60.0)
        self.assertEqual(config.max_retries, 5)
        self.assertIsNotNone(config.tls_config)


class ClientManagerTest(absltest.TestCase):
    def test_create_insecure(self) -> None:
        config = ClientConfig(endpoint="localhost:50051", insecure=True)
        manager = ClientManager(config=config)
        self.assertIsNone(manager._channel)
        manager.close()

    def test_create_with_credentials(self) -> None:
        config = ClientConfig(endpoint="localhost:50051", insecure=True)
        creds = Credentials(api_key="test-key")
        manager = ClientManager(config=config, credentials=creds)
        self.assertEqual(manager.credentials.api_key, "test-key")
        manager.close()

    def test_service_clients_created_lazily(self) -> None:
        config = ClientConfig(endpoint="localhost:50051", insecure=True)
        manager = ClientManager(config=config)

        self.assertIsNone(manager._mesh_stub)
        self.assertIsNone(manager._job_stub)
        self.assertIsNone(manager._training_stub)
        self.assertIsNone(manager._checkpoint_stub)

        _ = manager.mesh
        self.assertIsNotNone(manager._mesh_stub)
        self.assertIsNotNone(manager._channel)

        manager.close()
        self.assertIsNone(manager._channel)
        self.assertIsNone(manager._mesh_stub)

    def test_metadata_generation(self) -> None:
        config = ClientConfig(endpoint="localhost:50051", insecure=True)
        creds = Credentials(api_key="test-key")
        manager = ClientManager(config=config, credentials=creds)

        metadata = manager._get_metadata()
        keys = [m[0] for m in metadata]

        self.assertIn("authorization", keys)
        self.assertIn("x-request-id", keys)
        self.assertIn("x-protocol-version", keys)

        auth = next(m[1] for m in metadata if m[0] == "authorization")
        self.assertEqual(auth, "Bearer test-key")

        manager.close()


if __name__ == "__main__":
    absltest.main()

