"""Tests for security module."""

import os
from pathlib import Path

from absl.testing import absltest

from distensor.comm.security import (
    CREDENTIALS_ENV_VAR,
    Credentials,
    TLSConfig,
    get_auth_metadata,
    load_credentials,
    redact_credentials,
)


class CredentialsTest(absltest.TestCase):
    def test_credentials_repr_redacted(self) -> None:
        creds = Credentials(api_key="secret-key-123")
        repr_str = repr(creds)
        self.assertNotIn("secret-key-123", repr_str)
        self.assertIn("***", repr_str)


class LoadCredentialsTest(absltest.TestCase):
    def setUp(self) -> None:
        self._orig_env = os.environ.get(CREDENTIALS_ENV_VAR)
        if CREDENTIALS_ENV_VAR in os.environ:
            del os.environ[CREDENTIALS_ENV_VAR]

    def tearDown(self) -> None:
        if self._orig_env is not None:
            os.environ[CREDENTIALS_ENV_VAR] = self._orig_env
        elif CREDENTIALS_ENV_VAR in os.environ:
            del os.environ[CREDENTIALS_ENV_VAR]

    def test_explicit_api_key(self) -> None:
        creds = load_credentials(api_key="explicit-key")
        self.assertIsNotNone(creds)
        self.assertEqual(creds.api_key, "explicit-key")

    def test_env_var(self) -> None:
        os.environ[CREDENTIALS_ENV_VAR] = "env-key"
        creds = load_credentials()
        self.assertIsNotNone(creds)
        self.assertEqual(creds.api_key, "env-key")

    def test_explicit_takes_precedence(self) -> None:
        os.environ[CREDENTIALS_ENV_VAR] = "env-key"
        creds = load_credentials(api_key="explicit-key")
        self.assertEqual(creds.api_key, "explicit-key")

    def test_no_credentials(self) -> None:
        creds = load_credentials()
        self.assertIsNone(creds)


class TLSConfigTest(absltest.TestCase):
    def test_default_values(self) -> None:
        config = TLSConfig()
        self.assertIsNone(config.root_certs_path)
        self.assertTrue(config.verify)
        self.assertIsNone(config.server_name_override)

    def test_custom_values(self) -> None:
        config = TLSConfig(
            root_certs_path=Path("/path/to/certs"),
            verify=False,
            server_name_override="example.com",
        )
        self.assertEqual(config.root_certs_path, Path("/path/to/certs"))
        self.assertFalse(config.verify)
        self.assertEqual(config.server_name_override, "example.com")


class GetAuthMetadataTest(absltest.TestCase):
    def test_no_credentials(self) -> None:
        metadata = get_auth_metadata(None)
        self.assertEqual(metadata, ())

    def test_with_credentials(self) -> None:
        creds = Credentials(api_key="test-key")
        metadata = get_auth_metadata(creds)
        self.assertEqual(len(metadata), 1)
        self.assertEqual(metadata[0][0], "authorization")
        self.assertEqual(metadata[0][1], "Bearer test-key")


class RedactCredentialsTest(absltest.TestCase):
    def test_redact_api_key(self) -> None:
        creds = Credentials(api_key="secret123")
        text = "Error with key secret123 in request"
        redacted = redact_credentials(text, creds)
        self.assertNotIn("secret123", redacted)
        self.assertIn("***REDACTED***", redacted)

    def test_no_credentials(self) -> None:
        text = "Some error message"
        redacted = redact_credentials(text, None)
        self.assertEqual(text, redacted)

    def test_key_not_in_text(self) -> None:
        creds = Credentials(api_key="secret123")
        text = "Error with no key"
        redacted = redact_credentials(text, creds)
        self.assertEqual(text, redacted)


if __name__ == "__main__":
    absltest.main()

