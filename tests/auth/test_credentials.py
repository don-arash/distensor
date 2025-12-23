"""Tests for credential storage management."""

import os
from pathlib import Path
from unittest import mock

from absl.testing import absltest

from distensor.auth.credentials import (
    HUB_ENDPOINT_ENV_VAR,
    CredentialStore,
)


class CredentialStoreSaveKeyTest(absltest.TestCase):
    def test_save_key_creates_directory(self) -> None:
        mock_dir = mock.MagicMock(spec=Path)
        mock_file = mock.MagicMock(spec=Path)

        with (
            mock.patch("distensor.auth.credentials.DISTENSOR_DIR", mock_dir),
            mock.patch("distensor.auth.credentials.CREDENTIALS_FILE", mock_file),
        ):
            CredentialStore.save_key("test_key")

        mock_dir.mkdir.assert_called_once_with(parents=True, exist_ok=True)

    def test_save_key_writes_content(self) -> None:
        mock_dir = mock.MagicMock(spec=Path)
        mock_file = mock.MagicMock(spec=Path)

        with (
            mock.patch("distensor.auth.credentials.DISTENSOR_DIR", mock_dir),
            mock.patch("distensor.auth.credentials.CREDENTIALS_FILE", mock_file),
        ):
            CredentialStore.save_key("my_api_key")

        mock_file.write_text.assert_called_once_with("my_api_key")

    def test_save_key_sets_permissions(self) -> None:
        mock_dir = mock.MagicMock(spec=Path)
        mock_file = mock.MagicMock(spec=Path)

        with (
            mock.patch("distensor.auth.credentials.DISTENSOR_DIR", mock_dir),
            mock.patch("distensor.auth.credentials.CREDENTIALS_FILE", mock_file),
        ):
            CredentialStore.save_key("test_key")

        mock_file.chmod.assert_called_once_with(0o600)


class CredentialStoreDeleteKeyTest(absltest.TestCase):
    def test_delete_existing_key(self) -> None:
        mock_file = mock.MagicMock(spec=Path)
        mock_file.exists.return_value = True

        with mock.patch("distensor.auth.credentials.CREDENTIALS_FILE", mock_file):
            result = CredentialStore.delete_key()

        self.assertTrue(result)
        mock_file.unlink.assert_called_once()

    def test_delete_nonexistent_key(self) -> None:
        mock_file = mock.MagicMock(spec=Path)
        mock_file.exists.return_value = False

        with mock.patch("distensor.auth.credentials.CREDENTIALS_FILE", mock_file):
            result = CredentialStore.delete_key()

        self.assertFalse(result)
        mock_file.unlink.assert_not_called()


class CredentialStoreHasKeyTest(absltest.TestCase):
    def test_has_key_when_file_exists_with_content(self) -> None:
        mock_file = mock.MagicMock(spec=Path)
        mock_file.exists.return_value = True
        mock_file.read_text.return_value = "some_key"

        with mock.patch("distensor.auth.credentials.CREDENTIALS_FILE", mock_file):
            result = CredentialStore.has_key()

        self.assertTrue(result)

    def test_has_key_when_file_empty(self) -> None:
        mock_file = mock.MagicMock(spec=Path)
        mock_file.exists.return_value = True
        mock_file.read_text.return_value = "   "

        with mock.patch("distensor.auth.credentials.CREDENTIALS_FILE", mock_file):
            result = CredentialStore.has_key()

        self.assertFalse(result)

    def test_has_key_when_file_not_exists(self) -> None:
        mock_file = mock.MagicMock(spec=Path)
        mock_file.exists.return_value = False

        with mock.patch("distensor.auth.credentials.CREDENTIALS_FILE", mock_file):
            result = CredentialStore.has_key()

        self.assertFalse(result)


class CredentialStoreHubEndpointTest(absltest.TestCase):
    def setUp(self) -> None:
        self._orig_env = os.environ.get(HUB_ENDPOINT_ENV_VAR)
        if HUB_ENDPOINT_ENV_VAR in os.environ:
            del os.environ[HUB_ENDPOINT_ENV_VAR]

    def tearDown(self) -> None:
        if self._orig_env is not None:
            os.environ[HUB_ENDPOINT_ENV_VAR] = self._orig_env
        elif HUB_ENDPOINT_ENV_VAR in os.environ:
            del os.environ[HUB_ENDPOINT_ENV_VAR]

    def test_get_endpoint_from_env(self) -> None:
        os.environ[HUB_ENDPOINT_ENV_VAR] = "https://hub.example.com:443"
        result = CredentialStore.get_hub_endpoint()
        self.assertEqual(result, "https://hub.example.com:443")

    def test_get_endpoint_from_file(self) -> None:
        mock_file = mock.MagicMock(spec=Path)
        mock_file.exists.return_value = True
        mock_file.read_text.return_value = "https://hub.example.com:443"

        with mock.patch("distensor.auth.credentials.HUB_ENDPOINT_FILE", mock_file):
            result = CredentialStore.get_hub_endpoint()

        self.assertEqual(result, "https://hub.example.com:443")

    def test_env_takes_precedence_over_file(self) -> None:
        os.environ[HUB_ENDPOINT_ENV_VAR] = "https://env.example.com"
        mock_file = mock.MagicMock(spec=Path)
        mock_file.exists.return_value = True
        mock_file.read_text.return_value = "https://file.example.com"

        with mock.patch("distensor.auth.credentials.HUB_ENDPOINT_FILE", mock_file):
            result = CredentialStore.get_hub_endpoint()

        self.assertEqual(result, "https://env.example.com")

    def test_get_endpoint_returns_none(self) -> None:
        mock_file = mock.MagicMock(spec=Path)
        mock_file.exists.return_value = False

        with mock.patch("distensor.auth.credentials.HUB_ENDPOINT_FILE", mock_file):
            result = CredentialStore.get_hub_endpoint()

        self.assertIsNone(result)

    def test_save_hub_endpoint(self) -> None:
        mock_dir = mock.MagicMock(spec=Path)
        mock_file = mock.MagicMock(spec=Path)

        with (
            mock.patch("distensor.auth.credentials.DISTENSOR_DIR", mock_dir),
            mock.patch("distensor.auth.credentials.HUB_ENDPOINT_FILE", mock_file),
        ):
            CredentialStore.save_hub_endpoint("https://hub.example.com")

        mock_dir.mkdir.assert_called_once_with(parents=True, exist_ok=True)
        mock_file.write_text.assert_called_once_with("https://hub.example.com")

    def test_delete_hub_endpoint(self) -> None:
        mock_file = mock.MagicMock(spec=Path)
        mock_file.exists.return_value = True

        with mock.patch("distensor.auth.credentials.HUB_ENDPOINT_FILE", mock_file):
            result = CredentialStore.delete_hub_endpoint()

        self.assertTrue(result)
        mock_file.unlink.assert_called_once()


if __name__ == "__main__":
    absltest.main()
