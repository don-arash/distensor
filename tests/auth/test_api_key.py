"""Tests for API key parsing and loading."""

import os
from pathlib import Path
from unittest import mock

from absl.testing import absltest

from distensor.auth.api_key import (
    API_KEY_ENV_VAR,
    API_KEY_PATTERN,
    APIKey,
    load_api_key,
    require_api_key,
)
from distensor.core.exceptions import AuthenticationError


class APIKeyPatternTest(absltest.TestCase):
    def test_valid_live_key(self) -> None:
        key = "dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        self.assertIsNotNone(API_KEY_PATTERN.match(key))

    def test_valid_test_key(self) -> None:
        key = "dst_test_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        self.assertIsNotNone(API_KEY_PATTERN.match(key))

    def test_valid_dev_key(self) -> None:
        key = "dst_dev_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        self.assertIsNotNone(API_KEY_PATTERN.match(key))

    def test_invalid_prefix(self) -> None:
        key = "xxx_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        self.assertIsNone(API_KEY_PATTERN.match(key))

    def test_invalid_type(self) -> None:
        key = "dst_prod_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        self.assertIsNone(API_KEY_PATTERN.match(key))

    def test_invalid_body_too_short(self) -> None:
        key = "dst_live_a1b2c3d4"
        self.assertIsNone(API_KEY_PATTERN.match(key))

    def test_invalid_body_too_long(self) -> None:
        key = "dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6extra"
        self.assertIsNone(API_KEY_PATTERN.match(key))

    def test_invalid_body_special_chars(self) -> None:
        key = "dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5_!"
        self.assertIsNone(API_KEY_PATTERN.match(key))


class APIKeyParseTest(absltest.TestCase):
    def test_parse_live_key(self) -> None:
        key = "dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        parsed = APIKey.parse(key)
        self.assertEqual(parsed.value, key)
        self.assertEqual(parsed.key_type, "live")
        self.assertTrue(parsed.is_live)
        self.assertFalse(parsed.is_test)
        self.assertFalse(parsed.is_dev)

    def test_parse_test_key(self) -> None:
        key = "dst_test_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        parsed = APIKey.parse(key)
        self.assertEqual(parsed.key_type, "test")
        self.assertFalse(parsed.is_live)
        self.assertTrue(parsed.is_test)
        self.assertFalse(parsed.is_dev)

    def test_parse_dev_key(self) -> None:
        key = "dst_dev_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        parsed = APIKey.parse(key)
        self.assertEqual(parsed.key_type, "dev")
        self.assertFalse(parsed.is_live)
        self.assertFalse(parsed.is_test)
        self.assertTrue(parsed.is_dev)

    def test_parse_empty_key(self) -> None:
        with self.assertRaises(AuthenticationError) as ctx:
            APIKey.parse("")
        self.assertIn("empty", str(ctx.exception))

    def test_parse_invalid_format(self) -> None:
        with self.assertRaises(AuthenticationError) as ctx:
            APIKey.parse("invalid_key")
        self.assertIn("Invalid API key format", str(ctx.exception))

    def test_masked_property(self) -> None:
        key = "dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        parsed = APIKey.parse(key)
        masked = parsed.masked
        self.assertIn("dst_live_a1b", masked)
        self.assertIn("o5p6", masked)
        self.assertIn("...", masked)
        self.assertNotEqual(masked, key)

    def test_repr(self) -> None:
        key = "dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        parsed = APIKey.parse(key)
        repr_str = repr(parsed)
        self.assertIn("APIKey", repr_str)
        # Full key should not appear in repr
        self.assertNotIn(key, repr_str)

    def test_frozen_dataclass(self) -> None:
        key = "dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        parsed = APIKey.parse(key)
        with self.assertRaises(AttributeError):
            parsed.value = "other"  # type: ignore


class LoadAPIKeyTest(absltest.TestCase):
    def setUp(self) -> None:
        self._orig_env = os.environ.get(API_KEY_ENV_VAR)
        if API_KEY_ENV_VAR in os.environ:
            del os.environ[API_KEY_ENV_VAR]

    def tearDown(self) -> None:
        if self._orig_env is not None:
            os.environ[API_KEY_ENV_VAR] = self._orig_env
        elif API_KEY_ENV_VAR in os.environ:
            del os.environ[API_KEY_ENV_VAR]

    def test_load_from_env(self) -> None:
        key = "dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        os.environ[API_KEY_ENV_VAR] = key
        loaded = load_api_key()
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.value, key)

    def test_load_from_file(self) -> None:
        key = "dst_test_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        mock_path = mock.MagicMock(spec=Path)
        mock_path.exists.return_value = True
        mock_path.read_text.return_value = key

        with mock.patch("distensor.auth.api_key.CREDENTIALS_PATH", mock_path):
            loaded = load_api_key()

        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.value, key)

    def test_env_takes_precedence_over_file(self) -> None:
        env_key = "dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        file_key = "dst_test_z1y2x3w4v5u6t7s8r9q0p1o2n3m4l5k6"
        os.environ[API_KEY_ENV_VAR] = env_key

        mock_path = mock.MagicMock(spec=Path)
        mock_path.exists.return_value = True
        mock_path.read_text.return_value = file_key

        with mock.patch("distensor.auth.api_key.CREDENTIALS_PATH", mock_path):
            loaded = load_api_key()

        self.assertEqual(loaded.value, env_key)

    def test_no_key_returns_none(self) -> None:
        mock_path = mock.MagicMock(spec=Path)
        mock_path.exists.return_value = False

        with mock.patch("distensor.auth.api_key.CREDENTIALS_PATH", mock_path):
            loaded = load_api_key()

        self.assertIsNone(loaded)

    def test_empty_file_returns_none(self) -> None:
        mock_path = mock.MagicMock(spec=Path)
        mock_path.exists.return_value = True
        mock_path.read_text.return_value = "   "

        with mock.patch("distensor.auth.api_key.CREDENTIALS_PATH", mock_path):
            loaded = load_api_key()

        self.assertIsNone(loaded)


class RequireAPIKeyTest(absltest.TestCase):
    def setUp(self) -> None:
        self._orig_env = os.environ.get(API_KEY_ENV_VAR)
        if API_KEY_ENV_VAR in os.environ:
            del os.environ[API_KEY_ENV_VAR]

    def tearDown(self) -> None:
        if self._orig_env is not None:
            os.environ[API_KEY_ENV_VAR] = self._orig_env
        elif API_KEY_ENV_VAR in os.environ:
            del os.environ[API_KEY_ENV_VAR]

    def test_require_returns_key_when_present(self) -> None:
        key = "dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        os.environ[API_KEY_ENV_VAR] = key
        loaded = require_api_key()
        self.assertEqual(loaded.value, key)

    def test_require_raises_when_missing(self) -> None:
        mock_path = mock.MagicMock(spec=Path)
        mock_path.exists.return_value = False

        with (
            mock.patch("distensor.auth.api_key.CREDENTIALS_PATH", mock_path),
            self.assertRaises(AuthenticationError) as ctx,
        ):
            require_api_key()

        self.assertIn(API_KEY_ENV_VAR, str(ctx.exception))


if __name__ == "__main__":
    absltest.main()
