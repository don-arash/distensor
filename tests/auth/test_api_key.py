"""Tests for API key parsing and loading.

Covers both key formats:

- **v2**: ``dt_(u|p)_<32 base64url chars>`` — issued by the cloud auth
  service; ``u`` = user/trainer, ``p`` = provider.
- **legacy**: ``dst_(live|test|dev)_<32 alphanumeric chars>`` — still
  accepted during the transition.
"""

import os
from pathlib import Path
from unittest import mock

from absl.testing import absltest

from distensor.auth.api_key import (
    API_KEY_ENV_VAR,
    LEGACY_API_KEY_PATTERN,
    V2_API_KEY_PATTERN,
    APIKey,
    load_api_key,
    require_api_key,
)
from distensor.core.exceptions import AuthenticationError


class APIKeyPatternTest(absltest.TestCase):
    # Legacy format --------------------------------------------------------

    def test_valid_live_key(self) -> None:
        key = "dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        self.assertIsNotNone(LEGACY_API_KEY_PATTERN.match(key))

    def test_valid_test_key(self) -> None:
        key = "dst_test_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        self.assertIsNotNone(LEGACY_API_KEY_PATTERN.match(key))

    def test_valid_dev_key(self) -> None:
        key = "dst_dev_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        self.assertIsNotNone(LEGACY_API_KEY_PATTERN.match(key))

    def test_legacy_invalid_prefix(self) -> None:
        key = "xxx_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        self.assertIsNone(LEGACY_API_KEY_PATTERN.match(key))

    def test_legacy_invalid_type(self) -> None:
        key = "dst_prod_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        self.assertIsNone(LEGACY_API_KEY_PATTERN.match(key))

    def test_legacy_invalid_body_too_short(self) -> None:
        key = "dst_live_a1b2c3d4"
        self.assertIsNone(LEGACY_API_KEY_PATTERN.match(key))

    def test_legacy_invalid_body_too_long(self) -> None:
        key = "dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6extra"
        self.assertIsNone(LEGACY_API_KEY_PATTERN.match(key))

    def test_legacy_invalid_body_special_chars(self) -> None:
        key = "dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5_!"
        self.assertIsNone(LEGACY_API_KEY_PATTERN.match(key))

    # v2 format ------------------------------------------------------------

    def test_valid_v2_user_key(self) -> None:
        key = "dt_u_abcdefghijklmnopqrstuvwxyz012345"
        self.assertIsNotNone(V2_API_KEY_PATTERN.match(key))

    def test_valid_v2_provider_key(self) -> None:
        key = "dt_p_abcdefghijklmnopqrstuvwxyz012345"
        self.assertIsNotNone(V2_API_KEY_PATTERN.match(key))

    def test_valid_v2_key_base64url_charset(self) -> None:
        # token_urlsafe produces base64url: includes - and _
        key = "dt_u_abc-def_ghi-jkl_mno-pqr_stu-vwx_yz0"[:37]
        self.assertIsNotNone(V2_API_KEY_PATTERN.match(key))

    def test_v2_invalid_owner_type(self) -> None:
        # "a" is not a valid owner-type marker; only u/p are.
        key = "dt_a_abcdefghijklmnopqrstuvwxyz012345"
        self.assertIsNone(V2_API_KEY_PATTERN.match(key))

    def test_v2_invalid_body_too_short(self) -> None:
        key = "dt_u_short"
        self.assertIsNone(V2_API_KEY_PATTERN.match(key))

    def test_v2_invalid_body_too_long(self) -> None:
        key = "dt_u_abcdefghijklmnopqrstuvwxyz012345toolong"
        self.assertIsNone(V2_API_KEY_PATTERN.match(key))


class APIKeyParseTest(absltest.TestCase):
    # Legacy format --------------------------------------------------------

    def test_parse_legacy_live_key(self) -> None:
        key = "dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        parsed = APIKey.parse(key)
        self.assertEqual(parsed.value, key)
        self.assertEqual(parsed.format, "legacy")
        self.assertEqual(parsed.key_type, "live")
        self.assertTrue(parsed.is_live)
        self.assertFalse(parsed.is_test)
        self.assertFalse(parsed.is_dev)
        self.assertTrue(parsed.is_legacy)
        self.assertIsNone(parsed.owner_type)
        self.assertFalse(parsed.is_user)
        self.assertFalse(parsed.is_provider)

    def test_parse_legacy_test_key(self) -> None:
        key = "dst_test_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        parsed = APIKey.parse(key)
        self.assertEqual(parsed.format, "legacy")
        self.assertEqual(parsed.key_type, "test")
        self.assertFalse(parsed.is_live)
        self.assertTrue(parsed.is_test)
        self.assertFalse(parsed.is_dev)

    def test_parse_legacy_dev_key(self) -> None:
        key = "dst_dev_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        parsed = APIKey.parse(key)
        self.assertEqual(parsed.format, "legacy")
        self.assertEqual(parsed.key_type, "dev")
        self.assertTrue(parsed.is_dev)

    # v2 format ------------------------------------------------------------

    def test_parse_v2_user_key(self) -> None:
        key = "dt_u_abcdefghijklmnopqrstuvwxyz012345"
        parsed = APIKey.parse(key)
        self.assertEqual(parsed.value, key)
        self.assertEqual(parsed.format, "v2")
        self.assertEqual(parsed.key_type, "user")
        self.assertEqual(parsed.owner_type, "user")
        self.assertTrue(parsed.is_user)
        self.assertFalse(parsed.is_provider)
        self.assertFalse(parsed.is_legacy)
        # Legacy environment predicates all False for v2 keys.
        self.assertFalse(parsed.is_live)
        self.assertFalse(parsed.is_test)
        self.assertFalse(parsed.is_dev)

    def test_parse_v2_provider_key(self) -> None:
        key = "dt_p_abcdefghijklmnopqrstuvwxyz012345"
        parsed = APIKey.parse(key)
        self.assertEqual(parsed.format, "v2")
        self.assertEqual(parsed.key_type, "provider")
        self.assertEqual(parsed.owner_type, "provider")
        self.assertTrue(parsed.is_provider)
        self.assertFalse(parsed.is_user)

    def test_parse_v2_key_with_base64url_chars(self) -> None:
        # Realistic token_urlsafe output includes - and _.
        key = "dt_u_abc-def_ghi-jkl_mno-pqr_stu-vwxy"
        parsed = APIKey.parse(key)
        self.assertEqual(parsed.format, "v2")
        self.assertTrue(parsed.is_user)

    # Shared failure modes ------------------------------------------------

    def test_parse_empty_key(self) -> None:
        with self.assertRaises(AuthenticationError) as ctx:
            APIKey.parse("")
        self.assertIn("empty", str(ctx.exception))

    def test_parse_invalid_format(self) -> None:
        with self.assertRaises(AuthenticationError) as ctx:
            APIKey.parse("invalid_key")
        self.assertIn("Invalid API key format", str(ctx.exception))

    def test_parse_error_mentions_both_formats(self) -> None:
        """Error message should tell the user about both v2 and legacy."""
        with self.assertRaises(AuthenticationError) as ctx:
            APIKey.parse("not_a_real_key")
        msg = str(ctx.exception)
        self.assertIn("dt_", msg)
        self.assertIn("dst_", msg)

    def test_masked_property_legacy(self) -> None:
        key = "dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
        parsed = APIKey.parse(key)
        masked = parsed.masked
        self.assertIn("dst_live_a1b", masked)
        self.assertIn("o5p6", masked)
        self.assertIn("...", masked)
        self.assertNotEqual(masked, key)

    def test_masked_property_v2(self) -> None:
        key = "dt_u_abcdefghijklmnopqrstuvwxyz012345"
        parsed = APIKey.parse(key)
        masked = parsed.masked
        self.assertIn("dt_u_", masked)
        self.assertIn("2345", masked)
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
