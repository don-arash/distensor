"""Tests for core.session module."""

from absl.testing import absltest

from distensor.core.exceptions import SessionError
from distensor.core.modes import Mode
from distensor.core.session import get_session, init, is_initialized, reset


class SessionTest(absltest.TestCase):
    def setUp(self) -> None:
        reset()

    def tearDown(self) -> None:
        reset()

    def test_init_local_mode(self) -> None:
        session = init(mode="local")
        self.assertEqual(session.mode, Mode.LOCAL)
        self.assertIsNone(session.api_key)
        self.assertIsNone(session.seed)

    def test_init_with_seed(self) -> None:
        session = init(mode="local", seed=42)
        self.assertEqual(session.seed, 42)

    def test_init_mode_enum(self) -> None:
        session = init(mode=Mode.LOCAL)
        self.assertEqual(session.mode, Mode.LOCAL)

    def test_is_initialized_false(self) -> None:
        self.assertFalse(is_initialized())

    def test_is_initialized_true(self) -> None:
        init(mode="local")
        self.assertTrue(is_initialized())

    def test_get_session_not_initialized(self) -> None:
        with self.assertRaises(SessionError) as cm:
            get_session()
        self.assertIn("not initialized", str(cm.exception))

    def test_get_session_success(self) -> None:
        init(mode="local")
        session = get_session()
        self.assertEqual(session.mode, Mode.LOCAL)

    def test_init_twice_raises_error(self) -> None:
        init(mode="local")
        with self.assertRaises(SessionError) as cm:
            init(mode="local")
        self.assertIn("already initialized", str(cm.exception))

    def test_reset_allows_reinit(self) -> None:
        init(mode="local")
        reset()
        self.assertFalse(is_initialized())
        init(mode="local")
        self.assertTrue(is_initialized())

    def test_cloud_mode_requires_api_key(self) -> None:
        with self.assertRaises(SessionError) as cm:
            init(mode="sandbox")
        self.assertIn("API key required", str(cm.exception))

    def test_cloud_mode_with_api_key(self) -> None:
        session = init(mode="sandbox", api_key="test-key")
        self.assertEqual(session.api_key, "test-key")

    def test_session_to_dict(self) -> None:
        init(mode="local", seed=42)
        session = get_session()
        result = session.to_dict()
        self.assertEqual(result["mode"], "local")
        self.assertEqual(result["seed"], 42)
        self.assertFalse(result["is_cloud"])


if __name__ == "__main__":
    absltest.main()
