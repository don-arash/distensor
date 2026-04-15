"""Tests for the distensor.node CLI argument parsing and TLS wiring."""

import os
import unittest
from pathlib import Path
from unittest import mock

from distensor.node.__main__ import _build_parser, _build_tls_config


class TestNodeMainCLI(unittest.TestCase):
    """Verify --tls / --tls-ca produce a TLSConfig that NodeConfig accepts."""

    def setUp(self) -> None:
        self.env_patcher = mock.patch.dict(os.environ, {}, clear=False)
        self.env_patcher.start()
        for key in ("DISTENSOR_HUB_TLS", "DISTENSOR_HUB_TLS_CA"):
            os.environ.pop(key, None)

    def tearDown(self) -> None:
        self.env_patcher.stop()

    def test_no_tls_by_default(self) -> None:
        args = _build_parser().parse_args(["--hub", "localhost:50051"])
        self.assertFalse(args.tls)
        self.assertIsNone(args.tls_ca)
        self.assertIsNone(_build_tls_config(args))

    def test_tls_flag_uses_system_roots(self) -> None:
        args = _build_parser().parse_args(["--tls", "--hub", "hub.example:443"])
        tls = _build_tls_config(args)
        self.assertIsNotNone(tls)
        assert tls is not None
        self.assertIsNone(tls.root_certs_path)

    def test_tls_ca_implies_tls(self) -> None:
        args = _build_parser().parse_args(["--tls-ca", "/tmp/ca.pem"])
        tls = _build_tls_config(args)
        self.assertIsNotNone(tls)
        assert tls is not None
        self.assertEqual(tls.root_certs_path, Path("/tmp/ca.pem"))

    def test_env_var_enables_tls(self) -> None:
        os.environ["DISTENSOR_HUB_TLS"] = "1"
        args = _build_parser().parse_args([])
        self.assertTrue(args.tls)
        self.assertIsNotNone(_build_tls_config(args))


if __name__ == "__main__":
    unittest.main()
