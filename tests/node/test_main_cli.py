"""Tests for the distensor.node CLI argument parsing and TLS wiring."""

import os
import unittest
from pathlib import Path
from unittest import mock

from distensor.node.__main__ import _build_parser, _build_tls_config

_NODE_ENV_VARS = (
    "DISTENSOR_HUB_TLS",
    "DISTENSOR_HUB_TLS_CA",
    "DISTENSOR_ADVERTISE_HOST",
    "DISTENSOR_ADVERTISE_PORT",
    "DISTENSOR_ADVERTISE_P2P_PORT",
)


class TestNodeMainCLI(unittest.TestCase):
    """Verify --tls / --tls-ca produce a TLSConfig that NodeConfig accepts."""

    def setUp(self) -> None:
        self.env_patcher = mock.patch.dict(os.environ, {}, clear=False)
        self.env_patcher.start()
        for key in _NODE_ENV_VARS:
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


class TestNodeAdvertiseCLI(unittest.TestCase):
    """Verify --advertise-host / --advertise-port plumbing."""

    def setUp(self) -> None:
        self.env_patcher = mock.patch.dict(os.environ, {}, clear=False)
        self.env_patcher.start()
        for key in _NODE_ENV_VARS:
            os.environ.pop(key, None)

    def tearDown(self) -> None:
        self.env_patcher.stop()

    def test_no_advertise_by_default(self) -> None:
        args = _build_parser().parse_args([])
        self.assertIsNone(args.advertise_host)
        self.assertIsNone(args.advertise_port)
        self.assertIsNone(args.advertise_p2p_port)

    def test_advertise_flags_propagate(self) -> None:
        args = _build_parser().parse_args(
            [
                "--advertise-host",
                "203.0.113.7",
                "--advertise-port",
                "50156",
                "--advertise-p2p-port",
                "50157",
            ]
        )
        self.assertEqual(args.advertise_host, "203.0.113.7")
        self.assertEqual(args.advertise_port, 50156)
        self.assertEqual(args.advertise_p2p_port, 50157)

    def test_env_vars_drive_advertise(self) -> None:
        os.environ["DISTENSOR_ADVERTISE_HOST"] = "edge.example.com"
        os.environ["DISTENSOR_ADVERTISE_PORT"] = "60052"
        os.environ["DISTENSOR_ADVERTISE_P2P_PORT"] = "60053"
        args = _build_parser().parse_args([])
        self.assertEqual(args.advertise_host, "edge.example.com")
        self.assertEqual(args.advertise_port, 60052)
        self.assertEqual(args.advertise_p2p_port, 60053)


class TestRegisterUsesAdvertise(unittest.TestCase):
    """Verify Node._register_with_hub honors NodeConfig advertise overrides.

    Builds the registration payload through a stub mesh client and asserts
    the wire fields use the advertise overrides instead of the local hostname,
    without spinning up a real gRPC server.
    """

    def test_register_uses_advertise_host_and_ports(self) -> None:
        from distensor.node.config import NodeConfig
        from distensor.node.server import Node

        captured: dict = {}

        class _StubMesh:
            def register_node(self, req):
                captured["node_id"] = req.node.node_id
                captured["endpoint"] = req.node.endpoint
                captured["p2p_endpoint"] = req.node.p2p_endpoint

                class _Resp:
                    success = True
                    error = None

                return _Resp()

        class _StubBackend:
            pass

        node = Node.__new__(Node)
        node._config = NodeConfig(
            node_id="provider-1",
            port=50052,
            p2p_port=50053,
            advertise_host="203.0.113.7",
            advertise_port=50156,
            advertise_p2p_port=50157,
        )
        node._node_id = "provider-1"
        node._backend = _StubBackend()
        node._public_endpoint = ""

        class _Client:
            mesh = _StubMesh()

        node._hub_client = _Client()

        node._register_with_hub()

        self.assertEqual(captured["node_id"], "provider-1")
        self.assertEqual(captured["endpoint"], "203.0.113.7:50156")
        self.assertEqual(captured["p2p_endpoint"], "203.0.113.7:50157")

    def test_register_falls_back_to_hostname(self) -> None:
        from distensor.node.config import NodeConfig
        from distensor.node.server import Node

        captured: dict = {}

        class _StubMesh:
            def register_node(self, req):
                captured["endpoint"] = req.node.endpoint
                captured["p2p_endpoint"] = req.node.p2p_endpoint

                class _Resp:
                    success = True
                    error = None

                return _Resp()

        class _StubBackend:
            pass

        node = Node.__new__(Node)
        node._config = NodeConfig(node_id="provider-2", port=50052, p2p_port=50053)
        node._node_id = "provider-2"
        node._backend = _StubBackend()
        node._public_endpoint = ""

        class _Client:
            mesh = _StubMesh()

        node._hub_client = _Client()

        with mock.patch.dict(os.environ, {"HOSTNAME": "host-from-env"}, clear=False):
            for k in ("DISTENSOR_NODE_HOST",):
                os.environ.pop(k, None)
            node._register_with_hub()

        self.assertEqual(captured["endpoint"], "host-from-env:50052")
        self.assertEqual(captured["p2p_endpoint"], "host-from-env:50053")


if __name__ == "__main__":
    unittest.main()
