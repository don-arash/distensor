"""Tests for ComputeServiceImpl.shutdown() closing cached ClientManagers."""

from __future__ import annotations

import unittest
from unittest import mock

from distensor.node.server import TensorBuffer
from distensor.node.services.compute import ComputeServiceImpl
from distensor.proto import JobId, LoadShardRequest
from distensor.proto.worker_pb2 import PPSyncConfig, TPSyncConfig


class TestComputeServiceShutdown(unittest.TestCase):
    """Verify shutdown() closes all cached ClientManager instances."""

    @mock.patch("distensor.node.services.compute.ClientManager")
    def test_shutdown_closes_dp_managers(self, mock_cm_cls: mock.MagicMock) -> None:
        """DP peer managers created during ZeRO-3 materialize are closed."""
        mock_mgr = mock.MagicMock()
        mock_cm_cls.return_value = mock_mgr

        buffer = TensorBuffer()
        shards = {}
        svc = ComputeServiceImpl(node_id="n1", buffer=buffer, shards=shards, device="cpu")

        # Manually populate DP managers (normally built lazily in _zero3_materialize_for_shard)
        svc._dp_peer_managers[("job1", 0, 0)] = {1: mock_mgr, 2: mock.MagicMock()}

        svc.shutdown()

        mock_mgr.close.assert_called_once()
        self.assertEqual(svc._dp_peer_managers, {})

    @mock.patch("distensor.node.services.compute.ClientManager")
    def test_shutdown_closes_tp_managers(self, mock_cm_cls: mock.MagicMock) -> None:
        """TP peer managers created during LoadModelShard are closed."""
        mgr1 = mock.MagicMock()
        mock_cm_cls.return_value = mgr1

        buffer = TensorBuffer()
        shards = {}
        svc = ComputeServiceImpl(node_id="n1", buffer=buffer, shards=shards, device="cpu")

        req = LoadShardRequest(
            job_id=JobId(uuid="job_tp"),
            stage_id=0,
            layer_names=["layer0"],
            is_first_stage=True,
            is_last_stage=True,
            dp_rank=0,
            dp_degree=1,
            tp_rank=0,
            tp_degree=2,
            tp_sync_config=TPSyncConfig(
                enabled=True,
                tp_rank=0,
                tp_degree=2,
                dp_rank=0,
                pp_stage=0,
                peer_endpoints={1: "localhost:50100"},
                sync_point_patterns=["layer0"],
            ),
        )
        resp = svc.LoadModelShard(req, context=None)  # type: ignore[arg-type]
        self.assertTrue(resp.success, resp.error_message)
        self.assertIn("job_tp", svc._tp_peer_managers)

        svc.shutdown()

        mgr1.close.assert_called_once()
        self.assertEqual(svc._tp_peer_managers, {})

    @mock.patch("distensor.node.services.compute.ClientManager")
    def test_shutdown_closes_pp_managers(self, mock_cm_cls: mock.MagicMock) -> None:
        """PP peer managers created during LoadModelShard are closed."""
        mgr_prev = mock.MagicMock()
        mgr_next = mock.MagicMock()
        mock_cm_cls.side_effect = [mgr_prev, mgr_next]

        buffer = TensorBuffer()
        shards = {}
        svc = ComputeServiceImpl(node_id="n1", buffer=buffer, shards=shards, device="cpu")

        req = LoadShardRequest(
            job_id=JobId(uuid="job_pp"),
            stage_id=1,
            layer_names=["layer1"],
            is_first_stage=False,
            is_last_stage=False,
            dp_rank=0,
            dp_degree=1,
            tp_rank=0,
            tp_degree=1,
            pp_sync_config=PPSyncConfig(
                enabled=True,
                pp_stage=1,
                pp_degree=3,
                dp_rank=0,
                tp_rank=0,
                prev_stage_endpoint="localhost:50200",
                next_stage_endpoint="localhost:50201",
            ),
        )
        resp = svc.LoadModelShard(req, context=None)  # type: ignore[arg-type]
        self.assertTrue(resp.success, resp.error_message)
        self.assertIn("job_pp", svc._pp_peer_managers)

        svc.shutdown()

        mgr_prev.close.assert_called_once()
        mgr_next.close.assert_called_once()
        self.assertEqual(svc._pp_peer_managers, {})

    @mock.patch("distensor.node.services.compute.ClientManager")
    def test_shutdown_closes_all_manager_types(self, _mock_cm_cls: mock.MagicMock) -> None:
        """All three manager caches are emptied after shutdown."""
        buffer = TensorBuffer()
        shards = {}
        svc = ComputeServiceImpl(node_id="n1", buffer=buffer, shards=shards, device="cpu")

        # Populate all three caches manually
        dp_mgr = mock.MagicMock()
        tp_mgr = mock.MagicMock()
        pp_mgr = mock.MagicMock()
        svc._dp_peer_managers[("j1", 0, 0)] = {1: dp_mgr}
        svc._tp_peer_managers["j1"] = {1: tp_mgr}
        svc._pp_peer_managers["j1"] = {"prev": pp_mgr}

        svc.shutdown()

        dp_mgr.close.assert_called_once()
        tp_mgr.close.assert_called_once()
        pp_mgr.close.assert_called_once()
        self.assertEqual(svc._dp_peer_managers, {})
        self.assertEqual(svc._tp_peer_managers, {})
        self.assertEqual(svc._pp_peer_managers, {})

    def test_shutdown_idempotent(self) -> None:
        """Calling shutdown() twice does not raise."""
        buffer = TensorBuffer()
        svc = ComputeServiceImpl(node_id="n1", buffer=buffer, shards={}, device="cpu")
        svc.shutdown()
        svc.shutdown()


if __name__ == "__main__":
    unittest.main()
