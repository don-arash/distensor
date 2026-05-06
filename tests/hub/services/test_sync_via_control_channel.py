"""SyncServiceImpl.GetSyncEvents fans out via the reverse-tunnel router.

Replaces the legacy direct-WorkerClient path that broke whenever the hub
couldn't route to the worker's advertised endpoint (ADR-0006).
"""

from __future__ import annotations

from unittest.mock import MagicMock

from absl.testing import absltest

from distensor.hub.services.sync import SyncServiceImpl
from distensor.proto import (
    GetSyncEventsRequest,
    GetSyncEventsResponse,
    SyncEvent,
    Timestamp,
)


class SyncViaControlChannelTest(absltest.TestCase):
    def test_fanout_uses_router_when_present(self) -> None:
        router = MagicMock()
        router.connected_workers.return_value = ["w1", "w2"]
        router.get_sync_events.side_effect = [
            GetSyncEventsResponse(
                events=[SyncEvent(worker_id="w1", timestamp=Timestamp(seconds=100))]
            ),
            GetSyncEventsResponse(
                events=[SyncEvent(worker_id="w2", timestamp=Timestamp(seconds=200))]
            ),
        ]

        service = SyncServiceImpl(control_router=router)
        resp = service.GetSyncEvents(GetSyncEventsRequest(limit=10), context=None)

        self.assertEqual(len(resp.events), 2)
        self.assertEqual({e.worker_id for e in resp.events}, {"w1", "w2"})
        # Sorted by timestamp ascending
        self.assertEqual(resp.events[0].worker_id, "w1")
        self.assertEqual(router.get_sync_events.call_count, 2)

    def test_router_failure_for_one_worker_skips_that_worker(self) -> None:
        router = MagicMock()
        router.connected_workers.return_value = ["good", "bad"]
        router.get_sync_events.side_effect = [
            GetSyncEventsResponse(
                events=[SyncEvent(worker_id="good", timestamp=Timestamp(seconds=1))]
            ),
            RuntimeError("worker offline"),
        ]

        service = SyncServiceImpl(control_router=router)
        resp = service.GetSyncEvents(GetSyncEventsRequest(limit=10), context=None)

        self.assertEqual(len(resp.events), 1)
        self.assertEqual(resp.events[0].worker_id, "good")


if __name__ == "__main__":
    absltest.main()
