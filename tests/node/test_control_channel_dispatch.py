"""Worker-side control-channel dispatch translates ``context.abort()``
into a structured error envelope (ADR-0006 review feedback).
"""

from __future__ import annotations

import queue

import grpc
from absl.testing import absltest

from distensor.node.control_channel import ControlChannelClient
from distensor.proto import (
    ErrorCode,
    GetSyncEventsRequest,
    HubControlRequest,
    WorkerControlMessage,
)


class _AbortingService:
    """Stand-in compute service whose handler aborts via context.abort."""

    def GetSyncEvents(self, request, context):  # noqa: ARG002
        context.abort(grpc.StatusCode.FAILED_PRECONDITION, "no event logger attached")


class _NoopStub:
    def OpenControlChannel(self, *_a, **_k):
        raise NotImplementedError


class DispatchAbortTranslationTest(absltest.TestCase):
    def test_abort_becomes_typed_error_envelope(self) -> None:
        client = ControlChannelClient(
            node_id="w1",
            stub=_NoopStub(),
            compute_service=_AbortingService(),
        )

        # Drive _handle directly with a dedicated outbox so the response
        # shows up there rather than in some session-bound queue.
        outbox: queue.Queue = queue.Queue()
        request = HubControlRequest(tag="t1", get_sync_events=GetSyncEventsRequest())
        client._handle(outbox, request)

        msg = outbox.get(timeout=1.0)
        self.assertIsInstance(msg, WorkerControlMessage)
        resp = msg.response
        self.assertEqual(resp.tag, "t1")
        self.assertEqual(resp.error.code, ErrorCode.ERROR_CODE_FAILED_PRECONDITION)
        self.assertIn("no event logger", resp.error.message)


if __name__ == "__main__":
    absltest.main()
