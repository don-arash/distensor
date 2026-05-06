"""Reverse control tunnel: end-to-end and unit tests (ADR-0006).

Spins up the hub's ``MeshServiceImpl`` (which exposes ``OpenControlChannel``)
on a real gRPC server, connects with a fake worker that echoes responses for
``GetSyncEvents``, and verifies that ``ControlChannelRouter.get_sync_events``
delivers the worker's reply to the hub-side caller through the tunnel.
"""

from __future__ import annotations

import threading
import time
from concurrent import futures

import grpc
from absl.testing import absltest

from distensor.hub.config import NodeInfo
from distensor.hub.registry.nodes import NodeRegistry
from distensor.hub.services.control_channel import (
    ControlChannelClosed,
    ControlChannelRouter,
    WorkerNotConnected,
)
from distensor.hub.services.mesh import MeshServiceImpl
from distensor.proto import (
    ControlChannelHello,
    GetSyncEventsRequest,
    GetSyncEventsResponse,
    HubControlResponse,
    SyncEvent,
    Timestamp,
    VersionHeader,
    WorkerControlMessage,
)
from distensor.proto.services_pb2_grpc import (
    MeshServiceStub,
    add_MeshServiceServicer_to_server,
)


def _make_registry_with(node_id: str) -> NodeRegistry:
    reg = NodeRegistry()
    reg.register(
        node_id,
        NodeInfo(
            node_id=node_id,
            endpoint=f"{node_id}:50052",
            p2p_endpoint=f"{node_id}:50053",
            status="idle",
            gpu_type="test",
            gpu_memory_gb=0.0,
            compute_backend="cpu",
            region="test",
        ),
    )
    return reg


class _ServerHarness:
    """Helper: start a hub gRPC server on an ephemeral port."""

    def __init__(self) -> None:
        self.registry = _make_registry_with("worker-A")
        self.mesh = MeshServiceImpl(registry=self.registry)
        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
        add_MeshServiceServicer_to_server(self.mesh, self.server)
        self.port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()
        self.channel = grpc.insecure_channel(f"127.0.0.1:{self.port}")
        self.stub = MeshServiceStub(self.channel)

    def stop(self) -> None:
        self.channel.close()
        self.server.stop(grace=0.5)


class ControlChannelIntegrationTest(absltest.TestCase):
    def test_get_sync_events_round_trip(self) -> None:
        """Hub→worker GetSyncEvents over the reverse tunnel returns the worker's reply."""
        h = _ServerHarness()
        try:
            # Build a request iterator that emits Hello and then waits for
            # responses we feed in. Use a queue-based generator so the
            # client side can react to inbound HubControlRequests.
            import queue

            outbound: queue.Queue = queue.Queue()
            outbound.put(
                WorkerControlMessage(
                    hello=ControlChannelHello(
                        version=VersionHeader(),
                        node_id="worker-A",
                    )
                )
            )

            def request_iter():
                while True:
                    item = outbound.get()
                    if item is None:
                        return
                    yield item

            response_iter = h.stub.OpenControlChannel(request_iter())

            # Reader thread: when the hub pushes a HubControlRequest, build a
            # canned GetSyncEventsResponse and feed it back through ``outbound``.
            def worker_reader():
                try:
                    for hub_request in response_iter:
                        if hub_request.HasField("get_sync_events"):
                            resp = HubControlResponse(
                                tag=hub_request.tag,
                                get_sync_events=GetSyncEventsResponse(
                                    events=[
                                        SyncEvent(
                                            worker_id="worker-A",
                                            timestamp=Timestamp(seconds=1700000000),
                                        )
                                    ]
                                ),
                            )
                            outbound.put(WorkerControlMessage(response=resp))
                except grpc.RpcError:
                    pass  # channel closed during teardown

            reader = threading.Thread(target=worker_reader, daemon=True)
            reader.start()

            # Wait for the hub-side router to register the stream.
            deadline = time.monotonic() + 2.0
            router = h.mesh.control_router
            while time.monotonic() < deadline:
                if router.is_connected("worker-A"):
                    break
                time.sleep(0.02)
            self.assertTrue(router.is_connected("worker-A"))

            # Now make the hub→worker call.
            response = router.get_sync_events(
                "worker-A",
                GetSyncEventsRequest(limit=10),
                timeout_seconds=2.0,
            )
            self.assertEqual(len(response.events), 1)
            self.assertEqual(response.events[0].worker_id, "worker-A")

            # Clean shutdown of worker side.
            outbound.put(None)
        finally:
            h.stop()

    def test_call_without_connected_worker_raises(self) -> None:
        router = ControlChannelRouter()
        with self.assertRaises(WorkerNotConnected):
            router.get_sync_events("nobody", GetSyncEventsRequest())

    def test_close_cancels_pending_calls(self) -> None:
        """When a stream is closed mid-flight, pending callers see ControlChannelClosed."""
        router = ControlChannelRouter(default_timeout_seconds=5.0)
        stream = router.register("worker-X", provider_id=None)

        result_box: dict[str, BaseException | object] = {}

        def caller():
            try:
                result_box["v"] = router.get_sync_events(
                    "worker-X", GetSyncEventsRequest(), timeout_seconds=5.0
                )
            except BaseException as exc:
                result_box["v"] = exc

        t = threading.Thread(target=caller)
        t.start()

        # Give the caller a moment to attach its future.
        time.sleep(0.05)
        router.unregister("worker-X", stream)
        t.join(timeout=2.0)

        self.assertIsInstance(result_box["v"], ControlChannelClosed)


class _StubAuth:
    def __init__(self, provider_id: str | None) -> None:
        self.provider_id = provider_id


class _AbortStubContext:
    """Captures abort() calls without actually killing the call (test only)."""

    def __init__(self, auth: _StubAuth | None = None) -> None:
        self.auth = auth
        self.aborted: tuple[grpc.StatusCode, str] | None = None

    def abort(self, code: grpc.StatusCode, details: str) -> None:
        self.aborted = (code, details)
        raise grpc.RpcError(details)


class OpenControlChannelAuthTest(absltest.TestCase):
    """Auth fail-closed when an authenticated provider claims an unknown node."""

    def test_unregistered_node_with_provider_is_rejected(self) -> None:
        from distensor.hub.registry.nodes import NodeRegistry
        from distensor.hub.services.mesh import MeshServiceImpl

        # Empty registry — node "ghost" was never registered.
        service = MeshServiceImpl(registry=NodeRegistry())
        ctx = _AbortStubContext(auth=_StubAuth(provider_id="prov-1"))

        # First (and only) message is a Hello for an unregistered node.
        msgs = iter(
            [
                WorkerControlMessage(
                    hello=ControlChannelHello(version=VersionHeader(), node_id="ghost"),
                )
            ]
        )

        with self.assertRaises(grpc.RpcError):
            # OpenControlChannel is a generator; we have to drain it.
            for _ in service.OpenControlChannel(msgs, ctx):
                pass

        self.assertIsNotNone(ctx.aborted)
        self.assertEqual(ctx.aborted[0], grpc.StatusCode.FAILED_PRECONDITION)


if __name__ == "__main__":
    absltest.main()
