"""Worker-side client for the hub→worker reverse control tunnel (ADR-0006).

The worker holds a single long-lived bidirectional stream to the hub
(``MeshService.OpenControlChannel``), opened just after registration. The hub
pushes ``HubControlRequest`` envelopes; this module dispatches them to the
local ``ComputeServiceImpl`` handlers and writes a matching ``HubControlResponse``
back. The stream is the only path into a worker behind NAT/CGNAT, so its
reconnect policy mirrors the heartbeat loop's exponential backoff.

The handler is intentionally tolerant: an unsupported request kind returns a
typed error envelope rather than dropping the message, and an exception in a
handler is logged and surfaced as ``ERROR_CODE_INTERNAL`` so a misbehaving
worker doesn't strand a hub-side caller forever.
"""

from __future__ import annotations

import logging
import queue
import threading
from concurrent import futures
from typing import TYPE_CHECKING

import grpc

from distensor.comm.messages import make_version_header
from distensor.proto import (
    ControlChannelHello,
    Error,
    ErrorCode,
    HubControlRequest,
    HubControlResponse,
    WorkerControlMessage,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from distensor.proto.services_pb2_grpc import MeshServiceStub

logger = logging.getLogger(__name__)


class ControlChannelClient:
    """Long-lived worker→hub bidi stream that serves hub-initiated calls.

    ``compute_service`` must expose ``GetSyncEvents``, ``MeasureP2PLinks``,
    and ``GetDiagnostics`` with the same signatures as
    ``distensor.node.services.compute.ComputeServiceImpl``.

    ``open_stream`` is a callable that returns a (response_iterator,
    request_iterator_callback) pair. In production this wraps the
    ``MeshServiceStub.OpenControlChannel`` call; tests override it with an
    in-memory pipe.
    """

    def __init__(
        self,
        node_id: str,
        stub: MeshServiceStub,
        compute_service,
        metadata: list[tuple[str, str]] | None = None,
        max_workers: int = 4,
        reconnect_initial_seconds: float = 5.0,
        reconnect_max_seconds: float = 300.0,
    ) -> None:
        self._node_id = node_id
        self._stub = stub
        self._compute_service = compute_service
        self._metadata = metadata or []
        self._executor = futures.ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix=f"ctrl-{node_id}"
        )
        self._reconnect_initial = reconnect_initial_seconds
        self._reconnect_max = reconnect_max_seconds

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._outbox: queue.Queue = queue.Queue()
        self._reconnect_count = 0
        self._lock = threading.Lock()

    # ----- lifecycle -----

    def start(self) -> None:
        """Spawn the background thread that maintains the stream."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        thread = threading.Thread(
            target=self._run,
            name=f"control-channel-{self._node_id}",
            daemon=True,
        )
        self._thread = thread
        thread.start()

    def stop(self) -> None:
        """Signal the stream to close and wait briefly for the thread to exit."""
        self._stop.set()
        # Push a sentinel so the request iterator can wake and close the call.
        self._outbox.put(None)
        thread = self._thread
        if thread is not None:
            thread.join(timeout=5.0)
        self._executor.shutdown(wait=False)

    @property
    def is_connected(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ----- main loop -----

    def _run(self) -> None:
        """Connect, serve until disconnect, back off, repeat."""
        while not self._stop.is_set():
            try:
                self._serve_one_session()
                # Clean exit (server closed normally): reset backoff.
                self._reconnect_count = 0
            except grpc.RpcError as exc:
                logger.warning("Control channel for %s closed: %s", self._node_id, exc.code())
            except Exception as exc:
                logger.exception("Control channel for %s failed: %s", self._node_id, exc)

            if self._stop.is_set():
                return

            wait = min(
                self._reconnect_initial * (2**self._reconnect_count),
                self._reconnect_max,
            )
            self._reconnect_count += 1
            logger.info(
                "Reconnecting control channel for %s in %.1fs (attempt %d)",
                self._node_id,
                wait,
                self._reconnect_count,
            )
            self._stop.wait(wait)

    def _serve_one_session(self) -> None:
        """Open one stream, send Hello, then serve requests until it dies."""
        # Drain anything stale from a previous session.
        while not self._outbox.empty():
            try:
                self._outbox.get_nowait()
            except queue.Empty:
                break

        hello = WorkerControlMessage(
            hello=ControlChannelHello(
                version=make_version_header(),
                node_id=self._node_id,
            )
        )
        self._outbox.put(hello)

        request_iter = self._stub.OpenControlChannel(
            self._iter_outbox(),
            metadata=self._metadata,
        )
        logger.info("Control channel opened for %s", self._node_id)

        for hub_request in request_iter:
            if self._stop.is_set():
                return
            self._dispatch(hub_request)

    def _iter_outbox(self) -> Iterator[WorkerControlMessage]:
        while True:
            item = self._outbox.get()
            if item is None:
                # Sentinel — caller is shutting us down.
                return
            yield item

    # ----- dispatch -----

    def _dispatch(self, request: HubControlRequest) -> None:
        """Run the request on the executor; never block the reader."""
        self._executor.submit(self._handle, request)

    def _handle(self, request: HubControlRequest) -> None:
        tag = request.tag
        try:
            response = self._dispatch_to_handler(request)
        except Exception as exc:
            logger.exception("Handler for tag=%s failed: %s", tag, exc)
            response = HubControlResponse(
                tag=tag,
                error=Error(code=ErrorCode.ERROR_CODE_INTERNAL, message=str(exc)),
            )
        self._outbox.put(WorkerControlMessage(response=response))

    def _dispatch_to_handler(self, request: HubControlRequest) -> HubControlResponse:
        kind = request.WhichOneof("payload")
        # gRPC Servicer methods take ``(request, context)``; we don't have a
        # real context here, so pass a tiny stub that ignores ``del context``
        # and surfaces nothing else.
        ctx = _DummyContext()
        if kind == "get_sync_events":
            resp = self._compute_service.GetSyncEvents(request.get_sync_events, ctx)
            return HubControlResponse(tag=request.tag, get_sync_events=resp)
        if kind == "measure_p2p_links":
            resp = self._compute_service.MeasureP2PLinks(request.measure_p2p_links, ctx)
            return HubControlResponse(tag=request.tag, measure_p2p_links=resp)
        if kind == "get_diagnostics":
            resp = self._compute_service.GetDiagnostics(request.get_diagnostics, ctx)
            return HubControlResponse(tag=request.tag, get_diagnostics=resp)
        return HubControlResponse(
            tag=request.tag,
            error=Error(
                code=ErrorCode.ERROR_CODE_UNIMPLEMENTED,
                message=f"unsupported control request kind: {kind}",
            ),
        )


class _DummyContext:
    """Stand-in for ``grpc.ServicerContext`` for in-process dispatch.

    Worker handlers only ever call ``del context`` on the parameter, but if a
    future handler reaches for ``context.invocation_metadata()`` etc. this
    will raise loudly — which is the right behavior, not a silent default.
    """

    def is_active(self) -> bool:
        return True
