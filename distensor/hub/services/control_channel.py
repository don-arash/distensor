"""Hub-side router for the worker-initiated reverse control tunnel (ADR-0006).

Workers behind NAT/CGNAT/container bridges have no inbound reachability from
the hub, so any hub-initiated call must travel down a long-lived bidirectional
stream the worker itself opens. ``ControlChannelRouter`` owns the
``worker_id → open_stream`` map, multiplexes hub→worker requests onto each
worker's stream, and demultiplexes responses back to per-call futures keyed by
correlation tag.

Concurrency model:

- ``OpenControlChannel`` registers a worker by stashing a downstream queue
  (the writer pulls from this queue and yields onto the gRPC stream) and a
  pending-response table (the reader pushes responses into futures here).
- Hub-side callers (``SyncServiceImpl.GetSyncEvents``, etc.) create a future,
  enqueue a tagged ``HubControlRequest`` for the target worker, and block on
  the future with a timeout.
- When a worker disconnects, all in-flight futures for that worker are
  cancelled with ``ControlChannelClosed`` so callers don't hang.
"""

from __future__ import annotations

import logging
import queue
import threading
import uuid
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

from distensor.proto import (
    Error,
    ErrorCode,
    GetSyncEventsRequest,
    GetSyncEventsResponse,
    HubControlRequest,
    HubControlResponse,
    MeasureP2PLinksRequest,
    MeasureP2PLinksResponse,
    WorkerControlMessage,
    WorkerDiagnosticsRequest,
    WorkerDiagnosticsResponse,
)

logger = logging.getLogger(__name__)

# Sentinel pushed to the per-worker queue to break the writer loop on
# unregistration / shutdown.
_SHUTDOWN = object()


class ControlChannelError(Exception):
    """Raised when a hub→worker call over the reverse tunnel fails."""


class ControlChannelClosed(ControlChannelError):
    """Raised when the worker's stream closes before the response arrives."""


class WorkerNotConnected(ControlChannelError):
    """Raised when no open control stream exists for the requested worker."""


class _WorkerStream:
    """Per-worker state: outbound queue, pending response futures."""

    def __init__(self, node_id: str, provider_id: str | None) -> None:
        self.node_id = node_id
        self.provider_id = provider_id
        self.outbox: queue.Queue = queue.Queue()
        self._pending: dict[str, Future] = {}
        self._lock = threading.Lock()
        self._closed = False

    def attach(self, tag: str, future: Future) -> None:
        with self._lock:
            if self._closed:
                future.set_exception(ControlChannelClosed(f"stream closed for {self.node_id}"))
                return
            self._pending[tag] = future

    def complete(self, tag: str, response: HubControlResponse) -> None:
        with self._lock:
            future = self._pending.pop(tag, None)
        if future is None:
            logger.debug(f"Dropping response with unknown tag {tag} for {self.node_id}")
            return
        if future.done():
            return
        if response.HasField("error") and response.error.code != ErrorCode.ERROR_CODE_UNSPECIFIED:
            future.set_exception(ControlChannelError(response.error.message))
        else:
            future.set_result(response)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = list(self._pending.items())
            self._pending.clear()
        for _tag, fut in pending:
            if not fut.done():
                fut.set_exception(ControlChannelClosed(f"stream closed for {self.node_id}"))
        self.outbox.put(_SHUTDOWN)

    @property
    def closed(self) -> bool:
        return self._closed


class ControlChannelRouter:
    """Owns the worker_id → reverse-tunnel stream map.

    Methods on this class are safe to call from any thread.
    """

    def __init__(self, default_timeout_seconds: float = 30.0) -> None:
        self._streams: dict[str, _WorkerStream] = {}
        self._lock = threading.Lock()
        self._default_timeout = default_timeout_seconds

    # ----- registration (called from MeshServiceImpl.OpenControlChannel) -----

    def register(self, node_id: str, provider_id: str | None) -> _WorkerStream:
        """Open a stream slot for ``node_id``.

        If a previous stream is still registered (e.g. the worker reconnected
        before the hub noticed the old stream died), the old slot is closed
        and replaced. Last-writer-wins is the right policy here: the freshly
        authenticated stream is always the canonical one.
        """
        with self._lock:
            old = self._streams.pop(node_id, None)
            stream = _WorkerStream(node_id, provider_id)
            self._streams[node_id] = stream
        if old is not None:
            logger.info(f"Replacing stale control stream for {node_id}")
            old.close()
        return stream

    def unregister(self, node_id: str, stream: _WorkerStream) -> None:
        """Remove ``stream`` from the map if it's still the active one for ``node_id``."""
        with self._lock:
            current = self._streams.get(node_id)
            if current is stream:
                self._streams.pop(node_id, None)
        stream.close()

    def is_connected(self, node_id: str) -> bool:
        with self._lock:
            stream = self._streams.get(node_id)
        return stream is not None and not stream.closed

    def connected_workers(self) -> list[str]:
        with self._lock:
            return [nid for nid, s in self._streams.items() if not s.closed]

    def close_all(self) -> None:
        with self._lock:
            streams = list(self._streams.values())
            self._streams.clear()
        for s in streams:
            s.close()

    # ----- hub-side callers -----

    def call(
        self,
        node_id: str,
        request: HubControlRequest,
        timeout_seconds: float | None = None,
    ) -> HubControlResponse:
        """Send ``request`` to ``node_id`` and wait for the matching response.

        Raises:
            WorkerNotConnected: no open control stream exists for ``node_id``.
            ControlChannelClosed: the stream closed before the response arrived.
            ControlChannelError: the worker returned an error envelope.
            TimeoutError: no response within ``timeout_seconds``.
        """
        with self._lock:
            stream = self._streams.get(node_id)
        if stream is None or stream.closed:
            raise WorkerNotConnected(f"no open control stream for {node_id}")

        if not request.tag:
            request.tag = uuid.uuid4().hex

        future: Future = Future()
        stream.attach(request.tag, future)
        stream.outbox.put(request)

        try:
            return future.result(timeout=timeout_seconds or self._default_timeout)
        except (FuturesTimeoutError, TimeoutError):
            # ``Future.result`` raises ``concurrent.futures.TimeoutError``,
            # which is only aliased to the builtin in Python 3.11+; catch
            # both so the cleanup runs on 3.10. Without this the pending
            # entry leaks and a late reply can resolve an abandoned caller
            # with the wrong reply.
            with stream._lock:
                stream._pending.pop(request.tag, None)
            raise

    # ----- typed helpers (the call sites we replace today) -----

    def get_sync_events(
        self,
        node_id: str,
        inner: GetSyncEventsRequest,
        timeout_seconds: float | None = None,
    ) -> GetSyncEventsResponse:
        env = HubControlRequest(get_sync_events=inner)
        resp = self.call(node_id, env, timeout_seconds=timeout_seconds)
        if not resp.HasField("get_sync_events"):
            raise ControlChannelError(
                f"worker {node_id} returned wrong response kind for GetSyncEvents"
            )
        return resp.get_sync_events

    def measure_p2p_links(
        self,
        node_id: str,
        inner: MeasureP2PLinksRequest,
        timeout_seconds: float | None = None,
    ) -> MeasureP2PLinksResponse:
        env = HubControlRequest(measure_p2p_links=inner)
        resp = self.call(node_id, env, timeout_seconds=timeout_seconds)
        if not resp.HasField("measure_p2p_links"):
            raise ControlChannelError(
                f"worker {node_id} returned wrong response kind for MeasureP2PLinks"
            )
        return resp.measure_p2p_links

    def get_diagnostics(
        self,
        node_id: str,
        inner: WorkerDiagnosticsRequest,
        timeout_seconds: float | None = None,
    ) -> WorkerDiagnosticsResponse:
        env = HubControlRequest(get_diagnostics=inner)
        resp = self.call(node_id, env, timeout_seconds=timeout_seconds)
        if not resp.HasField("get_diagnostics"):
            raise ControlChannelError(
                f"worker {node_id} returned wrong response kind for GetDiagnostics"
            )
        return resp.get_diagnostics


def writer_iterator(stream: _WorkerStream) -> Iterator[HubControlRequest]:
    """Yield requests off ``stream.outbox`` until the shutdown sentinel."""
    while True:
        item = stream.outbox.get()
        if item is _SHUTDOWN:
            return
        assert isinstance(item, HubControlRequest)
        yield item


def reader_loop(
    stream: _WorkerStream,
    request_iterator: Iterator[WorkerControlMessage],
) -> None:
    """Drain worker→hub messages and dispatch responses onto pending futures.

    Returns when the iterator is exhausted (the worker closed its half) or
    raises an error (treated as disconnect).
    """
    for msg in request_iterator:
        if msg.HasField("response"):
            stream.complete(msg.response.tag, msg.response)
        elif msg.HasField("hello"):
            # A second Hello on the same stream is a protocol violation; we
            # tolerate it (idempotent) but log so it shows up in dev.
            logger.debug(f"Ignoring duplicate Hello from {stream.node_id}")
        else:
            logger.debug(f"Ignoring unknown WorkerControlMessage from {stream.node_id}")


def make_error_response(tag: str, code: ErrorCode, message: str) -> HubControlResponse:
    """Helper for worker-side dispatchers to build an error envelope."""
    return HubControlResponse(tag=tag, error=Error(code=code, message=message))
