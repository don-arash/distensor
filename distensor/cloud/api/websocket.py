"""WebSocket endpoints for real-time updates.

Pub/sub is consumed via ``redis.asyncio`` so the FastAPI event loop is never
blocked. The synchronous ``RedisClient`` from ``distensor.cloud.cache`` is
used only for non-blocking helpers (URL lookup); all listen/get_message
calls go through the async client.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging

import redis.asyncio as aioredis
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from distensor.cloud.api.deps import get_config, get_redis
from distensor.cloud.cache.redis_client import RedisKeyPrefix

logger = logging.getLogger(__name__)

router = APIRouter()


class ConnectionManager:
    """Manages WebSocket connections for real-time updates."""

    def __init__(self) -> None:
        """Initialize the connection manager."""
        # run_id -> list of websockets
        self._connections: dict[str, list[WebSocket]] = {}
        self._lock = asyncio.Lock()

    async def connect(self, run_id: str, websocket: WebSocket) -> None:
        """Register a new WebSocket connection.

        Args:
            run_id: Run ID to subscribe to.
            websocket: WebSocket connection.
        """
        await websocket.accept()
        async with self._lock:
            if run_id not in self._connections:
                self._connections[run_id] = []
            self._connections[run_id].append(websocket)
        logger.debug(f"WebSocket connected for run {run_id}")

    async def disconnect(self, run_id: str, websocket: WebSocket) -> None:
        """Unregister a WebSocket connection.

        Args:
            run_id: Run ID.
            websocket: WebSocket connection.
        """
        async with self._lock:
            if run_id in self._connections:
                if websocket in self._connections[run_id]:
                    self._connections[run_id].remove(websocket)
                if not self._connections[run_id]:
                    del self._connections[run_id]
        logger.debug(f"WebSocket disconnected for run {run_id}")

    async def broadcast(self, run_id: str, message: dict) -> None:
        """Broadcast a message to all connections for a run.

        Args:
            run_id: Run ID.
            message: Message to send.
        """
        async with self._lock:
            connections = self._connections.get(run_id, []).copy()

        if not connections:
            return

        disconnected = []
        for websocket in connections:
            try:
                await websocket.send_json(message)
            except Exception:
                disconnected.append(websocket)

        # Clean up disconnected
        for ws in disconnected:
            await self.disconnect(run_id, ws)

    async def broadcast_all(self, message: dict) -> None:
        """Broadcast a message to all connections.

        Args:
            message: Message to send.
        """
        async with self._lock:
            all_connections = [
                (run_id, ws) for run_id, wss in self._connections.items() for ws in wss
            ]

        for run_id, websocket in all_connections:
            try:
                await websocket.send_json(message)
            except Exception:
                await self.disconnect(run_id, websocket)


# Global connection manager
manager = ConnectionManager()


@router.websocket("/runs/{run_id}")
async def run_updates(websocket: WebSocket, run_id: str) -> None:
    """WebSocket endpoint for run updates.

    Streams real-time updates for a specific run:
    - Status changes
    - Progress updates
    - Worker events

    Args:
        websocket: WebSocket connection.
        run_id: Run ID to subscribe to.
    """
    await manager.connect(run_id, websocket)

    redis = get_redis()
    pubsub_client: aioredis.Redis | None = None
    pubsub = None

    try:
        if redis:
            channel = f"{RedisKeyPrefix.RUN_EVENTS}{run_id}"
            pubsub_client = aioredis.from_url(get_config().redis_url, decode_responses=True)
            pubsub = pubsub_client.pubsub()
            await pubsub.subscribe(channel)

            async def listen_redis() -> None:
                """Listen to Redis pub/sub and forward to WebSocket."""
                try:
                    async for message in pubsub.listen():
                        if message.get("type") != "message":
                            continue
                        data = json.loads(message["data"])
                        await manager.broadcast(run_id, data)
                except asyncio.CancelledError:
                    raise
                except (aioredis.RedisError, ValueError) as e:
                    logger.warning(f"Redis listener error for run {run_id}: {e}")

            listener_task = asyncio.create_task(listen_redis())

            try:
                # Keep connection alive and handle incoming messages
                while True:
                    try:
                        # Wait for any client message (ping, commands, etc.)
                        data = await asyncio.wait_for(
                            websocket.receive_json(),
                            timeout=30.0,
                        )

                        # Handle ping/pong
                        if data.get("type") == "ping":
                            await websocket.send_json({"type": "pong"})

                    except asyncio.TimeoutError:
                        # Send keepalive
                        await websocket.send_json({"type": "keepalive"})

            finally:
                listener_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await listener_task
                await pubsub.unsubscribe(channel)
                await pubsub.aclose()
                await pubsub_client.aclose()
        else:
            # No Redis - just keep connection alive
            while True:
                try:
                    data = await asyncio.wait_for(
                        websocket.receive_json(),
                        timeout=30.0,
                    )
                    if data.get("type") == "ping":
                        await websocket.send_json({"type": "pong"})
                except asyncio.TimeoutError:
                    await websocket.send_json({"type": "keepalive"})

    except WebSocketDisconnect:
        logger.debug(f"WebSocket disconnected for run {run_id}")
    except Exception as e:
        logger.error(f"WebSocket error for run {run_id}: {e}")
    finally:
        await manager.disconnect(run_id, websocket)


@router.websocket("/workers/{node_id}")
async def worker_updates(websocket: WebSocket, node_id: str) -> None:
    """WebSocket endpoint for live worker updates.

    Subscribes to Redis pub/sub channel ``events:worker:{node_id}`` and
    forwards every published message (metrics snapshots, status changes)
    to the connected client. Mirrors the run_updates pattern.

    Args:
        websocket: WebSocket connection.
        node_id: Worker node ID.
    """
    await websocket.accept()
    redis = get_redis()
    pubsub_client: aioredis.Redis | None = None
    pubsub = None

    try:
        if redis:
            channel = f"{RedisKeyPrefix.WORKER_EVENTS}{node_id}"
            pubsub_client = aioredis.from_url(get_config().redis_url, decode_responses=True)
            pubsub = pubsub_client.pubsub()
            await pubsub.subscribe(channel)

            async def listen_redis() -> None:
                try:
                    async for message in pubsub.listen():
                        if message.get("type") != "message":
                            continue
                        data = json.loads(message["data"])
                        await websocket.send_json(data)
                except asyncio.CancelledError:
                    raise
                except (aioredis.RedisError, ValueError) as e:
                    logger.warning(f"Worker WS Redis listener error for {node_id}: {e}")

            listener_task = asyncio.create_task(listen_redis())

            try:
                while True:
                    try:
                        data = await asyncio.wait_for(
                            websocket.receive_json(),
                            timeout=30.0,
                        )
                        if data.get("type") == "ping":
                            await websocket.send_json({"type": "pong"})
                    except asyncio.TimeoutError:
                        await websocket.send_json({"type": "keepalive"})
            finally:
                listener_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await listener_task
                await pubsub.unsubscribe(channel)
                await pubsub.aclose()
                await pubsub_client.aclose()
        else:
            while True:
                try:
                    data = await asyncio.wait_for(
                        websocket.receive_json(),
                        timeout=30.0,
                    )
                    if data.get("type") == "ping":
                        await websocket.send_json({"type": "pong"})
                except asyncio.TimeoutError:
                    await websocket.send_json({"type": "keepalive"})

    except WebSocketDisconnect:
        logger.debug(f"WebSocket disconnected for worker {node_id}")
    except Exception as e:
        logger.error(f"WebSocket error for worker {node_id}: {e}")


async def broadcast_run_event(run_id: str, event: dict) -> None:
    """Broadcast a run event to connected clients.

    This is called by services when events occur.

    Args:
        run_id: Run ID.
        event: Event data.
    """
    await manager.broadcast(run_id, event)


def get_connection_manager() -> ConnectionManager:
    """Get the global connection manager."""
    return manager
