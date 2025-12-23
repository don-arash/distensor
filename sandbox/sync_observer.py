"""SyncObserver - Observability for sync operations.

Provides logging, metrics, and visualization for sync events.

Accepts both proto SyncEvent and domain SyncEvent for backward compatibility.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from distensor.comm import SyncEvent, SyncEventType, sync_event_from_proto

if TYPE_CHECKING:
    from distensor.proto import sync_pb2

logger = logging.getLogger(__name__)


class EventCategory(Enum):
    """Category of sync events for grouping."""

    TP_SYNC = "tp_sync"
    PP_TRANSFER = "pp_transfer"
    DP_SYNC = "dp_sync"


@dataclass
class SyncMetrics:
    """Aggregated metrics for sync operations."""

    total_events: int = 0
    total_bytes_transferred: int = 0
    total_duration_ms: float = 0.0
    events_by_type: dict[str, int] = field(default_factory=dict)
    bytes_by_type: dict[str, int] = field(default_factory=dict)
    duration_by_type: dict[str, float] = field(default_factory=dict)
    avg_latency_by_type: dict[str, float] = field(default_factory=dict)
    max_latency_by_type: dict[str, float] = field(default_factory=dict)
    min_latency_by_type: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class WorkerPos:
    """4D position of a worker."""

    worker_id: str
    dp_rank: int
    tp_rank: int
    pp_stage: int

    def __str__(self) -> str:
        return f"{self.worker_id}(dp={self.dp_rank},tp={self.tp_rank},pp={self.pp_stage})"

    def short(self) -> str:
        """Short form: dp.tp.pp"""
        return f"[{self.dp_rank}.{self.tp_rank}.{self.pp_stage}]"


@dataclass
class SyncEventRecord:
    """Processed sync event record."""

    timestamp: float
    event_type: str
    category: str
    worker_id: str
    tensor_size_bytes: int
    duration_ms: float
    participants: list[str]
    sync_id: str
    phase: str
    micro_batch_id: int
    # Source/target info
    source_worker: str | None = None
    target_worker: str | None = None
    source_position: WorkerPos | None = None
    target_position: WorkerPos | None = None
    operation_desc: str = ""

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        d = asdict(self)
        # Convert WorkerPos to dict
        if self.source_position:
            d["source_position"] = asdict(self.source_position)
        if self.target_position:
            d["target_position"] = asdict(self.target_position)
        return d

    def flow_str(self) -> str:
        """Human-readable flow description."""
        if self.operation_desc:
            return self.operation_desc

        if self.source_position and self.target_position:
            return f"{self.source_position.short()} → {self.target_position.short()}"
        elif self.source_position:
            return f"{self.source_position.short()} → ..."
        elif self.participants:
            return (
                f"[{', '.join(self.participants[:3])}{'...' if len(self.participants) > 3 else ''}]"
            )
        return self.worker_id


def categorize_event(event_type: SyncEventType) -> EventCategory:
    """Categorize a sync event type."""
    if event_type == SyncEventType.TP_ALLREDUCE:
        return EventCategory.TP_SYNC
    elif event_type in (
        SyncEventType.PP_SEND,
        SyncEventType.PP_RECV,
    ):
        return EventCategory.PP_TRANSFER
    elif event_type == SyncEventType.DP_ALLREDUCE:
        return EventCategory.DP_SYNC
    else:
        return EventCategory.TP_SYNC  # Default


class SyncObserver:
    """Observer for sync events with metrics aggregation.

    Collects sync events and provides:
    - Real-time logging
    - Metrics aggregation
    - Event filtering
    - JSON export
    """

    def __init__(self, max_events: int = 10000, log_level: int = logging.INFO) -> None:
        """Initialize observer.

        Args:
            max_events: Maximum events to keep in memory
            log_level: Logging level for sync events
        """
        self._max_events = max_events
        self._log_level = log_level
        self._lock = threading.Lock()
        self._events: list[SyncEventRecord] = []
        self._metrics = SyncMetrics()
        self._latencies: dict[str, list[float]] = defaultdict(list)
        self._start_time = time.time()

    def observe(self, event: SyncEvent | sync_pb2.SyncEvent | Any) -> None:
        """Observe a sync event.

        Accepts both domain SyncEvent and proto SyncEvent for backward compatibility.

        Args:
            event: Sync event (domain or proto)
        """
        # Convert proto to domain if needed (proto has HasField method, dataclass doesn't)
        if hasattr(event, "HasField"):
            event = sync_event_from_proto(event)

        record = self._process_event(event)
        self._record_event(record)
        self._update_metrics(record)
        self._log_event(record)

    def observe_batch(self, events: list[SyncEvent | sync_pb2.SyncEvent | Any]) -> None:
        """Observe multiple events.

        Args:
            events: List of sync events (domain or proto)
        """
        for event in events:
            self.observe(event)

    def _process_event(self, event: SyncEvent) -> SyncEventRecord:
        """Process a domain SyncEvent into a record."""
        # Domain SyncEvent has datetime timestamp and float duration_ms
        timestamp = event.timestamp.timestamp()
        duration_ms = event.duration_ms

        # Get string representation of event type and phase
        event_type_str = f"SYNC_EVENT_TYPE_{event.event_type.value.upper()}"
        category = categorize_event(event.event_type).value
        phase_str = f"SYNC_PHASE_{event.phase.value.upper()}"

        # Extract source/target positions from domain WorkerPosition
        source_pos = None
        target_pos = None
        if event.source_position:
            sp = event.source_position
            source_pos = WorkerPos(sp.worker_id, sp.dp_rank, sp.tp_rank, sp.pp_stage)
        if event.target_position:
            tp = event.target_position
            target_pos = WorkerPos(tp.worker_id, tp.dp_rank, tp.tp_rank, tp.pp_stage)

        return SyncEventRecord(
            timestamp=timestamp,
            event_type=event_type_str,
            category=category,
            worker_id=event.worker_id,
            tensor_size_bytes=event.tensor_size_bytes,
            duration_ms=duration_ms,
            participants=event.participants,
            sync_id=event.sync_id,
            phase=phase_str,
            micro_batch_id=event.micro_batch_id,
            source_worker=event.source_worker,
            target_worker=event.target_worker,
            source_position=source_pos,
            target_position=target_pos,
            operation_desc=event.operation_desc or "",
        )

    def _record_event(self, record: SyncEventRecord) -> None:
        """Store event record."""
        with self._lock:
            self._events.append(record)
            if len(self._events) > self._max_events:
                self._events = self._events[-self._max_events :]

    def _update_metrics(self, record: SyncEventRecord) -> None:
        """Update aggregated metrics."""
        event_type = record.event_type

        with self._lock:
            self._metrics.total_events += 1
            self._metrics.total_bytes_transferred += record.tensor_size_bytes
            self._metrics.total_duration_ms += record.duration_ms

            # By type
            self._metrics.events_by_type[event_type] = (
                self._metrics.events_by_type.get(event_type, 0) + 1
            )
            self._metrics.bytes_by_type[event_type] = (
                self._metrics.bytes_by_type.get(event_type, 0) + record.tensor_size_bytes
            )
            self._metrics.duration_by_type[event_type] = (
                self._metrics.duration_by_type.get(event_type, 0.0) + record.duration_ms
            )

            # Latency tracking
            self._latencies[event_type].append(record.duration_ms)

            # Update latency stats
            latencies = self._latencies[event_type]
            self._metrics.avg_latency_by_type[event_type] = sum(latencies) / len(latencies)
            self._metrics.max_latency_by_type[event_type] = max(latencies)
            self._metrics.min_latency_by_type[event_type] = min(latencies)

    def _log_event(self, record: SyncEventRecord) -> None:
        """Log event to standard logger."""
        flow = record.flow_str()
        op_name = self._friendly_op_name(record.event_type)
        phase_icon = (
            "→" if "FORWARD" in record.phase else "←" if "BACKWARD" in record.phase else "↔"
        )

        logger.log(
            self._log_level,
            f"{phase_icon} [{record.category.upper()}] {op_name}: {flow} "
            f"| {record.tensor_size_bytes}B | {record.duration_ms:.2f}ms "
            f"| mb={record.micro_batch_id}",
        )

    def _friendly_op_name(self, event_type: str) -> str:
        """Convert event type to friendly name."""
        names = {
            "SYNC_EVENT_TYPE_TP_ALLREDUCE": "TP AllReduce",
            "SYNC_EVENT_TYPE_PP_SEND": "PP Send",
            "SYNC_EVENT_TYPE_PP_RECV": "PP Recv",
            "SYNC_EVENT_TYPE_DP_ALLREDUCE": "DP AllReduce",
        }
        return names.get(event_type, event_type)

    def get_events(
        self,
        category: EventCategory | None = None,
        worker_id: str | None = None,
        phase: str | None = None,
        limit: int | None = None,
    ) -> list[SyncEventRecord]:
        """Get filtered events.

        Args:
            category: Filter by category
            worker_id: Filter by worker
            phase: Filter by phase (FORWARD/BACKWARD)
            limit: Maximum events to return

        Returns:
            List of matching events
        """
        with self._lock:
            events = list(self._events)

        if category:
            events = [e for e in events if e.category == category.value]
        if worker_id:
            events = [e for e in events if e.worker_id == worker_id]
        if phase:
            events = [e for e in events if e.phase == phase]

        if limit:
            events = events[-limit:]

        return events

    def get_metrics(self) -> SyncMetrics:
        """Get aggregated metrics."""
        with self._lock:
            return SyncMetrics(
                total_events=self._metrics.total_events,
                total_bytes_transferred=self._metrics.total_bytes_transferred,
                total_duration_ms=self._metrics.total_duration_ms,
                events_by_type=dict(self._metrics.events_by_type),
                bytes_by_type=dict(self._metrics.bytes_by_type),
                duration_by_type=dict(self._metrics.duration_by_type),
                avg_latency_by_type=dict(self._metrics.avg_latency_by_type),
                max_latency_by_type=dict(self._metrics.max_latency_by_type),
                min_latency_by_type=dict(self._metrics.min_latency_by_type),
            )

    def get_summary(self) -> dict:
        """Get a summary of observed events.

        Returns:
            Summary dictionary
        """
        metrics = self.get_metrics()
        elapsed = time.time() - self._start_time

        summary = {
            "elapsed_seconds": elapsed,
            "total_events": metrics.total_events,
            "events_per_second": metrics.total_events / elapsed if elapsed > 0 else 0,
            "total_bytes": metrics.total_bytes_transferred,
            "throughput_mbps": (
                metrics.total_bytes_transferred * 8 / (elapsed * 1e6) if elapsed > 0 else 0
            ),
            "breakdown": {
                "tp_sync": {
                    "count": metrics.events_by_type.get("SYNC_EVENT_TYPE_TP_ALLREDUCE", 0),
                    "bytes": metrics.bytes_by_type.get("SYNC_EVENT_TYPE_TP_ALLREDUCE", 0),
                    "avg_latency_ms": metrics.avg_latency_by_type.get(
                        "SYNC_EVENT_TYPE_TP_ALLREDUCE", 0
                    ),
                },
                "pp_send": {
                    "count": metrics.events_by_type.get("SYNC_EVENT_TYPE_PP_SEND", 0),
                    "bytes": metrics.bytes_by_type.get("SYNC_EVENT_TYPE_PP_SEND", 0),
                    "avg_latency_ms": metrics.avg_latency_by_type.get("SYNC_EVENT_TYPE_PP_SEND", 0),
                },
                "pp_recv": {
                    "count": metrics.events_by_type.get("SYNC_EVENT_TYPE_PP_RECV", 0),
                    "bytes": metrics.bytes_by_type.get("SYNC_EVENT_TYPE_PP_RECV", 0),
                    "avg_latency_ms": metrics.avg_latency_by_type.get("SYNC_EVENT_TYPE_PP_RECV", 0),
                },
                "dp_sync": {
                    "count": metrics.events_by_type.get("SYNC_EVENT_TYPE_DP_ALLREDUCE", 0),
                    "bytes": metrics.bytes_by_type.get("SYNC_EVENT_TYPE_DP_ALLREDUCE", 0),
                    "avg_latency_ms": metrics.avg_latency_by_type.get(
                        "SYNC_EVENT_TYPE_DP_ALLREDUCE", 0
                    ),
                },
            },
        }
        return summary

    def export_json(self, filepath: str | None = None) -> str:
        """Export events to JSON.

        Args:
            filepath: Optional file path to write to

        Returns:
            JSON string
        """
        data = {
            "summary": self.get_summary(),
            "metrics": self.get_metrics().to_dict(),
            "events": [e.to_dict() for e in self.get_events()],
        }
        json_str = json.dumps(data, indent=2)

        if filepath:
            from pathlib import Path

            Path(filepath).write_text(json_str)

        return json_str

    def reset(self) -> None:
        """Reset all state."""
        with self._lock:
            self._events.clear()
            self._metrics = SyncMetrics()
            self._latencies.clear()
            self._start_time = time.time()

    def print_summary(self) -> None:
        """Print a formatted summary to stdout."""
        summary = self.get_summary()

        print("\n" + "=" * 70)
        print("SYNC OBSERVER SUMMARY")
        print("=" * 70)
        print(f"Elapsed: {summary['elapsed_seconds']:.2f}s")
        print(f"Total Events: {summary['total_events']}")
        print(f"Events/sec: {summary['events_per_second']:.2f}")
        print(f"Total Bytes: {summary['total_bytes']:,}")
        print(f"Throughput: {summary['throughput_mbps']:.2f} Mbps")
        print("-" * 70)
        print("BREAKDOWN BY TYPE:")
        for sync_type, data in summary["breakdown"].items():
            if data["count"] > 0:
                print(
                    f"  {sync_type}: {data['count']} events, "
                    f"{data['bytes']:,} bytes, "
                    f"avg {data['avg_latency_ms']:.2f}ms"
                )
        print("=" * 70 + "\n")

    def print_timeline(self, limit: int = 50) -> None:
        """Print a visual timeline of sync operations.

        Args:
            limit: Maximum events to show
        """
        events = self.get_events(limit=limit)
        if not events:
            print("No events recorded.")
            return

        print("\n" + "=" * 80)
        print("SYNC OPERATION TIMELINE")
        print("=" * 80)
        print(f"{'TIME':>10} │ {'OP':^15} │ {'FLOW':^25} │ {'SIZE':>10} │ {'DUR':>8}")
        print("-" * 80)

        base_time = events[0].timestamp if events else 0

        for e in events:
            rel_time = e.timestamp - base_time
            op_name = self._friendly_op_name(e.event_type)
            flow = e.flow_str()
            size = self._format_bytes(e.tensor_size_bytes)
            dur = f"{e.duration_ms:.1f}ms"

            # Phase indicator
            if "FORWARD" in e.phase:
                phase = "→"
            elif "BACKWARD" in e.phase:
                phase = "←"
            else:
                phase = "↔"

            print(f"{rel_time:>9.3f}s │ {phase} {op_name:<13} │ {flow:<25} │ {size:>10} │ {dur:>8}")

        print("=" * 80 + "\n")

    def print_dataflow(self) -> None:
        """Print a visual representation of the dataflow.

        Shows which operations happened between which workers.
        """
        events = self.get_events()
        if not events:
            print("No events recorded.")
            return

        # Group by phase
        forward_events = [e for e in events if "FORWARD" in e.phase]
        backward_events = [e for e in events if "BACKWARD" in e.phase]

        print("\n" + "=" * 80)
        print("DATAFLOW VISUALIZATION")
        print("=" * 80)

        if forward_events:
            print("\n▶ FORWARD PASS:")
            self._print_phase_flow(forward_events)

        if backward_events:
            print("\n◀ BACKWARD PASS:")
            self._print_phase_flow(backward_events)

        # DP sync (neither forward nor backward)
        dp_events = [e for e in events if "DP_ALLREDUCE" in e.event_type]
        if dp_events:
            print("\n↔ DP GRADIENT SYNC:")
            self._print_phase_flow(dp_events)

        print("=" * 80 + "\n")

    def _print_phase_flow(self, events: list[SyncEventRecord]) -> None:
        """Print flow for a specific phase."""
        # Group by operation type
        by_type: dict[str, list[SyncEventRecord]] = defaultdict(list)
        for e in events:
            by_type[e.event_type].append(e)

        for op_type, op_events in by_type.items():
            op_name = self._friendly_op_name(op_type)
            print(f"  {op_name}:")

            for e in op_events:
                flow = e.flow_str()
                size = self._format_bytes(e.tensor_size_bytes)
                print(f"    {flow:30} {size:>10} ({e.duration_ms:.1f}ms)")

    def _format_bytes(self, size: int) -> str:
        """Format byte size to human readable."""
        if size < 1024:
            return f"{size}B"
        elif size < 1024 * 1024:
            return f"{size / 1024:.1f}KB"
        elif size < 1024 * 1024 * 1024:
            return f"{size / (1024 * 1024):.1f}MB"
        else:
            return f"{size / (1024 * 1024 * 1024):.1f}GB"

    def print_worker_view(self, worker_id: str) -> None:
        """Print all operations involving a specific worker.

        Args:
            worker_id: Worker to show events for
        """
        events = self.get_events(worker_id=worker_id)
        if not events:
            print(f"No events for worker {worker_id}")
            return

        print(f"\n{'=' * 70}")
        print(f"WORKER VIEW: {worker_id}")
        print(f"{'=' * 70}")

        # Get position if available
        for e in events:
            if e.source_position and e.source_position.worker_id == worker_id:
                print(f"Position: {e.source_position}")
                break
            if e.target_position and e.target_position.worker_id == worker_id:
                print(f"Position: {e.target_position}")
                break

        print(f"\n{'OP':<20} {'DIRECTION':<30} {'SIZE':>10} {'DUR':>10}")
        print("-" * 70)

        for e in events:
            op = self._friendly_op_name(e.event_type)
            direction = e.flow_str()
            size = self._format_bytes(e.tensor_size_bytes)
            dur = f"{e.duration_ms:.1f}ms"
            print(f"{op:<20} {direction:<30} {size:>10} {dur:>10}")

        print("=" * 70 + "\n")
