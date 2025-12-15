#!/usr/bin/env python
"""Demo script showing SyncObserver output for 4D parallelism operations.

Run with: make sandbox-sync-demo
"""

from __future__ import annotations

import time

from distensor.proto import (
    Duration,
    SyncEvent,
    SyncEventType,
    SyncPhase,
    Timestamp,
    VersionHeader,
)
from sandbox.sync_observer import SyncObserver


def create_event(
    worker: str,
    event_type: SyncEventType,
    phase: SyncPhase,
    size: int,
    duration_ms: float,
    participants: list[str],
    desc: str,
    offset: int,
) -> SyncEvent:
    """Create a SyncEvent for demo."""
    now = int(time.time())
    return SyncEvent(
        version=VersionHeader(protocol_version=65536),
        timestamp=Timestamp(seconds=now + offset, nanos=int((offset * 0.1) * 1e9)),
        event_type=event_type,
        worker_id=worker,
        tensor_size_bytes=size,
        duration=Duration(seconds=0, nanos=int(duration_ms * 1e6)),
        participants=participants,
        sync_id=f"sync_{offset}",
        phase=phase,
        micro_batch_id=0,
        operation_desc=desc,
    )


def main() -> None:
    """Run the demo."""
    print("\n" + "=" * 80)
    print("  SYNC OBSERVER DEMO - 4D Parallelism (2x2x2 = 8 workers)")
    print("  Position notation: [dp.tp.pp]")
    print("=" * 80)

    observer = SyncObserver()

    # Simulate a complete training iteration
    events_data = [
        # === FORWARD PASS ===
        # Stage 0 workers compute, then PP transfer to Stage 1
        (
            "worker_0",
            SyncEventType.SYNC_EVENT_TYPE_PP_SEND,
            SyncPhase.SYNC_PHASE_FORWARD,
            1024,
            1.2,
            ["worker_0", "worker_2"],
            "PP: Stage 0 [0.0.0] → Stage 1 [0.0.1]",
        ),
        (
            "worker_1",
            SyncEventType.SYNC_EVENT_TYPE_PP_SEND,
            SyncPhase.SYNC_PHASE_FORWARD,
            1024,
            1.3,
            ["worker_1", "worker_3"],
            "PP: Stage 0 [0.1.0] → Stage 1 [0.1.1]",
        ),
        (
            "worker_4",
            SyncEventType.SYNC_EVENT_TYPE_PP_SEND,
            SyncPhase.SYNC_PHASE_FORWARD,
            1024,
            1.4,
            ["worker_4", "worker_6"],
            "PP: Stage 0 [1.0.0] → Stage 1 [1.0.1]",
        ),
        (
            "worker_5",
            SyncEventType.SYNC_EVENT_TYPE_PP_SEND,
            SyncPhase.SYNC_PHASE_FORWARD,
            1024,
            1.2,
            ["worker_5", "worker_7"],
            "PP: Stage 0 [1.1.0] → Stage 1 [1.1.1]",
        ),
        # TP AllReduce at Stage 1 (within each DP replica)
        (
            "worker_2",
            SyncEventType.SYNC_EVENT_TYPE_TP_ALLREDUCE,
            SyncPhase.SYNC_PHASE_FORWARD,
            2048,
            0.8,
            ["worker_2", "worker_3"],
            "TP AllReduce: [0.*.1] (dp=0, pp=1)",
        ),
        (
            "worker_6",
            SyncEventType.SYNC_EVENT_TYPE_TP_ALLREDUCE,
            SyncPhase.SYNC_PHASE_FORWARD,
            2048,
            0.9,
            ["worker_6", "worker_7"],
            "TP AllReduce: [1.*.1] (dp=1, pp=1)",
        ),
        # === BACKWARD PASS ===
        # TP AllReduce at Stage 1 for gradients
        (
            "worker_2",
            SyncEventType.SYNC_EVENT_TYPE_TP_ALLREDUCE,
            SyncPhase.SYNC_PHASE_BACKWARD,
            2048,
            0.85,
            ["worker_2", "worker_3"],
            "TP AllReduce: [0.*.1] (dp=0, pp=1)",
        ),
        (
            "worker_6",
            SyncEventType.SYNC_EVENT_TYPE_TP_ALLREDUCE,
            SyncPhase.SYNC_PHASE_BACKWARD,
            2048,
            0.88,
            ["worker_6", "worker_7"],
            "TP AllReduce: [1.*.1] (dp=1, pp=1)",
        ),
        # Stage 1 sends gradients back to Stage 0
        (
            "worker_2",
            SyncEventType.SYNC_EVENT_TYPE_PP_SEND,
            SyncPhase.SYNC_PHASE_BACKWARD,
            1024,
            1.1,
            ["worker_2", "worker_0"],
            "PP: Stage 1 [0.0.1] → Stage 0 [0.0.0]",
        ),
        (
            "worker_3",
            SyncEventType.SYNC_EVENT_TYPE_PP_SEND,
            SyncPhase.SYNC_PHASE_BACKWARD,
            1024,
            1.2,
            ["worker_3", "worker_1"],
            "PP: Stage 1 [0.1.1] → Stage 0 [0.1.0]",
        ),
        (
            "worker_6",
            SyncEventType.SYNC_EVENT_TYPE_PP_SEND,
            SyncPhase.SYNC_PHASE_BACKWARD,
            1024,
            1.15,
            ["worker_6", "worker_4"],
            "PP: Stage 1 [1.0.1] → Stage 0 [1.0.0]",
        ),
        (
            "worker_7",
            SyncEventType.SYNC_EVENT_TYPE_PP_SEND,
            SyncPhase.SYNC_PHASE_BACKWARD,
            1024,
            1.18,
            ["worker_7", "worker_5"],
            "PP: Stage 1 [1.1.1] → Stage 0 [1.1.0]",
        ),
        # TP AllReduce at Stage 0 for gradients
        (
            "worker_0",
            SyncEventType.SYNC_EVENT_TYPE_TP_ALLREDUCE,
            SyncPhase.SYNC_PHASE_BACKWARD,
            2048,
            0.9,
            ["worker_0", "worker_1"],
            "TP AllReduce: [0.*.0] (dp=0, pp=0)",
        ),
        (
            "worker_4",
            SyncEventType.SYNC_EVENT_TYPE_TP_ALLREDUCE,
            SyncPhase.SYNC_PHASE_BACKWARD,
            2048,
            0.92,
            ["worker_4", "worker_5"],
            "TP AllReduce: [1.*.0] (dp=1, pp=0)",
        ),
        # === DP GRADIENT SYNC ===
        # AllReduce across DP replicas (once per optimizer step)
        (
            "worker_0",
            SyncEventType.SYNC_EVENT_TYPE_DP_ALLREDUCE,
            SyncPhase.SYNC_PHASE_UNSPECIFIED,
            4096,
            2.3,
            ["worker_0", "worker_4"],
            "DP AllReduce: [*.0.0] (tp=0, pp=0)",
        ),
        (
            "worker_1",
            SyncEventType.SYNC_EVENT_TYPE_DP_ALLREDUCE,
            SyncPhase.SYNC_PHASE_UNSPECIFIED,
            4096,
            2.4,
            ["worker_1", "worker_5"],
            "DP AllReduce: [*.1.0] (tp=1, pp=0)",
        ),
        (
            "worker_2",
            SyncEventType.SYNC_EVENT_TYPE_DP_ALLREDUCE,
            SyncPhase.SYNC_PHASE_UNSPECIFIED,
            4096,
            2.35,
            ["worker_2", "worker_6"],
            "DP AllReduce: [*.0.1] (tp=0, pp=1)",
        ),
        (
            "worker_3",
            SyncEventType.SYNC_EVENT_TYPE_DP_ALLREDUCE,
            SyncPhase.SYNC_PHASE_UNSPECIFIED,
            4096,
            2.38,
            ["worker_3", "worker_7"],
            "DP AllReduce: [*.1.1] (tp=1, pp=1)",
        ),
    ]

    # Create and observe events
    for i, (worker, etype, phase, size, dur_ms, parts, desc) in enumerate(events_data):
        event = create_event(worker, etype, phase, size, dur_ms, parts, desc, i)
        observer.observe(event)

    # Display all visualizations
    observer.print_summary()
    observer.print_timeline()
    observer.print_dataflow()

    # Show worker-specific view
    print("\n" + "=" * 80)
    print("  WORKER-SPECIFIC VIEW")
    print("=" * 80)
    observer.print_worker_view("worker_0")


if __name__ == "__main__":
    main()

