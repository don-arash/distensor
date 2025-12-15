"""Integration tests for 4D sync operations in sandbox.

These tests require the sync sandbox to be running:
    docker compose -f sandbox/docker-compose.sync.yml up -d

Run with:
    SKIP_DOCKER_TESTS=0 python -m unittest tests.sandbox.test_sync_integration -v
"""

from __future__ import annotations

import os
import time
import unittest

from absl.testing import absltest

SKIP_DOCKER = os.environ.get("SKIP_DOCKER_TESTS", "1") == "1"


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled (set SKIP_DOCKER_TESTS=0 to enable)")
class TopologyAssignmentTest(absltest.TestCase):
    """Test topology assignment through SyncService."""

    @classmethod
    def setUpClass(cls) -> None:
        """Start sync sandbox."""
        from sandbox.sync_harness import SyncHarnessConfig, SyncTestHarness

        cls.harness = SyncTestHarness(SyncHarnessConfig(default_workers=8))
        cls.harness.up(workers=8)
        ready = cls.harness.wait_ready(timeout=120.0)
        if not ready:
            cls.harness.down()
            raise RuntimeError("Sync sandbox failed to start")

    @classmethod
    def tearDownClass(cls) -> None:
        """Stop sync sandbox."""
        cls.harness.down()

    def test_setup_2x2x2_topology(self) -> None:
        """Test setting up a 2x2x2 topology."""
        topology = self.harness.setup_4d_topology(dp=2, tp=2, pp=2)

        self.assertEqual(topology.dp, 2)
        self.assertEqual(topology.tp, 2)
        self.assertEqual(topology.pp, 2)
        self.assertEqual(len(topology.workers), 8)

    def test_workers_have_correct_positions(self) -> None:
        """Verify workers are assigned correct positions."""
        topology = self.harness.setup_4d_topology(dp=2, tp=2, pp=2)

        # Check all positions are unique
        positions = set()
        for w in topology.workers:
            pos = (w.dp_rank, w.tp_rank, w.pp_stage)
            self.assertNotIn(pos, positions, f"Duplicate position: {pos}")
            positions.add(pos)

        # Should have all 8 unique positions
        self.assertEqual(len(positions), 8)

    def test_get_tp_group(self) -> None:
        """Test getting TP group members."""
        self.harness.setup_4d_topology(dp=2, tp=2, pp=2)

        tp_group = self.harness.get_tp_group(dp_rank=0, pp_stage=0)
        self.assertEqual(len(tp_group), 2)

        # All should have same dp_rank and pp_stage
        for w in tp_group:
            self.assertEqual(w.dp_rank, 0)
            self.assertEqual(w.pp_stage, 0)

        # Should have different tp_ranks
        tp_ranks = [w.tp_rank for w in tp_group]
        self.assertEqual(sorted(tp_ranks), [0, 1])

    def test_get_pp_stage(self) -> None:
        """Test getting PP stage members."""
        self.harness.setup_4d_topology(dp=2, tp=2, pp=2)

        pp_workers = self.harness.get_pp_stage(dp_rank=0, tp_rank=0)
        self.assertEqual(len(pp_workers), 2)

        # All should have same dp_rank and tp_rank
        for w in pp_workers:
            self.assertEqual(w.dp_rank, 0)
            self.assertEqual(w.tp_rank, 0)

        # Should have different pp_stages
        stages = [w.pp_stage for w in pp_workers]
        self.assertEqual(sorted(stages), [0, 1])

    def test_get_dp_group(self) -> None:
        """Test getting DP group members."""
        self.harness.setup_4d_topology(dp=2, tp=2, pp=2)

        dp_group = self.harness.get_dp_group(tp_rank=0, pp_stage=0)
        self.assertEqual(len(dp_group), 2)

        # All should have same tp_rank and pp_stage
        for w in dp_group:
            self.assertEqual(w.tp_rank, 0)
            self.assertEqual(w.pp_stage, 0)

        # Should have different dp_ranks
        dp_ranks = [w.dp_rank for w in dp_group]
        self.assertEqual(sorted(dp_ranks), [0, 1])


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled (set SKIP_DOCKER_TESTS=0 to enable)")
class TPAllReduceTest(absltest.TestCase):
    """Test TP AllReduce operations."""

    @classmethod
    def setUpClass(cls) -> None:
        """Start sync sandbox with 4 workers (2x2x1)."""
        from sandbox.sync_harness import SyncHarnessConfig, SyncTestHarness

        cls.harness = SyncTestHarness(SyncHarnessConfig(default_workers=4))
        cls.harness.up(workers=4)
        ready = cls.harness.wait_ready(timeout=120.0)
        if not ready:
            cls.harness.down()
            raise RuntimeError("Sync sandbox failed to start")

    @classmethod
    def tearDownClass(cls) -> None:
        """Stop sync sandbox."""
        cls.harness.down()

    def test_tp_group_identification(self) -> None:
        """Test that TP groups are correctly identified."""
        self.harness.setup_4d_topology(dp=2, tp=2, pp=1)

        # Two TP groups: (dp=0, pp=0) and (dp=1, pp=0)
        tp_group_0 = self.harness.get_tp_group(dp_rank=0, pp_stage=0)
        tp_group_1 = self.harness.get_tp_group(dp_rank=1, pp_stage=0)

        self.assertEqual(len(tp_group_0), 2)
        self.assertEqual(len(tp_group_1), 2)

        # Groups should be disjoint
        ids_0 = {w.worker_id for w in tp_group_0}
        ids_1 = {w.worker_id for w in tp_group_1}
        self.assertEqual(len(ids_0 & ids_1), 0)


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled (set SKIP_DOCKER_TESTS=0 to enable)")
class PPTransferTest(absltest.TestCase):
    """Test PP activation/gradient transfer."""

    @classmethod
    def setUpClass(cls) -> None:
        """Start sync sandbox with 4 workers (1x2x2)."""
        from sandbox.sync_harness import SyncHarnessConfig, SyncTestHarness

        cls.harness = SyncTestHarness(SyncHarnessConfig(default_workers=4))
        cls.harness.up(workers=4)
        ready = cls.harness.wait_ready(timeout=120.0)
        if not ready:
            cls.harness.down()
            raise RuntimeError("Sync sandbox failed to start")

    @classmethod
    def tearDownClass(cls) -> None:
        """Stop sync sandbox."""
        cls.harness.down()

    def test_pp_stage_identification(self) -> None:
        """Test that PP stages are correctly identified."""
        self.harness.setup_4d_topology(dp=1, tp=2, pp=2)

        stage_0 = self.harness.get_workers_by_position(pp_stage=0)
        stage_1 = self.harness.get_workers_by_position(pp_stage=1)

        self.assertEqual(len(stage_0), 2)  # 2 TP workers at stage 0
        self.assertEqual(len(stage_1), 2)  # 2 TP workers at stage 1

    def test_forward_pass_simulation(self) -> None:
        """Test simulated forward pass."""
        self.harness.setup_4d_topology(dp=1, tp=2, pp=2)

        results = self.harness.simulate_forward_pass(micro_batch_id=0)

        # Should have results for all 4 workers
        self.assertEqual(len(results), 4)

    def test_backward_pass_simulation(self) -> None:
        """Test simulated backward pass."""
        self.harness.setup_4d_topology(dp=1, tp=2, pp=2)

        results = self.harness.simulate_backward_pass(micro_batch_id=0)

        # Should have results for all 4 workers
        self.assertEqual(len(results), 4)


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled (set SKIP_DOCKER_TESTS=0 to enable)")
class DPGradientSyncTest(absltest.TestCase):
    """Test DP gradient synchronization."""

    @classmethod
    def setUpClass(cls) -> None:
        """Start sync sandbox with 4 workers (2x2x1)."""
        from sandbox.sync_harness import SyncHarnessConfig, SyncTestHarness

        cls.harness = SyncTestHarness(SyncHarnessConfig(default_workers=4))
        cls.harness.up(workers=4)
        ready = cls.harness.wait_ready(timeout=120.0)
        if not ready:
            cls.harness.down()
            raise RuntimeError("Sync sandbox failed to start")

    @classmethod
    def tearDownClass(cls) -> None:
        """Stop sync sandbox."""
        cls.harness.down()

    def test_dp_group_identification(self) -> None:
        """Test that DP groups are correctly identified."""
        self.harness.setup_4d_topology(dp=2, tp=2, pp=1)

        # Two DP groups: (tp=0, pp=0) and (tp=1, pp=0)
        dp_group_0 = self.harness.get_dp_group(tp_rank=0, pp_stage=0)
        dp_group_1 = self.harness.get_dp_group(tp_rank=1, pp_stage=0)

        self.assertEqual(len(dp_group_0), 2)
        self.assertEqual(len(dp_group_1), 2)

    def test_dp_sync_simulation(self) -> None:
        """Test simulated DP sync."""
        self.harness.setup_4d_topology(dp=2, tp=2, pp=1)

        results = self.harness.simulate_dp_sync()

        # Should have results for all 4 workers
        self.assertEqual(len(results), 4)


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled (set SKIP_DOCKER_TESTS=0 to enable)")
class Full4DTest(absltest.TestCase):
    """Full 4D parallelism tests with 8 workers."""

    @classmethod
    def setUpClass(cls) -> None:
        """Start sync sandbox with 8 workers."""
        from sandbox.sync_harness import SyncHarnessConfig, SyncTestHarness

        cls.harness = SyncTestHarness(SyncHarnessConfig(default_workers=8))
        cls.harness.up(workers=8)
        ready = cls.harness.wait_ready(timeout=120.0)
        if not ready:
            cls.harness.down()
            raise RuntimeError("Sync sandbox failed to start")

    @classmethod
    def tearDownClass(cls) -> None:
        """Stop sync sandbox."""
        cls.harness.down()

    def test_full_2x2x2_topology(self) -> None:
        """Test complete 2x2x2 topology setup."""
        topology = self.harness.setup_4d_topology(dp=2, tp=2, pp=2)

        # Verify all groups
        for dp_rank in range(2):
            for pp_stage in range(2):
                tp_group = self.harness.get_tp_group(dp_rank, pp_stage)
                self.assertEqual(len(tp_group), 2, f"TP group dp={dp_rank} pp={pp_stage}")

        for tp_rank in range(2):
            for pp_stage in range(2):
                dp_group = self.harness.get_dp_group(tp_rank, pp_stage)
                self.assertEqual(len(dp_group), 2, f"DP group tp={tp_rank} pp={pp_stage}")

    def test_full_forward_backward_cycle(self) -> None:
        """Test complete forward-backward cycle."""
        self.harness.setup_4d_topology(dp=2, tp=2, pp=2)

        # Start event collection
        self.harness.collect_events()

        # Run forward pass
        fwd_results = self.harness.simulate_forward_pass()
        self.assertEqual(len(fwd_results), 8)

        # Run backward pass
        bwd_results = self.harness.simulate_backward_pass()
        self.assertEqual(len(bwd_results), 8)

        # Run DP sync
        dp_results = self.harness.simulate_dp_sync()
        self.assertEqual(len(dp_results), 8)


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled (set SKIP_DOCKER_TESTS=0 to enable)")
class SyncObserverTest(absltest.TestCase):
    """Test SyncObserver functionality."""

    def test_observer_basic(self) -> None:
        """Test basic observer functionality."""
        from distensor.proto import (
            Duration,
            SyncEvent,
            SyncEventType,
            SyncPhase,
            Timestamp,
            VersionHeader,
        )
        from sandbox.sync_observer import SyncObserver

        observer = SyncObserver()

        # Create mock events
        event = SyncEvent(
            version=VersionHeader(protocol_version=65536),
            timestamp=Timestamp(seconds=int(time.time()), nanos=0),
            event_type=SyncEventType.SYNC_EVENT_TYPE_TP_ALLREDUCE,
            worker_id="worker_0",
            tensor_size_bytes=1024,
            duration=Duration(seconds=0, nanos=1000000),
            participants=["worker_0", "worker_1"],
            sync_id="test_sync",
            phase=SyncPhase.SYNC_PHASE_FORWARD,
        )

        observer.observe(event)

        metrics = observer.get_metrics()
        self.assertEqual(metrics.total_events, 1)
        self.assertEqual(metrics.total_bytes_transferred, 1024)

    def test_observer_metrics_aggregation(self) -> None:
        """Test metrics aggregation."""
        from distensor.proto import (
            Duration,
            SyncEvent,
            SyncEventType,
            SyncPhase,
            Timestamp,
            VersionHeader,
        )
        from sandbox.sync_observer import EventCategory, SyncObserver

        observer = SyncObserver()
        now = int(time.time())

        # Add multiple events
        for i in range(10):
            event = SyncEvent(
                version=VersionHeader(protocol_version=65536),
                timestamp=Timestamp(seconds=now + i, nanos=0),
                event_type=SyncEventType.SYNC_EVENT_TYPE_DP_ALLREDUCE,
                worker_id=f"worker_{i % 4}",
                tensor_size_bytes=1000 * (i + 1),
                duration=Duration(seconds=0, nanos=i * 1000000),
                participants=[f"worker_{j}" for j in range(4)],
                sync_id=f"sync_{i}",
                phase=SyncPhase.SYNC_PHASE_BACKWARD,
            )
            observer.observe(event)

        metrics = observer.get_metrics()
        self.assertEqual(metrics.total_events, 10)
        self.assertEqual(metrics.total_bytes_transferred, sum(1000 * (i + 1) for i in range(10)))

        # Filter by category
        dp_events = observer.get_events(category=EventCategory.DP_SYNC)
        self.assertEqual(len(dp_events), 10)

    def test_observer_summary(self) -> None:
        """Test summary generation."""
        from distensor.proto import (
            Duration,
            SyncEvent,
            SyncEventType,
            SyncPhase,
            Timestamp,
            VersionHeader,
        )
        from sandbox.sync_observer import SyncObserver

        observer = SyncObserver()

        event = SyncEvent(
            version=VersionHeader(protocol_version=65536),
            timestamp=Timestamp(seconds=int(time.time()), nanos=0),
            event_type=SyncEventType.SYNC_EVENT_TYPE_PP_SEND,
            worker_id="worker_0",
            tensor_size_bytes=4096,
            duration=Duration(seconds=0, nanos=5000000),
            participants=["worker_0", "worker_1"],
            sync_id="pp_test",
            phase=SyncPhase.SYNC_PHASE_FORWARD,
        )
        observer.observe(event)

        summary = observer.get_summary()
        self.assertEqual(summary["total_events"], 1)
        self.assertEqual(summary["total_bytes"], 4096)
        self.assertIn("breakdown", summary)


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled (set SKIP_DOCKER_TESTS=0 to enable)")
class NetworkConditionsTest(absltest.TestCase):
    """Test sync under various network conditions."""

    @classmethod
    def setUpClass(cls) -> None:
        """Start sync sandbox."""
        from sandbox.sync_harness import SyncHarnessConfig, SyncTestHarness

        cls.harness = SyncTestHarness(SyncHarnessConfig(default_workers=4))
        cls.harness.up(workers=4)
        ready = cls.harness.wait_ready(timeout=120.0)
        if not ready:
            cls.harness.down()
            raise RuntimeError("Sync sandbox failed to start")

    @classmethod
    def tearDownClass(cls) -> None:
        """Stop sync sandbox."""
        cls.harness.down()

    def test_sync_with_latency(self) -> None:
        """Test sync operations with added latency."""
        self.harness.setup_4d_topology(dp=2, tp=2, pp=1)

        # Add 50ms latency to a worker
        workers = self.harness.get_worker_containers()
        if workers:
            self.harness.add_latency(workers[0].name, 50)

        try:
            # Operations should still succeed
            results = self.harness.simulate_forward_pass()
            self.assertEqual(len(results), 4)
        finally:
            # Clean up latency
            self.harness.heal_network()

    def test_sync_recovers_from_brief_partition(self) -> None:
        """Test sync behavior during network partition."""
        self.harness.setup_4d_topology(dp=2, tp=2, pp=1)

        # Brief partition and heal
        workers = self.harness.get_worker_containers()
        if len(workers) >= 2:
            self.harness.partition_network([[workers[0].name], [workers[1].name]])
            time.sleep(1.0)
            self.harness.heal_network()

        # Should recover
        results = self.harness.simulate_dp_sync()
        self.assertEqual(len(results), 4)


if __name__ == "__main__":
    absltest.main()

