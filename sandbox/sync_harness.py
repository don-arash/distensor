"""SyncTestHarness - Orchestration for 4D parallelism sync tests.

Extends MeshHarness to provide sync-specific testing capabilities.

Uses distensor.comm for all gRPC communication and domain types internally.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from distensor.comm import (
    ClientConfig,
    ClientManager,
    SyncClient,
    SyncEvent,
    load_credentials,
    parallelism_config_to_proto,
    sync_event_from_proto,
    worker_position_from_proto,
)
from distensor.core.config import ParallelConfig
from distensor.proto import (
    AssignTopologyRequest,
    GetSyncEventsRequest,
    GetTopologyRequest,
    JobId,
)
from sandbox.harness import HarnessConfig, MeshHarness

if TYPE_CHECKING:
    from distensor.sync import WorkerPosition

logger = logging.getLogger(__name__)


@dataclass
class SyncHarnessConfig(HarnessConfig):
    """Configuration for sync test harness."""

    compose_file: Path = field(default_factory=lambda: Path(__file__).parent / "docker-compose.yml")
    project_name: str = "distensor"
    default_workers: int = 8  # 2x2x2 by default
    p2p_base_port: int = 50053
    use_scale: bool = False  # Compose has explicit worker_0 through worker_7
    timeout_seconds: float = 30.0
    max_retries: int = 3


@dataclass
class TopologyInfo:
    """Information about an assigned topology."""

    job_id: str
    dp: int
    tp: int
    pp: int
    workers: list[WorkerPosition]


class SyncTestHarness(MeshHarness):
    """Test harness for 4D parallelism sync operations.

    Extends MeshHarness with:
    - Topology assignment for 4D grids
    - Sync event observation
    - Forward/backward pass orchestration

    Uses distensor.comm.ClientManager for managed gRPC connections with
    automatic retry logic.
    """

    def __init__(self, config: SyncHarnessConfig | None = None) -> None:
        super().__init__(config or SyncHarnessConfig())
        self._sync_config = config or SyncHarnessConfig()
        self._client_manager: ClientManager | None = None
        self._current_topology: TopologyInfo | None = None
        self._collected_events: list[SyncEvent] = []
        self._event_lock = threading.Lock()

    def _get_client_manager(self) -> ClientManager:
        """Get or create ClientManager for coordinator connection.

        Uses credentials when auth is enabled in config.
        """
        if self._client_manager is None:
            endpoint = self.coordinator_endpoint()
            client_config = ClientConfig(
                endpoint=endpoint,
                timeout_seconds=self._sync_config.timeout_seconds,
                max_retries=self._sync_config.max_retries,
                insecure=True,
            )

            # Load credentials if auth is enabled
            credentials = None
            if self._sync_config.auth_enabled:
                credentials = load_credentials(self._sync_config.api_key)

            self._client_manager = ClientManager(
                config=client_config,
                credentials=credentials,
            )
        return self._client_manager

    def _get_sync_client(self) -> SyncClient:
        """Get SyncClient for sync operations."""
        return self._get_client_manager().sync

    def setup_4d_topology(
        self,
        dp: int = 2,
        tp: int = 2,
        pp: int = 2,
        job_id: str | None = None,
    ) -> TopologyInfo:
        """Set up a 4D parallelism topology.

        Args:
            dp: Data parallel degree
            tp: Tensor parallel degree
            pp: Pipeline parallel degree
            job_id: Optional job ID (generated if not provided)

        Returns:
            TopologyInfo with worker assignments
        """
        total_workers = dp * tp * pp
        actual_workers = self.worker_count()

        if actual_workers < total_workers:
            raise ValueError(
                f"Need {total_workers} workers for {dp}x{tp}x{pp} topology, "
                f"only have {actual_workers}"
            )

        job_id = job_id or str(uuid.uuid4())

        # Get worker IDs from containers
        containers = self.get_worker_containers()
        worker_ids = [c.name for c in containers[:total_workers]]

        # Request topology assignment from coordinator using SyncClient
        client = self._get_sync_client()
        parallel_config = ParallelConfig(
            data_parallel=dp,
            tensor_parallel=tp,
            pipeline_parallel=pp,
        )
        request = AssignTopologyRequest(
            job_id=JobId(uuid=job_id),
            parallelism=parallelism_config_to_proto(parallel_config),
            worker_ids=worker_ids,
        )

        response = client.assign_topology(request)
        if not response.success:
            error_msg = response.error.message if response.error else "Unknown error"
            raise RuntimeError(f"Failed to assign topology: {error_msg}")

        # Convert proto positions to domain WorkerPosition
        workers = [worker_position_from_proto(w) for w in response.assignments]
        topology = TopologyInfo(
            job_id=job_id,
            dp=dp,
            tp=tp,
            pp=pp,
            workers=workers,
        )
        self._current_topology = topology

        logger.info(f"Assigned {dp}x{tp}x{pp} topology for job {job_id}")
        return topology

    def get_topology(self, job_id: str | None = None) -> TopologyInfo | None:
        """Get current or specified topology.

        Args:
            job_id: Job ID to query, or None for current

        Returns:
            TopologyInfo or None if not found
        """
        if job_id is None:
            return self._current_topology

        client = self._get_sync_client()
        request = GetTopologyRequest(
            job_id=JobId(uuid=job_id),
        )
        response = client.get_topology(request)

        if not response.workers:
            return None

        # Convert proto positions to domain WorkerPosition
        workers = [worker_position_from_proto(w) for w in response.workers]
        return TopologyInfo(
            job_id=job_id,
            dp=response.parallelism.data_parallel,
            tp=response.parallelism.tensor_parallel,
            pp=response.parallelism.pipeline_parallel,
            workers=workers,
        )

    def get_workers_by_position(
        self,
        dp_rank: int | None = None,
        tp_rank: int | None = None,
        pp_stage: int | None = None,
    ) -> list[WorkerPosition]:
        """Get workers matching the specified position criteria.

        Args:
            dp_rank: Filter by DP rank
            tp_rank: Filter by TP rank
            pp_stage: Filter by PP stage

        Returns:
            List of matching worker positions
        """
        if self._current_topology is None:
            return []

        workers = []
        for w in self._current_topology.workers:
            if dp_rank is not None and w.dp_rank != dp_rank:
                continue
            if tp_rank is not None and w.tp_rank != tp_rank:
                continue
            if pp_stage is not None and w.pp_stage != pp_stage:
                continue
            workers.append(w)

        return workers

    def get_tp_group(self, dp_rank: int, pp_stage: int) -> list[WorkerPosition]:
        """Get all workers in a TP group."""
        return self.get_workers_by_position(dp_rank=dp_rank, pp_stage=pp_stage)

    def get_pp_stage(self, dp_rank: int, tp_rank: int) -> list[WorkerPosition]:
        """Get all workers at the same DP/TP position across PP stages."""
        return self.get_workers_by_position(dp_rank=dp_rank, tp_rank=tp_rank)

    def get_dp_group(self, tp_rank: int, pp_stage: int) -> list[WorkerPosition]:
        """Get all workers in a DP group."""
        return self.get_workers_by_position(tp_rank=tp_rank, pp_stage=pp_stage)

    def get_sync_events(
        self,
        job_id: str | None = None,
        limit: int = 100,
    ) -> list[SyncEvent]:
        """Get sync events from the coordinator.

        Args:
            job_id: Job ID to query, or current job
            limit: Maximum events to return

        Returns:
            List of sync events (domain type)
        """
        if job_id is None and self._current_topology:
            job_id = self._current_topology.job_id

        if not job_id:
            return []

        client = self._get_sync_client()
        request = GetSyncEventsRequest(
            job_id=JobId(uuid=job_id),
            limit=limit,
        )
        response = client.get_sync_events(request)
        # Convert proto events to domain SyncEvent
        return [sync_event_from_proto(e) for e in response.events]

    def collect_events(self) -> None:
        """Start collecting sync events in the background."""
        # Clear previous events
        with self._event_lock:
            self._collected_events.clear()

    def get_collected_events(self) -> list[SyncEvent]:
        """Get all collected events since last collect_events() call."""
        events = self.get_sync_events()
        with self._event_lock:
            self._collected_events.extend(events)
            return list(self._collected_events)

    def wait_for_events(
        self,
        event_count: int,
        timeout: float = 30.0,
        poll_interval: float = 0.5,
    ) -> list[SyncEvent]:
        """Wait until at least event_count events are available.

        Args:
            event_count: Minimum number of events to wait for
            timeout: Maximum time to wait
            poll_interval: Time between polls

        Returns:
            List of events
        """
        deadline = time.time() + timeout

        while time.time() < deadline:
            events = self.get_collected_events()
            if len(events) >= event_count:
                return events
            time.sleep(poll_interval)

        # Return what we have
        return self.get_collected_events()

    def simulate_forward_pass(
        self,
        micro_batch_id: int = 0,
        tensor_size: int = 1024,
    ) -> dict[str, bytes]:
        """Simulate a forward pass through all stages.

        This sends activation tensors from stage 0 to stage N-1.

        Args:
            micro_batch_id: Micro-batch ID (used for tracking)
            tensor_size: Size of activation tensor in bytes

        Returns:
            Dict mapping worker_id to output bytes
        """
        del micro_batch_id  # Used for logging/tracking in real implementation
        if self._current_topology is None:
            raise RuntimeError("No topology set up")

        # In real implementation, would use P2P service to send activations
        # For now, just log the operation
        results = {}
        dummy_data = b"\x00" * tensor_size

        for stage in range(self._current_topology.pp):
            stage_workers = self.get_workers_by_position(pp_stage=stage)
            for w in stage_workers:
                logger.info(
                    f"Forward stage {stage}: worker {w.worker_id} (dp={w.dp_rank}, tp={w.tp_rank})"
                )
                results[w.worker_id] = dummy_data

        return results

    def simulate_backward_pass(
        self,
        micro_batch_id: int = 0,
        tensor_size: int = 1024,
    ) -> dict[str, bytes]:
        """Simulate a backward pass through all stages.

        This sends gradients from stage N-1 to stage 0.

        Args:
            micro_batch_id: Micro-batch ID (used for tracking)
            tensor_size: Size of gradient tensor in bytes

        Returns:
            Dict mapping worker_id to gradient bytes
        """
        del micro_batch_id  # Used for logging/tracking in real implementation
        if self._current_topology is None:
            raise RuntimeError("No topology set up")

        results = {}
        dummy_data = b"\x00" * tensor_size

        # Backward goes in reverse order
        for stage in range(self._current_topology.pp - 1, -1, -1):
            stage_workers = self.get_workers_by_position(pp_stage=stage)
            for w in stage_workers:
                logger.info(
                    f"Backward stage {stage}: worker {w.worker_id} (dp={w.dp_rank}, tp={w.tp_rank})"
                )
                results[w.worker_id] = dummy_data

        return results

    def simulate_dp_sync(self) -> dict[str, bytes]:
        """Simulate DP gradient synchronization.

        Returns:
            Dict mapping worker_id to synchronized gradient bytes
        """
        if self._current_topology is None:
            raise RuntimeError("No topology set up")

        results = {}
        dummy_data = b"\x00" * 1024

        # Each DP group does AllReduce
        for tp_rank in range(self._current_topology.tp):
            for pp_stage in range(self._current_topology.pp):
                dp_group = self.get_dp_group(tp_rank, pp_stage)
                worker_ids = [w.worker_id for w in dp_group]
                logger.info(f"DP AllReduce: tp={tp_rank}, pp={pp_stage}, workers={worker_ids}")
                for w in dp_group:
                    results[w.worker_id] = dummy_data

        return results

    def close(self) -> None:
        """Close ClientManager and release resources."""
        if self._client_manager is not None:
            self._client_manager.close()
            self._client_manager = None

    def __enter__(self) -> SyncTestHarness:
        """Context manager entry."""
        super().__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.close()
        super().__exit__(exc_type, exc_val, exc_tb)
