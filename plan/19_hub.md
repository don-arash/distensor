# Plan 19: Hub (Orchestrator)

## Overview

Implement the `distensor.hub` module - the orchestration layer that coordinates jobs across the compute mesh. The hub manages node registration, job lifecycle, topology assignment, and serves as the central control plane for distributed training.

---

## Objectives

1. Implement `Hub` class as the main orchestration server
2. Migrate service implementations from sandbox to production
3. Create `NodeRegistry` for tracking connected compute nodes
4. Implement `JobRegistry` for job state management
5. Implement `TopologyRegistry` for 4D parallelism assignments
6. Add health checks, metrics, and observability hooks

---

## Dependencies

| Plan | What's Used |
|------|-------------|
| 18: Authentication | `HubAuthInterceptor` for request validation |
| 02: Protocols | All service proto definitions |
| 03: Communication | Transport abstraction, message converters |
| 04: Mesh Discovery | `MeshInfo`, `Availability`, feasibility logic |

---

## Deliverables

### D19.1: Package Structure

```
distensor/
└── hub/
    ├── __init__.py           # Exports: Hub, HubConfig, main
    ├── server.py             # Hub gRPC server
    ├── config.py             # HubConfig dataclass
    ├── services/
    │   ├── __init__.py
    │   ├── mesh.py           # MeshService implementation
    │   ├── job.py            # JobService implementation
    │   ├── training.py       # TrainingService implementation
    │   ├── checkpoint.py     # CheckpointService implementation
    │   └── sync.py           # SyncService implementation
    └── registry/
        ├── __init__.py
        ├── nodes.py          # NodeRegistry
        ├── jobs.py           # JobRegistry
        └── topology.py       # TopologyRegistry
```

### D19.2: Hub Configuration (`hub/config.py`)

```python
# distensor/hub/config.py
"""Hub configuration."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class HubConfig:
    """Configuration for the disTensor hub.
    
    Attributes:
        port: Port to listen on for gRPC connections.
        host: Host address to bind to.
        max_workers: Maximum gRPC thread pool workers.
        auth_required: Whether API key authentication is required.
        auth_validator: Custom auth validator (for cloud integration).
        node_timeout_seconds: Time before marking node as stale.
        heartbeat_interval_seconds: Expected heartbeat frequency from nodes.
        metrics_port: Port for Prometheus metrics (0 to disable).
        enable_reflection: Enable gRPC reflection for debugging.
    """
    
    port: int = 50051
    host: str = "0.0.0.0"
    max_workers: int = 10
    auth_required: bool = True
    auth_validator: object | None = None  # Callable[[str], tuple[bool, str]]
    node_timeout_seconds: float = 30.0
    heartbeat_interval_seconds: float = 10.0
    metrics_port: int = 9090
    enable_reflection: bool = False
    
    # TLS configuration
    tls_cert_path: str | None = None
    tls_key_path: str | None = None
    
    # Cloud integration
    platform_webhook_url: str | None = None
    platform_api_key: str | None = None


@dataclass
class NodeInfo:
    """Information about a connected compute node.
    
    Attributes:
        node_id: Unique identifier for the node.
        endpoint: gRPC endpoint address (host:port).
        p2p_endpoint: P2P endpoint for direct node communication.
        gpu_type: Type of GPU (e.g., "A100", "RTX4090", "M2").
        gpu_memory_gb: Available GPU memory in gigabytes.
        compute_backend: Backend type ("cuda", "mps", "cpu").
        region: Geographic region.
        status: Current node status.
        last_heartbeat: Timestamp of last heartbeat.
        capabilities: Additional capability flags.
    """
    
    node_id: str
    endpoint: str
    p2p_endpoint: str = ""
    gpu_type: str = "unknown"
    gpu_memory_gb: float = 0.0
    compute_backend: str = "cpu"
    region: str = "unknown"
    status: str = "idle"
    last_heartbeat: float = field(default_factory=lambda: __import__("time").time())
    capabilities: dict[str, str] = field(default_factory=dict)
```

### D19.3: Node Registry (`hub/registry/nodes.py`)

```python
# distensor/hub/registry/nodes.py
"""Registry for tracking connected compute nodes."""

import threading
import time
from dataclasses import dataclass

from distensor.hub.config import NodeInfo


class NodeRegistry:
    """Thread-safe registry of compute nodes in the mesh.
    
    Tracks node registration, heartbeats, and availability.
    """
    
    def __init__(self, stale_timeout: float = 30.0) -> None:
        """Initialize node registry.
        
        Args:
            stale_timeout: Seconds before a node is considered stale.
        """
        self._nodes: dict[str, NodeInfo] = {}
        self._lock = threading.RLock()
        self._stale_timeout = stale_timeout
    
    def register(self, node_id: str, info: NodeInfo) -> None:
        """Register a new node or update existing.
        
        Args:
            node_id: Unique node identifier.
            info: Node information.
        """
        with self._lock:
            self._nodes[node_id] = info
    
    def unregister(self, node_id: str) -> bool:
        """Remove a node from the registry.
        
        Returns:
            True if node was removed, False if not found.
        """
        with self._lock:
            return self._nodes.pop(node_id, None) is not None
    
    def heartbeat(self, node_id: str) -> bool:
        """Update last heartbeat time for a node.
        
        Returns:
            True if node exists, False otherwise.
        """
        with self._lock:
            if node_id in self._nodes:
                # Create new NodeInfo with updated heartbeat
                old = self._nodes[node_id]
                self._nodes[node_id] = NodeInfo(
                    node_id=old.node_id,
                    endpoint=old.endpoint,
                    p2p_endpoint=old.p2p_endpoint,
                    gpu_type=old.gpu_type,
                    gpu_memory_gb=old.gpu_memory_gb,
                    compute_backend=old.compute_backend,
                    region=old.region,
                    status=old.status,
                    last_heartbeat=time.time(),
                    capabilities=old.capabilities,
                )
                return True
            return False
    
    def update_status(self, node_id: str, status: str) -> bool:
        """Update node status.
        
        Args:
            node_id: Node identifier.
            status: New status ("idle", "busy", "draining").
            
        Returns:
            True if node exists, False otherwise.
        """
        with self._lock:
            if node_id in self._nodes:
                old = self._nodes[node_id]
                self._nodes[node_id] = NodeInfo(
                    node_id=old.node_id,
                    endpoint=old.endpoint,
                    p2p_endpoint=old.p2p_endpoint,
                    gpu_type=old.gpu_type,
                    gpu_memory_gb=old.gpu_memory_gb,
                    compute_backend=old.compute_backend,
                    region=old.region,
                    status=status,
                    last_heartbeat=old.last_heartbeat,
                    capabilities=old.capabilities,
                )
                return True
            return False
    
    def get(self, node_id: str) -> NodeInfo | None:
        """Get node info by ID."""
        with self._lock:
            return self._nodes.get(node_id)
    
    def get_all(self) -> list[NodeInfo]:
        """Get all registered nodes."""
        with self._lock:
            return list(self._nodes.values())
    
    def get_available(self) -> list[NodeInfo]:
        """Get nodes that are available for work.
        
        Returns nodes that:
        - Have recent heartbeat (not stale)
        - Are in "idle" status
        """
        now = time.time()
        with self._lock:
            return [
                node for node in self._nodes.values()
                if (now - node.last_heartbeat) < self._stale_timeout
                and node.status == "idle"
            ]
    
    def get_by_backend(self, backend: str) -> list[NodeInfo]:
        """Get nodes with a specific compute backend."""
        with self._lock:
            return [
                node for node in self._nodes.values()
                if node.compute_backend == backend
            ]
    
    def count(self) -> int:
        """Get total number of registered nodes."""
        with self._lock:
            return len(self._nodes)
    
    def count_available(self) -> int:
        """Get number of available nodes."""
        return len(self.get_available())
    
    def prune_stale(self) -> list[str]:
        """Remove stale nodes and return their IDs.
        
        Returns:
            List of pruned node IDs.
        """
        now = time.time()
        pruned = []
        with self._lock:
            stale_ids = [
                node_id for node_id, node in self._nodes.items()
                if (now - node.last_heartbeat) >= self._stale_timeout
            ]
            for node_id in stale_ids:
                del self._nodes[node_id]
                pruned.append(node_id)
        return pruned
```

### D19.4: Job Registry (`hub/registry/jobs.py`)

```python
# distensor/hub/registry/jobs.py
"""Registry for tracking training jobs."""

import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import IntEnum


class JobState(IntEnum):
    """Job lifecycle states."""
    
    UNSPECIFIED = 0
    PENDING = 1      # Submitted, waiting for resources
    QUEUED = 2       # In queue, resources being allocated
    RUNNING = 3      # Actively training
    PAUSED = 4       # Temporarily paused
    COMPLETED = 5    # Successfully finished
    FAILED = 6       # Failed with error
    CANCELLED = 7    # Cancelled by user


@dataclass
class JobRecord:
    """Record of a training job.
    
    Attributes:
        job_id: Unique job identifier.
        user_id: User who submitted the job.
        state: Current job state.
        current_step: Current training step.
        total_steps: Total steps to complete.
        created_at: Job creation timestamp.
        started_at: When training started.
        completed_at: When training completed.
        parallel_config: 4D parallelism configuration.
        assigned_nodes: List of assigned node IDs.
        error_message: Error message if failed.
        metadata: Additional job metadata.
    """
    
    job_id: str
    user_id: str = ""
    state: JobState = JobState.PENDING
    current_step: int = 0
    total_steps: int = 0
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    completed_at: float | None = None
    parallel_config: dict = field(default_factory=dict)
    assigned_nodes: list[str] = field(default_factory=list)
    error_message: str = ""
    metadata: dict[str, str] = field(default_factory=dict)
    
    @property
    def progress(self) -> float:
        """Get completion progress as fraction."""
        if self.total_steps == 0:
            return 0.0
        return self.current_step / self.total_steps
    
    @property
    def elapsed_seconds(self) -> float:
        """Get elapsed time since start."""
        if self.started_at is None:
            return 0.0
        end = self.completed_at or time.time()
        return end - self.started_at


class JobRegistry:
    """Thread-safe registry of training jobs."""
    
    def __init__(self) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._lock = threading.RLock()
        self._callbacks: list = []  # Job state change callbacks
    
    def create(
        self,
        user_id: str = "",
        total_steps: int = 0,
        parallel_config: dict | None = None,
        metadata: dict[str, str] | None = None,
    ) -> str:
        """Create a new job record.
        
        Returns:
            The new job ID.
        """
        job_id = str(uuid.uuid4())
        record = JobRecord(
            job_id=job_id,
            user_id=user_id,
            total_steps=total_steps,
            parallel_config=parallel_config or {},
            metadata=metadata or {},
        )
        with self._lock:
            self._jobs[job_id] = record
        self._notify_callbacks(job_id, JobState.UNSPECIFIED, JobState.PENDING)
        return job_id
    
    def get(self, job_id: str) -> JobRecord | None:
        """Get job record by ID."""
        with self._lock:
            return self._jobs.get(job_id)
    
    def update_state(
        self,
        job_id: str,
        state: JobState,
        error_message: str = "",
    ) -> bool:
        """Update job state.
        
        Returns:
            True if job exists, False otherwise.
        """
        with self._lock:
            if job_id not in self._jobs:
                return False
            
            job = self._jobs[job_id]
            old_state = job.state
            job.state = state
            job.error_message = error_message
            
            # Set timestamps
            if state == JobState.RUNNING and job.started_at is None:
                job.started_at = time.time()
            elif state in (JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED):
                job.completed_at = time.time()
        
        self._notify_callbacks(job_id, old_state, state)
        return True
    
    def update_progress(self, job_id: str, current_step: int) -> bool:
        """Update job training progress.
        
        Returns:
            True if job exists, False otherwise.
        """
        with self._lock:
            if job_id not in self._jobs:
                return False
            self._jobs[job_id].current_step = current_step
            return True
    
    def assign_nodes(self, job_id: str, node_ids: list[str]) -> bool:
        """Assign nodes to a job.
        
        Returns:
            True if job exists, False otherwise.
        """
        with self._lock:
            if job_id not in self._jobs:
                return False
            self._jobs[job_id].assigned_nodes = node_ids
            return True
    
    def list_all(self, states: list[JobState] | None = None) -> list[JobRecord]:
        """List all jobs, optionally filtered by state."""
        with self._lock:
            jobs = list(self._jobs.values())
        if states:
            jobs = [j for j in jobs if j.state in states]
        return jobs
    
    def list_by_user(self, user_id: str) -> list[JobRecord]:
        """List jobs for a specific user."""
        with self._lock:
            return [j for j in self._jobs.values() if j.user_id == user_id]
    
    def add_callback(self, callback) -> None:
        """Add job state change callback.
        
        Callback signature: (job_id: str, old_state: JobState, new_state: JobState)
        """
        self._callbacks.append(callback)
    
    def _notify_callbacks(
        self,
        job_id: str,
        old_state: JobState,
        new_state: JobState,
    ) -> None:
        """Notify callbacks of state change."""
        for callback in self._callbacks:
            try:
                callback(job_id, old_state, new_state)
            except Exception:
                pass  # Don't let callback errors break the registry
```

### D19.5: Topology Registry (`hub/registry/topology.py`)

```python
# distensor/hub/registry/topology.py
"""Registry for 4D parallelism topology assignments."""

import threading
from dataclasses import dataclass, field


@dataclass
class NodePosition:
    """Position of a node in the 4D parallelism grid.
    
    Attributes:
        node_id: The node's identifier.
        dp_rank: Data parallel rank.
        tp_rank: Tensor parallel rank.
        pp_stage: Pipeline parallel stage.
        sp_rank: Sequence parallel rank (if applicable).
    """
    
    node_id: str
    dp_rank: int = 0
    tp_rank: int = 0
    pp_stage: int = 0
    sp_rank: int = 0


@dataclass
class TopologyAssignment:
    """Complete topology assignment for a job.
    
    Attributes:
        job_id: The job this assignment is for.
        dp_degree: Data parallel degree.
        tp_degree: Tensor parallel degree.
        pp_degree: Pipeline parallel degree.
        sp_degree: Sequence parallel degree.
        positions: Node position assignments.
    """
    
    job_id: str
    dp_degree: int = 1
    tp_degree: int = 1
    pp_degree: int = 1
    sp_degree: int = 1
    positions: list[NodePosition] = field(default_factory=list)
    
    @property
    def total_nodes(self) -> int:
        """Total nodes required."""
        return self.dp_degree * self.tp_degree * self.pp_degree * self.sp_degree
    
    def get_node_at(
        self,
        dp_rank: int,
        tp_rank: int,
        pp_stage: int,
        sp_rank: int = 0,
    ) -> str | None:
        """Get node ID at a specific position."""
        for pos in self.positions:
            if (pos.dp_rank == dp_rank and pos.tp_rank == tp_rank
                and pos.pp_stage == pp_stage and pos.sp_rank == sp_rank):
                return pos.node_id
        return None
    
    def get_tp_group(self, dp_rank: int, pp_stage: int) -> list[str]:
        """Get node IDs in a tensor parallel group."""
        return [
            pos.node_id for pos in self.positions
            if pos.dp_rank == dp_rank and pos.pp_stage == pp_stage
        ]
    
    def get_dp_group(self, tp_rank: int, pp_stage: int) -> list[str]:
        """Get node IDs in a data parallel group."""
        return [
            pos.node_id for pos in self.positions
            if pos.tp_rank == tp_rank and pos.pp_stage == pp_stage
        ]
    
    def get_pp_group(self, dp_rank: int, tp_rank: int) -> list[str]:
        """Get node IDs in a pipeline parallel group (ordered by stage)."""
        nodes = [
            pos for pos in self.positions
            if pos.dp_rank == dp_rank and pos.tp_rank == tp_rank
        ]
        nodes.sort(key=lambda p: p.pp_stage)
        return [n.node_id for n in nodes]


class TopologyRegistry:
    """Registry for topology assignments."""
    
    def __init__(self) -> None:
        self._assignments: dict[str, TopologyAssignment] = {}
        self._lock = threading.RLock()
    
    def assign(
        self,
        job_id: str,
        node_ids: list[str],
        dp_degree: int = 1,
        tp_degree: int = 1,
        pp_degree: int = 1,
        sp_degree: int = 1,
    ) -> TopologyAssignment:
        """Create a topology assignment for a job.
        
        Assigns nodes to positions in the 4D grid in order:
        - Outermost: DP
        - Then: PP
        - Then: TP
        - Innermost: SP
        
        Args:
            job_id: Job identifier.
            node_ids: List of node IDs to assign.
            dp_degree: Data parallel degree.
            tp_degree: Tensor parallel degree.
            pp_degree: Pipeline parallel degree.
            sp_degree: Sequence parallel degree.
            
        Returns:
            The topology assignment.
            
        Raises:
            ValueError: If not enough nodes provided.
        """
        required = dp_degree * tp_degree * pp_degree * sp_degree
        if len(node_ids) < required:
            raise ValueError(
                f"Need {required} nodes for topology, got {len(node_ids)}"
            )
        
        positions = []
        idx = 0
        for dp in range(dp_degree):
            for pp in range(pp_degree):
                for tp in range(tp_degree):
                    for sp in range(sp_degree):
                        positions.append(NodePosition(
                            node_id=node_ids[idx],
                            dp_rank=dp,
                            tp_rank=tp,
                            pp_stage=pp,
                            sp_rank=sp,
                        ))
                        idx += 1
        
        assignment = TopologyAssignment(
            job_id=job_id,
            dp_degree=dp_degree,
            tp_degree=tp_degree,
            pp_degree=pp_degree,
            sp_degree=sp_degree,
            positions=positions,
        )
        
        with self._lock:
            self._assignments[job_id] = assignment
        
        return assignment
    
    def get(self, job_id: str) -> TopologyAssignment | None:
        """Get topology assignment for a job."""
        with self._lock:
            return self._assignments.get(job_id)
    
    def remove(self, job_id: str) -> bool:
        """Remove topology assignment.
        
        Returns:
            True if assignment existed, False otherwise.
        """
        with self._lock:
            return self._assignments.pop(job_id, None) is not None
    
    def get_node_position(self, job_id: str, node_id: str) -> NodePosition | None:
        """Get a node's position in a job's topology."""
        assignment = self.get(job_id)
        if assignment is None:
            return None
        for pos in assignment.positions:
            if pos.node_id == node_id:
                return pos
        return None
```

### D19.6: Hub Server (`hub/server.py`)

```python
# distensor/hub/server.py
"""Hub gRPC server implementation."""

import logging
import signal
import threading
from concurrent import futures

import grpc

from distensor.auth.interceptor import HubAuthInterceptor
from distensor.hub.config import HubConfig
from distensor.hub.registry.jobs import JobRegistry
from distensor.hub.registry.nodes import NodeRegistry
from distensor.hub.registry.topology import TopologyRegistry
from distensor.hub.services.checkpoint import CheckpointServiceImpl
from distensor.hub.services.job import JobServiceImpl
from distensor.hub.services.mesh import MeshServiceImpl
from distensor.hub.services.sync import SyncServiceImpl
from distensor.hub.services.training import TrainingServiceImpl
from distensor.proto.services_pb2_grpc import (
    add_CheckpointServiceServicer_to_server,
    add_JobServiceServicer_to_server,
    add_MeshServiceServicer_to_server,
    add_SyncServiceServicer_to_server,
    add_TrainingServiceServicer_to_server,
)

logger = logging.getLogger(__name__)


class Hub:
    """disTensor orchestration hub.
    
    The hub is the central control plane for distributed training:
    - Manages node registration and health
    - Handles job submission and lifecycle
    - Assigns topology for 4D parallelism
    - Coordinates checkpointing
    
    Example:
        hub = Hub(HubConfig(port=50051))
        hub.start()
        hub.wait_for_termination()
    """
    
    def __init__(self, config: HubConfig | None = None) -> None:
        """Initialize the hub.
        
        Args:
            config: Hub configuration. Uses defaults if not provided.
        """
        self._config = config or HubConfig()
        
        # Registries
        self._node_registry = NodeRegistry(
            stale_timeout=self._config.node_timeout_seconds
        )
        self._job_registry = JobRegistry()
        self._topology_registry = TopologyRegistry()
        
        # gRPC server
        self._server = self._create_server()
        self._stop_event = threading.Event()
        self._prune_thread: threading.Thread | None = None
    
    def _create_server(self) -> grpc.Server:
        """Create and configure the gRPC server."""
        # Create interceptors
        interceptors = []
        if self._config.auth_required:
            interceptors.append(HubAuthInterceptor(
                validator=self._config.auth_validator,
            ))
        
        # Create server
        server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=self._config.max_workers),
            interceptors=interceptors,
        )
        
        # Add services
        add_MeshServiceServicer_to_server(
            MeshServiceImpl(self._node_registry),
            server,
        )
        add_JobServiceServicer_to_server(
            JobServiceImpl(self._job_registry),
            server,
        )
        add_TrainingServiceServicer_to_server(
            TrainingServiceImpl(self._job_registry, self._node_registry),
            server,
        )
        add_CheckpointServiceServicer_to_server(
            CheckpointServiceImpl(),
            server,
        )
        add_SyncServiceServicer_to_server(
            SyncServiceImpl(self._topology_registry),
            server,
        )
        
        # Add reflection if enabled
        if self._config.enable_reflection:
            from grpc_reflection.v1alpha import reflection
            from distensor.proto import services_pb2
            reflection.enable_server_reflection(
                [services_pb2.DESCRIPTOR.services_by_name.keys()],
                server,
            )
        
        # Bind to address
        address = f"{self._config.host}:{self._config.port}"
        if self._config.tls_cert_path and self._config.tls_key_path:
            # TLS enabled
            with open(self._config.tls_cert_path, "rb") as f:
                cert = f.read()
            with open(self._config.tls_key_path, "rb") as f:
                key = f.read()
            creds = grpc.ssl_server_credentials([(key, cert)])
            server.add_secure_port(address, creds)
        else:
            server.add_insecure_port(address)
        
        return server
    
    @property
    def node_registry(self) -> NodeRegistry:
        """Get the node registry."""
        return self._node_registry
    
    @property
    def job_registry(self) -> JobRegistry:
        """Get the job registry."""
        return self._job_registry
    
    @property
    def topology_registry(self) -> TopologyRegistry:
        """Get the topology registry."""
        return self._topology_registry
    
    def start(self) -> None:
        """Start the hub server."""
        self._server.start()
        logger.info(
            f"Hub started on {self._config.host}:{self._config.port}"
        )
        
        # Start background pruning thread
        self._prune_thread = threading.Thread(
            target=self._prune_loop,
            daemon=True,
        )
        self._prune_thread.start()
    
    def _prune_loop(self) -> None:
        """Background loop to prune stale nodes."""
        while not self._stop_event.is_set():
            pruned = self._node_registry.prune_stale()
            if pruned:
                logger.info(f"Pruned stale nodes: {pruned}")
            self._stop_event.wait(self._config.node_timeout_seconds / 2)
    
    def stop(self, grace: float = 5.0) -> None:
        """Stop the hub server.
        
        Args:
            grace: Grace period in seconds for ongoing requests.
        """
        logger.info("Stopping hub...")
        self._stop_event.set()
        self._server.stop(grace)
        logger.info("Hub stopped")
    
    def wait_for_termination(self) -> None:
        """Block until the hub is stopped."""
        self._stop_event.wait()


def main() -> None:
    """CLI entry point for distensor-hub."""
    import argparse
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    
    parser = argparse.ArgumentParser(
        description="disTensor Hub - Orchestration Server"
    )
    parser.add_argument(
        "--port", type=int, default=50051,
        help="Port to listen on (default: 50051)",
    )
    parser.add_argument(
        "--host", type=str, default="0.0.0.0",
        help="Host to bind to (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--no-auth", action="store_true",
        help="Disable API key authentication",
    )
    parser.add_argument(
        "--reflection", action="store_true",
        help="Enable gRPC reflection",
    )
    args = parser.parse_args()
    
    config = HubConfig(
        port=args.port,
        host=args.host,
        auth_required=not args.no_auth,
        enable_reflection=args.reflection,
    )
    
    hub = Hub(config)
    
    def handle_signal(signum, frame):
        del signum, frame
        hub.stop()
    
    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)
    
    hub.start()
    logger.info("Hub ready. Press Ctrl+C to stop.")
    hub.wait_for_termination()


if __name__ == "__main__":
    main()
```

### D19.7: Service Implementations

Service implementations are migrated from `sandbox/coordinator/` with minimal changes:

**Migration Mapping:**

| From (Sandbox) | To (Hub) |
|----------------|----------|
| `sandbox/coordinator/mesh_service.py` | `distensor/hub/services/mesh.py` |
| `sandbox/coordinator/job_service.py` | `distensor/hub/services/job.py` |
| `sandbox/coordinator/training_service.py` | `distensor/hub/services/training.py` |
| `sandbox/coordinator/checkpoint_service.py` | `distensor/hub/services/checkpoint.py` |
| `sandbox/coordinator/sync_service.py` | `distensor/hub/services/sync.py` |

**Key Changes:**
- Use `NodeRegistry` instead of `WorkerRegistry`
- Use `NodeInfo` instead of `WorkerInfo`
- Update logging to use `distensor.hub` namespace
- Add type hints throughout

### D19.8: Public API (`hub/__init__.py`)

```python
# distensor/hub/__init__.py
"""disTensor Hub - Orchestration Layer.

The hub is the central control plane for distributed training. It manages
node registration, job lifecycle, and topology assignment.

Example:
    from distensor.hub import Hub, HubConfig
    
    hub = Hub(HubConfig(port=50051))
    hub.start()
    hub.wait_for_termination()
"""

from distensor.hub.config import HubConfig, NodeInfo
from distensor.hub.registry.jobs import JobRecord, JobRegistry, JobState
from distensor.hub.registry.nodes import NodeRegistry
from distensor.hub.registry.topology import (
    NodePosition,
    TopologyAssignment,
    TopologyRegistry,
)
from distensor.hub.server import Hub, main

__all__ = [
    "Hub",
    "HubConfig",
    "JobRecord",
    "JobRegistry",
    "JobState",
    "NodeInfo",
    "NodePosition",
    "NodeRegistry",
    "TopologyAssignment",
    "TopologyRegistry",
    "main",
]
```

---

## Testing Strategy

### Unit Tests

1. **NodeRegistry:**
   - Registration and unregistration
   - Heartbeat updates
   - Stale node pruning
   - Available node filtering

2. **JobRegistry:**
   - Job creation and state transitions
   - Progress updates
   - Callback notifications

3. **TopologyRegistry:**
   - 4D topology assignment
   - Group queries (TP, DP, PP groups)

4. **Hub Server:**
   - Server startup and shutdown
   - Service registration

### Integration Tests

1. **Node Connection:**
   - Node registers with hub
   - Heartbeat keeps node alive
   - Stale nodes are pruned

2. **Job Lifecycle:**
   - Submit job via gRPC
   - Query job status
   - Cancel job

---

## Success Criteria

- [ ] `Hub` class starts gRPC server on specified port
- [ ] `NodeRegistry` tracks node registration and health
- [ ] `JobRegistry` manages job lifecycle correctly
- [ ] `TopologyRegistry` assigns 4D positions correctly
- [ ] Auth interceptor validates API keys when enabled
- [ ] `distensor-hub` CLI works correctly
- [ ] Service implementations match sandbox functionality

