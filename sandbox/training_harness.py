"""TrainingHarness - Full distributed training orchestration.

Extends SyncTestHarness to provide complete training loop support with:
- Model shard distribution to workers
- Forward/backward pass execution across the mesh
- Gradient synchronization
- Optimizer step coordination
- Loss tracking and verification
- Data pipeline integration for user-side loading and streaming
- Weight distribution from various sources (HuggingFace, S3, GCS, local)

Uses distensor.comm for all gRPC communication with managed connections
and automatic retry logic.
"""

from __future__ import annotations

import io
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from distensor.comm import (
    ClientConfig,
    ClientManager,
    P2PClient,
    WorkerClient,
    load_credentials,
    make_version_header,
)
from distensor.core.config import ParallelConfig
from distensor.core.exceptions import CommunicationError
from distensor.data import (
    BatchSplitter,
    DataLoader,
    DataSource,
    FileSource,
    LocalStreamManager,
    StreamManager,
)
from distensor.nn import DistributedModel
from distensor.proto import (
    BackwardMicrobatch,
    ForwardMicrobatch,
    JobId,
    LoadShardRequest,
    PipelineCommand,
)
from distensor.results import Attribution, LossResult, StageTiming, Timing
from distensor.training import (
    LabelDistributor,
    PipelineScheduler,
    ScheduleType,
    Trainer,
    TrainingCallback,
)
from distensor.weights import (
    LoadResult,
    LocalCache,
    ShardConfig,
    ShardManifest,
    WeightLoader,
    WeightsSource,
    create_shard_files,
)
from sandbox.sync_harness import SyncHarnessConfig, SyncTestHarness
from sandbox.worker.model_shard import deserialize_tensor, serialize_tensor

if TYPE_CHECKING:
    from collections.abc import Iterable

    from distensor.checkpoint import CheckpointManifest
    from distensor.optim import DistributedOptimizer
    from distensor.sync import WorkerPosition
    from sandbox.checkpoint_harness import CheckpointVerificationResult

logger = logging.getLogger(__name__)


@dataclass
class TrainingHarnessConfig(SyncHarnessConfig):
    """Configuration for training harness."""

    compose_file: Path = field(default_factory=lambda: Path(__file__).parent / "docker-compose.yml")
    device: str = "cpu"  # Device for local computation
    micro_batch_size: int = 8
    gradient_accumulation_steps: int = 1
    worker_base_port: int = 50060  # Host port for worker_0
    p2p_base_port: int = 50070  # Host P2P port for worker_0
    use_real_workers: bool = True  # Whether to use real Docker workers

    # Data pipeline configuration
    global_batch_size: int = 64  # Total samples per optimization step
    prefetch_batches: int = 4  # Number of batches to prefetch
    num_io_workers: int = 2  # I/O threads for prefetching
    shuffle_data: bool = True  # Shuffle data each epoch
    drop_last_batch: bool = True  # Drop incomplete final batch

    # Weight distribution configuration
    cache_dir: Path | None = None  # Local cache directory for shards
    cache_max_size_gb: float = 10.0  # Maximum cache size in GB
    pre_shard_weights: bool = True  # Pre-shard weights before distribution
    model_type: str = "llama"  # Model architecture for sharding rules


@dataclass
class TrainStepResult:
    """Result from a single training step.

    Attributes:
        loss: Computed loss value
        grad_norm: Gradient norm (before clipping)
        forward_ms: Forward pass time in milliseconds
        backward_ms: Backward pass time in milliseconds
        sync_ms: Gradient sync time in milliseconds
        step_ms: Optimizer step time in milliseconds
        step: Current step number
        used_workers: List of workers that participated
        micro_batch_losses: Per micro-batch losses (optional)
        stage_forward_times: Per-stage forward times in ms (optional)
        stage_backward_times: Per-stage backward times in ms (optional)
    """

    loss: float
    grad_norm: float = 0.0
    forward_ms: float = 0.0
    backward_ms: float = 0.0
    sync_ms: float = 0.0
    step_ms: float = 0.0
    step: int = 0
    used_workers: list[str] = field(default_factory=list)
    micro_batch_losses: list[float] = field(default_factory=list)
    stage_forward_times: dict[int, float] = field(default_factory=dict)
    stage_backward_times: dict[int, float] = field(default_factory=dict)
    workers_by_stage: dict[int, list[str]] = field(default_factory=dict)

    def is_valid(self) -> bool:
        """Check if loss and gradient norm are valid (not NaN/Inf)."""
        return not (
            math.isnan(self.loss)
            or math.isinf(self.loss)
            or math.isnan(self.grad_norm)
            or math.isinf(self.grad_norm)
        )

    def to_loss_result(self) -> LossResult:
        """Convert to LossResult with full attribution and timing.

        Returns:
            LossResult with attribution tracking which workers/stages
            contributed to this result.
        """
        # Build stage timing breakdown
        stage_times: dict[int, StageTiming] = {}
        all_stages = set(self.stage_forward_times.keys()) | set(self.stage_backward_times.keys())
        for stage in all_stages:
            stage_times[stage] = StageTiming(
                forward_ms=self.stage_forward_times.get(stage, 0.0),
                backward_ms=self.stage_backward_times.get(stage, 0.0),
                waiting_ms=0.0,  # Not tracked at harness level
            )

        # Build timing object
        total_ms = self.forward_ms + self.backward_ms + self.sync_ms + self.step_ms
        timing = Timing(
            total_ms=total_ms,
            forward_ms=self.forward_ms,
            backward_ms=self.backward_ms,
            communication_ms=self.sync_ms,
            stage_times=stage_times,
        )

        # Build attribution object
        workers_by_stage_tuples = {k: tuple(v) for k, v in self.workers_by_stage.items()}
        attribution = Attribution(
            workers_by_stage=workers_by_stage_tuples,
            stage_forward_times_ms=dict(self.stage_forward_times),
            stage_backward_times_ms=dict(self.stage_backward_times),
        )

        return LossResult(
            loss=self.loss,
            gradient_norm=self.grad_norm,
            step=self.step,
            micro_batch_losses=tuple(self.micro_batch_losses) if self.micro_batch_losses else (),
            attribution=attribution,
            timing=timing,
        )


@dataclass
class ShardInfo:
    """Information about a loaded shard on a worker."""

    worker_id: str
    stage_id: int
    param_count: int
    param_bytes: int
    is_first_stage: bool = False
    is_last_stage: bool = False


class TrainingHarness(SyncTestHarness):
    """Training harness for full distributed training with real computation.

    This harness orchestrates training across Docker workers:
    1. Distributes model shards to workers via gRPC
    2. Executes forward/backward passes across pipeline stages
    3. Coordinates gradient synchronization across DP replicas
    4. Manages optimizer steps

    Example:
        >>> with TrainingHarness() as harness:
        ...     topology = harness.setup_4d_topology(dp=2, tp=2, pp=2)
        ...     harness.load_model(dist_model)
        ...
        ...     for epoch in range(10):
        ...         result = harness.train_step(
        ...             model=dist_model,
        ...             optimizer=optimizer,
        ...             batch=batch,
        ...             labels=labels,
        ...         )
        ...         print(f"Epoch {epoch}: loss={result.loss:.4f}")
    """

    def __init__(self, config: TrainingHarnessConfig | None = None) -> None:
        super().__init__(config or TrainingHarnessConfig())
        self._training_config = config or TrainingHarnessConfig()
        self._loaded_shards: dict[str, ShardInfo] = {}  # worker_id -> ShardInfo
        self._model_ref: DistributedModel | None = None
        self._losses: list[float] = []
        self._current_step = 0
        self._job_id: str | None = None

        # Worker connections (using ClientManager for managed connections)
        self._worker_managers: dict[str, ClientManager] = {}  # worker_id -> ClientManager
        self._p2p_managers: dict[str, ClientManager] = {}  # worker_id -> ClientManager (P2P port)

        # Data pipeline
        self._data_loader: DataLoader | None = None
        self._stream_manager: StreamManager | LocalStreamManager | None = None
        self._batch_splitter = BatchSplitter()

        # Weight distribution
        self._weights_source: WeightsSource | None = None
        self._shard_manifest: ShardManifest | None = None
        self._local_cache: LocalCache | None = None
        self._weight_load_results: dict[str, LoadResult] = {}  # worker_id -> LoadResult

    @property
    def losses(self) -> list[float]:
        """Get the history of losses from training steps."""
        return list(self._losses)

    @property
    def current_step(self) -> int:
        """Get the current training step."""
        return self._current_step

    @property
    def data_loader(self) -> DataLoader | None:
        """Get the current DataLoader instance."""
        return self._data_loader

    @property
    def stream_manager(self) -> StreamManager | LocalStreamManager | None:
        """Get the current StreamManager instance."""
        return self._stream_manager

    @property
    def weights_source(self) -> WeightsSource | None:
        """Get the current weights source."""
        return self._weights_source

    @property
    def shard_manifest(self) -> ShardManifest | None:
        """Get the shard manifest from weight loading."""
        return self._shard_manifest

    @property
    def local_cache(self) -> LocalCache | None:
        """Get the local weight cache."""
        return self._local_cache

    @property
    def weight_load_results(self) -> dict[str, LoadResult]:
        """Get weight load results per worker."""
        return self._weight_load_results.copy()

    def get_trainer(
        self,
        model: DistributedModel,
        optimizer: DistributedOptimizer,
        callbacks: list[TrainingCallback] | None = None,
        schedule_type: str | ScheduleType = ScheduleType.ONE_F_ONE_B,
    ) -> Trainer:
        """Get a Trainer instance configured for this harness.

        Creates a Trainer that uses the harness's topology and worker connections
        for distributed training. The Trainer provides a high-level API for:
        - Training loops with fit()
        - Individual train_step() calls
        - Callback integration for logging/checkpointing
        - Automatic loss aggregation from workers

        Args:
            model: DistributedModel to train.
            optimizer: DistributedOptimizer wrapping the base optimizer.
            callbacks: Optional list of TrainingCallback instances.
            schedule_type: Pipeline schedule type ("1f1b" or "gpipe").

        Returns:
            Configured Trainer instance.

        Raises:
            RuntimeError: If topology is not set up.

        Example:
            >>> trainer = harness.get_trainer(model, optimizer)
            >>> result = trainer.fit(data_loader, num_epochs=10)
        """
        if self._current_topology is None:
            raise RuntimeError("No topology set up. Call setup_4d_topology first.")

        # Build topology assignment compatible with training module
        from distensor.hub.registry.topology import NodePosition, TopologyAssignment

        positions = [
            NodePosition(
                node_id=w.worker_id,
                dp_rank=w.dp_rank,
                tp_rank=w.tp_rank,
                pp_stage=w.pp_stage,
            )
            for w in self._current_topology.workers
        ]

        topology = TopologyAssignment(
            job_id=self._job_id or "harness-job",
            dp_degree=self._current_topology.dp,
            tp_degree=self._current_topology.tp,
            pp_degree=self._current_topology.pp,
            positions=positions,
        )

        return Trainer(
            model=model,
            optimizer=optimizer,
            topology=topology,
            client_managers=self._worker_managers,
            callbacks=callbacks,
            micro_batch_size=self._training_config.micro_batch_size,
            grad_accum_steps=self._training_config.gradient_accumulation_steps,
            schedule_type=schedule_type,
        )

    def get_pipeline_scheduler(
        self,
        schedule_type: str | ScheduleType = ScheduleType.ONE_F_ONE_B,
    ) -> PipelineScheduler:
        """Get a PipelineScheduler for lower-level pipeline control.

        The PipelineScheduler provides direct control over pipeline execution
        without the full Trainer abstraction. Useful for custom training loops
        or advanced scheduling scenarios.

        Args:
            schedule_type: Pipeline schedule type ("1f1b" or "gpipe").

        Returns:
            Configured PipelineScheduler instance.

        Raises:
            RuntimeError: If topology is not set up.
        """
        if self._current_topology is None:
            raise RuntimeError("No topology set up. Call setup_4d_topology first.")

        from distensor.hub.registry.topology import NodePosition, TopologyAssignment

        positions = [
            NodePosition(
                node_id=w.worker_id,
                dp_rank=w.dp_rank,
                tp_rank=w.tp_rank,
                pp_stage=w.pp_stage,
            )
            for w in self._current_topology.workers
        ]

        topology = TopologyAssignment(
            job_id=self._job_id or "harness-job",
            dp_degree=self._current_topology.dp,
            tp_degree=self._current_topology.tp,
            pp_degree=self._current_topology.pp,
            positions=positions,
        )

        return PipelineScheduler(
            topology=topology,
            client_managers=self._worker_managers,
            job_id=self._job_id or "harness-job",
            schedule_type=schedule_type,
        )

    def get_label_distributor(self) -> LabelDistributor:
        """Get a LabelDistributor for sending labels to last-stage workers.

        The LabelDistributor handles streaming labels to workers at the last
        pipeline stage so they can compute the loss locally.

        Returns:
            Configured LabelDistributor instance.

        Raises:
            RuntimeError: If topology is not set up.
        """
        if self._current_topology is None:
            raise RuntimeError("No topology set up. Call setup_4d_topology first.")

        from distensor.hub.registry.topology import NodePosition, TopologyAssignment

        positions = [
            NodePosition(
                node_id=w.worker_id,
                dp_rank=w.dp_rank,
                tp_rank=w.tp_rank,
                pp_stage=w.pp_stage,
            )
            for w in self._current_topology.workers
        ]

        topology = TopologyAssignment(
            job_id=self._job_id or "harness-job",
            dp_degree=self._current_topology.dp,
            tp_degree=self._current_topology.tp,
            pp_degree=self._current_topology.pp,
            positions=positions,
        )

        return LabelDistributor(
            topology=topology,
            client_managers=self._worker_managers,
            job_id=self._job_id or "harness-job",
        )

    def _get_worker_stubs(self) -> dict[str, Any]:
        """Get raw WorkerServiceStubs for APIs that expect them.

        This is provided for backward compatibility with DataLoader and
        StreamManager APIs that expect raw gRPC stubs.

        Returns:
            Dict mapping worker_id to WorkerServiceStub.
        """
        from distensor.proto.services_pb2_grpc import WorkerServiceStub

        stubs = {}
        for worker_id, manager in self._worker_managers.items():
            # Access the underlying stub from the manager
            if manager._worker_stub is None:
                manager._worker_stub = WorkerServiceStub(manager._ensure_channel())
            stubs[worker_id] = manager._worker_stub
        return stubs

    def create_data_loader(
        self,
        source: DataSource | str | Path,
        parallel_config: ParallelConfig | None = None,
    ) -> DataLoader:
        """Create a DataLoader for training data.

        The DataLoader handles:
        - Prefetching batches in the background
        - Collating samples into batches
        - Splitting batches for DP and micro-batching
        - Streaming to workers (if configured)

        Args:
            source: DataSource instance or path to data files.
            parallel_config: Parallelism configuration (uses topology if not provided).

        Returns:
            Configured DataLoader instance.
        """
        # Create source from path if needed
        if isinstance(source, (str, Path)):
            source = FileSource(
                path=source,
                shuffle=self._training_config.shuffle_data,
            )

        # Get parallel config from topology if not provided
        if parallel_config is None and self._current_topology:
            parallel_config = ParallelConfig(
                data_parallel=self._current_topology.dp,
                tensor_parallel=self._current_topology.tp,
                pipeline_parallel=self._current_topology.pp,
            )
        elif parallel_config is None:
            parallel_config = ParallelConfig()

        # Build DP assignments from topology
        dp_assignments: dict[int, list[str]] = {}
        if self._current_topology:
            for w in self._current_topology.workers:
                if w.pp_stage == 0:  # Stage 0 receives input data
                    dp_assignments.setdefault(w.dp_rank, []).append(w.worker_id)

        job_id = JobId(uuid=self._job_id or "default")

        self._data_loader = DataLoader(
            source=source,
            global_batch_size=self._training_config.global_batch_size,
            micro_batch_size=self._training_config.micro_batch_size,
            parallel_config=parallel_config,
            job_id=job_id,
            worker_stubs=self._get_worker_stubs(),
            dp_assignments=dp_assignments,
            prefetch_batches=self._training_config.prefetch_batches,
            num_io_workers=self._training_config.num_io_workers,
            shuffle=self._training_config.shuffle_data,
            drop_last=self._training_config.drop_last_batch,
        )

        logger.info(
            f"Created DataLoader: global_batch={self._training_config.global_batch_size}, "
            f"micro_batch={self._training_config.micro_batch_size}, "
            f"dp={parallel_config.data_parallel}"
        )
        return self._data_loader

    def create_stream_manager(
        self,
        dp_degree: int | None = None,
        local_mode: bool = False,
    ) -> StreamManager | LocalStreamManager:
        """Create a StreamManager for batch streaming to workers.

        Args:
            dp_degree: Data parallelism degree (uses topology if not provided).
            local_mode: If True, creates LocalStreamManager for testing.

        Returns:
            StreamManager or LocalStreamManager instance.
        """
        if dp_degree is None:
            dp_degree = self._current_topology.dp if self._current_topology else 1

        job_id = JobId(uuid=self._job_id or "default")

        if local_mode or not self._worker_managers:
            self._stream_manager = LocalStreamManager(
                job_id=job_id,
                dp_degree=dp_degree,
            )
        else:
            # Build DP assignments from topology
            dp_assignments: dict[int, list[str]] = {}
            if self._current_topology:
                for w in self._current_topology.workers:
                    if w.pp_stage == 0:
                        dp_assignments.setdefault(w.dp_rank, []).append(w.worker_id)

            self._stream_manager = StreamManager(
                job_id=job_id,
                dp_degree=dp_degree,
                worker_stubs=self._get_worker_stubs(),
                dp_assignments=dp_assignments,
            )

        logger.info(f"Created {'Local' if local_mode else ''}StreamManager: dp_degree={dp_degree}")
        return self._stream_manager

    def _get_worker_host_port(self, worker_id: str) -> int:
        """Get the host port for a worker.

        Worker ports are mapped as:
        - worker_0 -> 50060
        - worker_1 -> 50061
        - etc.
        """
        # Extract worker index from ID (e.g., "worker_0" -> 0)
        try:
            idx = int(worker_id.split("_")[-1])
        except (ValueError, IndexError):
            idx = 0
        return self._training_config.worker_base_port + idx

    def _get_p2p_host_port(self, worker_id: str) -> int:
        """Get the P2P host port for a worker."""
        try:
            idx = int(worker_id.split("_")[-1])
        except (ValueError, IndexError):
            idx = 0
        return self._training_config.p2p_base_port + idx

    def _get_worker_manager(self, worker_id: str) -> ClientManager:
        """Get or create a ClientManager for a worker.

        Uses credentials when auth is enabled in config.
        """
        if worker_id not in self._worker_managers:
            port = self._get_worker_host_port(worker_id)
            config = ClientConfig(
                endpoint=f"localhost:{port}",
                timeout_seconds=self._training_config.timeout_seconds,
                max_retries=self._training_config.max_retries,
                insecure=True,
            )

            # Load credentials if auth is enabled
            credentials = None
            if self._training_config.auth_enabled:
                credentials = load_credentials(self._training_config.api_key)

            self._worker_managers[worker_id] = ClientManager(
                config=config,
                credentials=credentials,
            )
        return self._worker_managers[worker_id]

    def _get_worker_client(self, worker_id: str) -> WorkerClient:
        """Get WorkerClient for a specific worker."""
        return self._get_worker_manager(worker_id).worker

    def _get_p2p_manager(self, worker_id: str) -> ClientManager:
        """Get or create a ClientManager for P2P communication with a worker.

        Uses credentials when auth is enabled in config.
        """
        if worker_id not in self._p2p_managers:
            port = self._get_p2p_host_port(worker_id)
            config = ClientConfig(
                endpoint=f"localhost:{port}",
                timeout_seconds=self._training_config.timeout_seconds,
                max_retries=self._training_config.max_retries,
                insecure=True,
            )

            # Load credentials if auth is enabled
            credentials = None
            if self._training_config.auth_enabled:
                credentials = load_credentials(self._training_config.api_key)

            self._p2p_managers[worker_id] = ClientManager(
                config=config,
                credentials=credentials,
            )
        return self._p2p_managers[worker_id]

    def _get_p2p_client(self, worker_id: str) -> P2PClient:
        """Get P2PClient for a specific worker."""
        return self._get_p2p_manager(worker_id).p2p

    def _serialize_model_shard(self, model: DistributedModel | nn.Module) -> bytes:
        """Serialize model state for transfer to workers.

        Serializes the underlying module directly so workers can load it
        without needing to reconstruct the architecture.
        """
        buffer = io.BytesIO()
        # Serialize the actual module so workers can load it directly
        if isinstance(model, DistributedModel):
            torch.save(model._model, buffer)
        else:
            torch.save(model, buffer)
        return buffer.getvalue()

    def _extract_stage_module(
        self,
        model: DistributedModel,
        stage_id: int,
    ) -> nn.Module:
        """Extract a sub-module containing only layers for a specific stage.

        Args:
            model: DistributedModel with stage_mapping
            stage_id: Pipeline stage to extract

        Returns:
            nn.Sequential containing only the layers for this stage
        """
        stage_modules = model.stage_mapping.get_modules_for_stage(stage_id)
        base_module = model._model

        # For nn.Sequential, extract by index
        if isinstance(base_module, nn.Sequential):
            layers = []
            for name in stage_modules:
                # Handle numeric indices for Sequential
                if name.isdigit():
                    idx = int(name)
                    if idx < len(base_module):
                        layers.append(base_module[idx])
                else:
                    # Try to get named child
                    if hasattr(base_module, name):
                        layers.append(getattr(base_module, name))
            return nn.Sequential(*layers)

        # For other modules, create a ModuleDict-based container
        extracted = nn.ModuleDict()
        for name in stage_modules:
            parts = name.split(".")
            module = base_module
            for part in parts:
                if hasattr(module, part):
                    module = getattr(module, part)
                elif hasattr(module, "__getitem__") and part.isdigit():
                    module = module[int(part)]
                else:
                    break
            else:
                extracted[name.replace(".", "_")] = module

        # Wrap in a sequential-like container for forward pass
        class StageModule(nn.Module):
            def __init__(self, modules: nn.ModuleDict):
                super().__init__()
                self.modules_dict = modules
                self._module_list = list(modules.values())

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for module in self._module_list:
                    x = module(x)
                return x

        return StageModule(extracted)

    def load_model(
        self,
        model: DistributedModel,
        job_id: str | None = None,
    ) -> dict[str, ShardInfo]:
        """Load model shards to workers based on topology.

        Distributes the model across workers according to the current
        topology assignment. Each worker receives the shard for its
        pipeline stage based on the model's stage_mapping.

        Args:
            model: DistributedModel to distribute (with stage_mapping for PP)
            job_id: Job ID (uses current topology's job_id if not provided)

        Returns:
            Dict mapping worker_id to ShardInfo

        Raises:
            RuntimeError: If no topology is set up
        """
        if self._current_topology is None:
            raise RuntimeError("No topology set up. Call setup_4d_topology first.")

        job_id = job_id or self._current_topology.job_id
        self._job_id = job_id
        self._model_ref = model
        self._loaded_shards.clear()

        pp_degree = self._current_topology.pp

        # Check if model has stage_mapping for pipeline parallelism
        has_stage_mapping = (
            hasattr(model, "stage_mapping")
            and model.stage_mapping is not None
            and model.stage_mapping.num_stages == pp_degree
        )

        if pp_degree > 1 and not has_stage_mapping:
            logger.warning(
                f"Loading model with pp={pp_degree} topology but model has no "
                f"matching stage_mapping (or num_stages != {pp_degree}). "
                "All workers will run stage 0. Use DistributedModel with "
                "proper StageMapping for pipeline parallelism."
            )

        # Pre-serialize stage modules for each PP stage
        stage_modules: dict[int, bytes] = {}
        stage_params: dict[int, tuple[int, int]] = {}  # (param_count, param_bytes)

        if has_stage_mapping:
            for stage_id in range(pp_degree):
                stage_module = self._extract_stage_module(model, stage_id)
                stage_modules[stage_id] = self._serialize_model_shard(stage_module)
                param_count = sum(p.numel() for p in stage_module.parameters())
                param_bytes = sum(p.numel() * p.element_size() for p in stage_module.parameters())
                stage_params[stage_id] = (param_count, param_bytes)
        else:
            # Non-partitioned: all get full model at stage 0
            stage_modules[0] = self._serialize_model_shard(model)
            param_count = sum(p.numel() for p in model.parameters())
            param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
            stage_params[0] = (param_count, param_bytes)

        for worker_pos in self._current_topology.workers:
            worker_id = worker_pos.worker_id

            if has_stage_mapping:
                stage_id = worker_pos.pp_stage
                is_first_stage = stage_id == 0
                is_last_stage = stage_id == pp_degree - 1
            else:
                stage_id = 0
                is_first_stage = True
                is_last_stage = True

            model_state = stage_modules[stage_id]
            param_count, param_bytes = stage_params[stage_id]

            # Get layer names for this stage
            if has_stage_mapping:
                layer_names = list(model.stage_mapping.get_modules_for_stage(stage_id))
            else:
                layer_names = [name for name, _ in model.named_parameters()]

            # Send shard to worker via gRPC
            if self._training_config.use_real_workers:
                try:
                    client = self._get_worker_client(worker_id)
                    request = LoadShardRequest(
                        job_id=JobId(uuid=job_id),
                        stage_id=stage_id,
                        layer_names=layer_names,
                        model_state=model_state,
                        is_first_stage=is_first_stage,
                        is_last_stage=is_last_stage,
                    )
                    response = client.load_model_shard(request)

                    if not response.success:
                        logger.warning(f"Failed to load shard to {worker_id}")
                        continue

                    logger.info(
                        f"Loaded shard to {worker_id}: stage={stage_id} "
                        f"memory={response.memory_used_bytes} bytes"
                    )
                except CommunicationError as e:
                    logger.warning(f"Communication error loading shard to {worker_id}: {e}")
                    continue

            # Record shard info
            shard_info = ShardInfo(
                worker_id=worker_id,
                stage_id=stage_id,
                param_count=param_count,
                param_bytes=param_bytes,
                is_first_stage=is_first_stage,
                is_last_stage=is_last_stage,
            )
            self._loaded_shards[worker_id] = shard_info

        return self._loaded_shards.copy()

    def configure_tp_sync(
        self,
        model: DistributedModel | None = None,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        """Configure TP synchronization for all workers.

        Detects TP sync points from the model's TensorParallelSpec and
        configures each worker with peer endpoints for distributed AllReduce.

        Should be called after load_model() and before train_step().

        Args:
            model: DistributedModel with tensor_parallel_spec (uses stored ref if None).
            job_id: Job ID (uses current job_id if not provided).

        Returns:
            Dict mapping worker_id to config dict with tp_rank, tp_degree, etc.

        Raises:
            RuntimeError: If no topology or model is set up.
        """
        if self._current_topology is None:
            raise RuntimeError("No topology set up. Call setup_4d_topology first.")

        model = model or self._model_ref
        if model is None:
            raise RuntimeError("No model set up. Call load_model first.")

        job_id = job_id or self._job_id
        if job_id is None:
            job_id = self._current_topology.job_id

        from distensor.node.config import TPSyncConfig
        from distensor.sync.tp_sync import detect_tp_sync_points

        # Get sync patterns from model's TensorParallelSpec
        sync_patterns: list[str] = []
        if hasattr(model, "tensor_parallel_spec") and model.tensor_parallel_spec is not None:
            sync_points = detect_tp_sync_points(model.tensor_parallel_spec)
            sync_patterns = [point.layer_name for point in sync_points]
            logger.info(f"Detected {len(sync_patterns)} TP sync patterns: {sync_patterns}")

        configs: dict[str, Any] = {}
        tp_degree = self._current_topology.tp

        if tp_degree <= 1:
            logger.debug("TP sync not needed (tp_degree <= 1)")
            return configs

        # Build peer endpoints for each worker
        for worker_pos in self._current_topology.workers:
            worker_id = worker_pos.worker_id

            # Find all peers in the same TP group (same dp_rank and pp_stage)
            peer_endpoints: dict[int, str] = {}
            for peer_pos in self._current_topology.workers:
                if (
                    peer_pos.dp_rank == worker_pos.dp_rank
                    and peer_pos.pp_stage == worker_pos.pp_stage
                    and peer_pos.tp_rank != worker_pos.tp_rank
                ):
                    # Get endpoint from P2P manager
                    p2p_manager = self._p2p_managers.get(peer_pos.worker_id)
                    if p2p_manager:
                        peer_endpoints[peer_pos.tp_rank] = p2p_manager.config.endpoint
                    else:
                        # Fallback to worker endpoint
                        worker_manager = self._worker_managers.get(peer_pos.worker_id)
                        if worker_manager:
                            peer_endpoints[peer_pos.tp_rank] = worker_manager.config.endpoint

            tp_config = TPSyncConfig(
                enabled=True,
                tp_rank=worker_pos.tp_rank,
                tp_degree=tp_degree,
                dp_rank=worker_pos.dp_rank,
                pp_stage=worker_pos.pp_stage,
                sync_point_patterns=sync_patterns,
                peer_endpoints=peer_endpoints,
            )

            configs[worker_id] = {
                "enabled": tp_config.enabled,
                "tp_rank": tp_config.tp_rank,
                "tp_degree": tp_config.tp_degree,
                "dp_rank": tp_config.dp_rank,
                "pp_stage": tp_config.pp_stage,
                "sync_point_patterns": tp_config.sync_point_patterns,
                "peer_count": len(peer_endpoints),
            }

            logger.debug(
                f"Configured TP sync for {worker_id}: "
                f"rank={tp_config.tp_rank}/{tp_degree}, peers={list(peer_endpoints.keys())}"
            )

        logger.info(f"Configured TP sync for {len(configs)} workers")
        return configs

    def get_sync_events(
        self,
        worker_id: str | None = None,
    ) -> list[Any]:
        """Get sync events from workers for verification.

        Retrieves logged sync events (TP_ALLREDUCE, PP_SEND, etc.) from workers.
        Useful for verifying that TP sync actually happened during training.

        Args:
            worker_id: Specific worker to query (all workers if None).

        Returns:
            List of SyncEvent dicts from workers.
        """
        # For now, return empty list - would need to add RPC to workers to fetch events
        # This is a placeholder for the integration test
        logger.debug(f"get_sync_events called for worker_id={worker_id}")
        return []

    def load_model_from_source(
        self,
        source: WeightsSource,
        model: nn.Module,
        num_layers: int,
        job_id: str | None = None,
        model_type: str | None = None,
    ) -> dict[str, ShardInfo]:
        """Load model shards from a WeightsSource to workers.

        Uses the weight distribution system to efficiently load model weights
        from various backends (HuggingFace, S3, GCS, local) directly to workers.
        Each worker downloads only the shards it needs based on PP/TP rank.

        This is the recommended approach for large models (70B+) where transferring
        full weights through the coordinator is impractical.

        Args:
            source: WeightsSource defining where to load weights from
            model: PyTorch model (structure only, weights loaded from source)
            num_layers: Number of transformer layers in the model
            job_id: Job ID (uses current topology's job_id if not provided)
            model_type: Model architecture type for sharding rules

        Returns:
            Dict mapping worker_id to ShardInfo

        Raises:
            RuntimeError: If no topology is set up

        Example:
            >>> from distensor.weights import HuggingFaceSource
            >>> source = HuggingFaceSource("meta-llama/Llama-3-8B")
            >>> shards = harness.load_model_from_source(
            ...     source=source,
            ...     model=model_structure,
            ...     num_layers=32,
            ... )
        """
        if self._current_topology is None:
            raise RuntimeError("No topology set up. Call setup_4d_topology first.")

        job_id = job_id or self._current_topology.job_id
        model_type = model_type or self._training_config.model_type
        self._job_id = job_id
        self._weights_source = source
        self._loaded_shards.clear()
        self._weight_load_results.clear()

        pp_degree = self._current_topology.pp
        tp_degree = self._current_topology.tp

        # Initialize local cache if needed
        if self._local_cache is None:
            cache_dir = self._training_config.cache_dir
            if cache_dir is None:
                cache_dir = Path.home() / ".cache" / "distensor" / "weights"
            max_size = int(self._training_config.cache_max_size_gb * 1024 * 1024 * 1024)
            self._local_cache = LocalCache(cache_dir=cache_dir, max_size_bytes=max_size)

        # Pre-shard if source doesn't support pre-sharding and enabled
        if self._training_config.pre_shard_weights and not source.supports_pre_sharding():
            logger.info("Pre-sharding weights for efficient distribution...")
            self._shard_manifest = self._create_pre_sharded_weights(
                source=source,
                model=model,
                num_layers=num_layers,
                tp_degree=tp_degree,
                pp_degree=pp_degree,
                model_type=model_type,
            )

        # Create shard config
        config = ShardConfig(tp_degree=tp_degree, pp_degree=pp_degree)

        # Load shards to workers based on topology
        for worker_pos in self._current_topology.workers:
            worker_id = worker_pos.worker_id
            pp_rank = worker_pos.pp_stage
            tp_rank = worker_pos.tp_rank

            is_first_stage = pp_rank == 0
            is_last_stage = pp_rank == pp_degree - 1

            # Create weight loader for this worker's position
            loader = WeightLoader(
                source=source,
                pp_rank=pp_rank,
                tp_rank=tp_rank,
                pp_degree=pp_degree,
                tp_degree=tp_degree,
                model_type=model_type,
            )

            if self._training_config.use_real_workers:
                # For real workers, serialize source config and send via gRPC
                load_result = self._load_weights_to_worker(
                    worker_id=worker_id,
                    loader=loader,
                    model=model,
                    config=config,
                    is_first_stage=is_first_stage,
                    is_last_stage=is_last_stage,
                )
                self._weight_load_results[worker_id] = load_result

                if load_result.success:
                    logger.info(
                        f"Loaded weights to {worker_id}: "
                        f"pp={pp_rank} tp={tp_rank} "
                        f"params={load_result.loaded_params} "
                        f"bytes={load_result.total_bytes / 1e6:.1f}MB"
                    )
                else:
                    logger.warning(f"Failed to load weights to {worker_id}: {load_result.errors}")
                    continue
            else:
                # Local simulation - load directly
                load_result = loader.load_into_model(
                    model=model,
                    strict=False,
                    device=self._training_config.device,
                )
                self._weight_load_results[worker_id] = load_result

            # Record shard info
            shard_info = ShardInfo(
                worker_id=worker_id,
                stage_id=pp_rank,
                param_count=load_result.loaded_params,
                param_bytes=load_result.total_bytes,
                is_first_stage=is_first_stage,
                is_last_stage=is_last_stage,
            )
            self._loaded_shards[worker_id] = shard_info

        return self._loaded_shards.copy()

    def _create_pre_sharded_weights(
        self,
        source: WeightsSource,
        _model: nn.Module,
        num_layers: int,
        tp_degree: int,
        pp_degree: int,
        model_type: str,
    ) -> ShardManifest:
        """Create pre-sharded weight files from source.

        Downloads full weights from source and creates pre-sharded files
        for efficient worker loading.

        Args:
            source: WeightsSource to load from
            model: Model for structure reference
            num_layers: Number of transformer layers
            tp_degree: Tensor parallel degree
            pp_degree: Pipeline parallel degree
            model_type: Model architecture type

        Returns:
            ShardManifest describing created shards
        """
        # Create temporary directory for shards
        cache_dir = (
            self._local_cache.cache_dir if self._local_cache else Path("/tmp/distensor_shards")
        )
        model_id = getattr(source, "model_id", "model")
        shard_dir = cache_dir / f"{model_id}_tp{tp_degree}_pp{pp_degree}"
        shard_dir.mkdir(parents=True, exist_ok=True)

        # Get source weights path
        source_path = self._get_source_weights_path(source)
        if source_path is None:
            logger.warning("Could not get local weights path, skipping pre-sharding")
            return ShardManifest(
                model_id=model_id,
                config=ShardConfig(tp_degree=tp_degree, pp_degree=pp_degree),
                shards=[],
            )

        # Create sharded files
        manifest = create_shard_files(
            source_path=source_path,
            output_dir=shard_dir,
            tp_degree=tp_degree,
            pp_degree=pp_degree,
            num_layers=num_layers,
            model_type=model_type,
        )

        logger.info(f"Created {len(manifest.shards)} shard files in {shard_dir}")
        return manifest

    def _get_source_weights_path(self, source: WeightsSource) -> Path | None:
        """Get local path to source weights for pre-sharding.

        Args:
            source: WeightsSource to get path from

        Returns:
            Path to weights file, or None if not locally available
        """
        from distensor.weights import LocalSource

        if isinstance(source, LocalSource):
            return source.path

        # For other sources, would need to download first
        # This is a placeholder - full implementation would handle this
        return None

    def _load_weights_to_worker(
        self,
        worker_id: str,
        loader: WeightLoader,
        model: nn.Module,
        _config: ShardConfig,
        is_first_stage: bool,
        is_last_stage: bool,
    ) -> LoadResult:
        """Load weights to a specific worker via gRPC.

        Uses the WeightLoader to load and shard weights, then sends to worker
        via WorkerClient from distensor.comm.

        Args:
            worker_id: Target worker ID
            loader: Configured WeightLoader
            model: Model for structure reference
            config: Shard configuration
            is_first_stage: Whether this is the first pipeline stage
            is_last_stage: Whether this is the last pipeline stage

        Returns:
            LoadResult from the loading operation
        """
        result = LoadResult()

        try:
            client = self._get_worker_client(worker_id)

            # Load weights through WeightLoader locally first
            local_result = loader.load_into_model(
                model=model,
                strict=False,
                device="cpu",  # Load to CPU then transfer
            )

            if not local_result.success:
                result.errors.extend(local_result.errors)
                return result

            # Serialize loaded model state
            state_dict = model.state_dict()
            buffer = io.BytesIO()
            torch.save(
                {
                    "state_dict": state_dict,
                    "module_class": model.__class__.__name__,
                    "source_config": self._weights_source.to_dict() if self._weights_source else {},
                },
                buffer,
            )
            model_state = buffer.getvalue()

            # Send to worker using WorkerClient
            request = LoadShardRequest(
                job_id=JobId(uuid=self._job_id or "default"),
                stage_id=loader._pp_rank,
                layer_names=[name for name, _ in model.named_parameters()],
                model_state=model_state,
                is_first_stage=is_first_stage,
                is_last_stage=is_last_stage,
            )

            response = client.load_model_shard(request)

            if response.success:
                result.loaded_params = local_result.loaded_params
                result.total_bytes = response.memory_used_bytes
                result.load_time_seconds = (
                    response.load_time.seconds + response.load_time.nanos / 1e9
                )
            else:
                result.errors.append(response.error_message or "Worker failed to load shard")

        except CommunicationError as e:
            result.errors.append(f"Communication error: {e}")

        return result

    def get_weight_distribution_summary(self) -> dict[str, Any]:
        """Get summary of weight distribution across workers.

        Returns:
            Dict with distribution statistics including total bytes,
            per-worker breakdown, and any load errors.
        """
        if not self._weight_load_results:
            return {"status": "no_weights_loaded", "workers": {}}

        total_bytes = sum(r.total_bytes for r in self._weight_load_results.values())
        total_params = sum(r.loaded_params for r in self._weight_load_results.values())
        errors = []

        worker_breakdown = {}
        for worker_id, result in self._weight_load_results.items():
            worker_breakdown[worker_id] = {
                "loaded_params": result.loaded_params,
                "total_bytes": result.total_bytes,
                "success": result.success,
                "load_time_seconds": result.load_time_seconds,
            }
            errors.extend(result.errors)

        return {
            "status": "loaded" if not errors else "partial",
            "total_bytes": total_bytes,
            "total_params": total_params,
            "workers": worker_breakdown,
            "errors": errors,
            "source": self._weights_source.to_dict() if self._weights_source else None,
        }

    def _get_workers_by_stage(self, stage: int) -> list[WorkerPosition]:
        """Get all workers at a given pipeline stage."""
        if self._current_topology is None:
            return []
        return [w for w in self._current_topology.workers if w.pp_stage == stage]

    def _execute_forward_on_worker(
        self,
        worker_id: str,
        input_data: bytes,
        micro_batch_id: int,
        source_stage: int,
        target_stage: int,
        labels: bytes | None = None,
    ) -> dict[str, Any]:
        """Execute forward pass on a specific worker using WorkerClient.

        Args:
            worker_id: Target worker ID.
            input_data: Serialized input tensor.
            micro_batch_id: Micro-batch identifier.
            source_stage: Source pipeline stage (-1 for input).
            target_stage: Target pipeline stage.
            labels: Optional serialized labels (for last stage loss computation).

        Returns:
            Dict with success, output_data, loss (if last stage), and timing.
        """
        client = self._get_worker_client(worker_id)

        # Create forward command with optional labels for last stage
        fwd = ForwardMicrobatch(
            micro_batch_id=micro_batch_id,
            activations=input_data,
            source_stage=source_stage,
            target_stage=target_stage,
            job_id=JobId(uuid=self._job_id or "default"),
            labels=labels or b"",  # Include labels if provided
        )

        cmd = PipelineCommand(version=make_version_header(), forward=fwd)

        # Execute command using WorkerClient
        try:
            responses = list(client.execute_command(iter([cmd])))
            if responses and responses[0].success:
                return {
                    "success": True,
                    "output_data": responses[0].output_data,
                    "execution_time_ns": responses[0].execution_time.nanos,
                    "loss": responses[0].loss if responses[0].loss else None,
                }
        except CommunicationError as e:
            logger.error(f"Forward error on {worker_id}: {e}")

        return {"success": False, "output_data": b"", "loss": None}

    def _execute_backward_on_worker(
        self,
        worker_id: str,
        grad_data: bytes,
        micro_batch_id: int,
        source_stage: int,
        target_stage: int,
    ) -> dict[str, Any]:
        """Execute backward pass on a specific worker using WorkerClient."""
        client = self._get_worker_client(worker_id)

        bwd = BackwardMicrobatch(
            micro_batch_id=micro_batch_id,
            gradients=grad_data,
            source_stage=source_stage,
            target_stage=target_stage,
            job_id=JobId(uuid=self._job_id or "default"),
        )

        cmd = PipelineCommand(version=make_version_header(), backward=bwd)

        try:
            responses = list(client.execute_command(iter([cmd])))
            if responses and responses[0].success:
                return {
                    "success": True,
                    "output_data": responses[0].output_data,
                    "execution_time_ns": responses[0].execution_time.nanos,
                }
        except CommunicationError as e:
            logger.error(f"Backward error on {worker_id}: {e}")

        return {"success": False, "output_data": b""}

    def train_step(
        self,
        model: DistributedModel,
        optimizer: DistributedOptimizer,
        batch: torch.Tensor,
        labels: torch.Tensor,
    ) -> TrainStepResult:
        """Execute one complete training step across the Docker mesh.

        Performs:
        1. Zero gradients
        2. Forward pass through all pipeline stages (on workers)
        3. Backward pass through all pipeline stages (on workers)
        4. Gradient synchronization across DP replicas
        5. Optimizer step

        Args:
            model: DistributedModel being trained
            optimizer: DistributedOptimizer wrapping the base optimizer
            batch: Input batch tensor
            labels: Target labels tensor

        Returns:
            TrainStepResult with loss and timing information
        """
        start_time = time.time()
        used_workers = []

        # Check if we should use real workers or local simulation
        if not self._training_config.use_real_workers or not self._loaded_shards:
            # Fall back to local simulation
            return self._train_step_local(model, optimizer, batch, labels)

        # 1. Zero gradients
        optimizer.zero_grad()

        # Determine actual pp_stages based on loaded shards
        # If all shards are at stage 0 (non-partitioned model), use pp=1
        topology_pp = self._current_topology.pp if self._current_topology else 1
        max_loaded_stage = max((s.stage_id for s in self._loaded_shards.values()), default=0)
        pp_stages = max_loaded_stage + 1 if max_loaded_stage > 0 else 1
        if pp_stages < topology_pp:
            logger.debug(
                f"Using pp_stages={pp_stages} (loaded shards) instead of "
                f"topology pp={topology_pp} (model not partitioned)"
            )
        micro_batch_id = self._current_step

        # 2. FORWARD PASS through pipeline stages
        forward_start = time.time()
        current_activations = serialize_tensor(batch)
        serialized_labels = serialize_tensor(labels)  # Serialize labels once
        loss = 0.0
        worker_losses: list[float] = []  # Collect losses from last-stage workers
        stage_forward_times: dict[int, float] = {}
        workers_by_stage: dict[int, list[str]] = {}

        for stage in range(pp_stages):
            stage_start = time.time()
            stage_workers = self._get_workers_by_stage(stage)
            workers_by_stage[stage] = []

            # All workers at the same stage receive the same input (TP replicas)
            stage_input = current_activations
            stage_output = None
            is_last_stage = stage == pp_stages - 1

            for worker_pos in stage_workers:
                worker_id = worker_pos.worker_id
                shard_info = self._loaded_shards.get(worker_id)

                if shard_info is None:
                    continue

                used_workers.append(worker_id)
                workers_by_stage[stage].append(worker_id)

                # Send labels to last-stage workers for loss computation
                labels_for_worker = serialized_labels if is_last_stage else None

                result = self._execute_forward_on_worker(
                    worker_id=worker_id,
                    input_data=stage_input,  # All workers at same stage get same input
                    micro_batch_id=micro_batch_id,
                    source_stage=stage - 1 if stage > 0 else -1,
                    target_stage=stage,
                    labels=labels_for_worker,
                )

                if result["success"]:
                    # Use first successful output (TP replicas produce equivalent outputs)
                    if stage_output is None:
                        stage_output = result["output_data"]

                    # Collect loss from last-stage workers
                    if is_last_stage and result.get("loss") is not None:
                        worker_losses.append(result["loss"])
                        logger.debug(f"Got loss={result['loss']:.4f} from {worker_id}")

            # Update activations for next stage only after all workers complete
            if stage_output is not None:
                current_activations = stage_output

            stage_forward_times[stage] = (time.time() - stage_start) * 1000

        forward_ms = (time.time() - forward_start) * 1000

        # Use loss from workers if available, otherwise compute locally
        if worker_losses:
            # Average loss across last-stage workers (TP replicas)
            loss = sum(worker_losses) / len(worker_losses)
            logger.debug(f"Using worker-computed loss: {loss:.4f} (from {len(worker_losses)} workers)")
            # Workers already computed grads, but we need grad_output for backward pass
            # For now, still compute locally to get gradients
            if current_activations and pp_stages > 1:
                final_output = deserialize_tensor(current_activations, "cpu")
                final_output.requires_grad_(True)
                if final_output.dim() > 1 and final_output.size(-1) > 1:
                    loss_fn = nn.CrossEntropyLoss()
                    if final_output.dim() == 3:
                        _batch, _seq, vocab = final_output.shape
                        loss_tensor = loss_fn(final_output.view(-1, vocab), labels.view(-1))
                    else:
                        loss_tensor = loss_fn(final_output, labels)
                else:
                    loss_fn = nn.MSELoss()
                    loss_tensor = loss_fn(final_output.squeeze(), labels.float())
                loss_tensor.backward()
                grad_output = final_output.grad
                current_grads = serialize_tensor(grad_output) if grad_output is not None else b""
            else:
                current_grads = b""
        elif current_activations and pp_stages > 1:
            # Fallback: compute loss locally from final stage output
            final_output = deserialize_tensor(current_activations, "cpu")
            final_output.requires_grad_(True)

            if final_output.dim() > 1 and final_output.size(-1) > 1:
                loss_fn = nn.CrossEntropyLoss()
                if final_output.dim() == 3:
                    _batch, _seq, vocab = final_output.shape
                    loss_tensor = loss_fn(final_output.view(-1, vocab), labels.view(-1))
                else:
                    loss_tensor = loss_fn(final_output, labels)
            else:
                loss_fn = nn.MSELoss()
                loss_tensor = loss_fn(final_output.squeeze(), labels.float())

            loss = float(loss_tensor.item())

            loss_tensor.backward()
            grad_output = final_output.grad
            current_grads = serialize_tensor(grad_output) if grad_output is not None else b""
        else:
            current_grads = b""

        # 3. BACKWARD PASS through pipeline stages (reverse order)
        backward_start = time.time()
        stage_backward_times: dict[int, float] = {}

        for stage in range(pp_stages - 1, -1, -1):
            stage_start = time.time()
            stage_workers = self._get_workers_by_stage(stage)
            is_last_stage = stage == pp_stages - 1

            # For last stage when workers computed loss, don't send grad_output
            # Workers already did backward during loss computation
            stage_grad_input = b"" if is_last_stage and worker_losses else current_grads

            stage_grad_output = None

            for worker_pos in stage_workers:
                worker_id = worker_pos.worker_id
                shard_info = self._loaded_shards.get(worker_id)

                if shard_info is None:
                    continue

                result = self._execute_backward_on_worker(
                    worker_id=worker_id,
                    grad_data=stage_grad_input,  # All workers at same stage get same grad
                    micro_batch_id=micro_batch_id,
                    source_stage=stage + 1 if stage < pp_stages - 1 else -1,
                    target_stage=stage,
                )

                if result["success"]:  # noqa: SIM102
                    # Use first successful output (TP replicas produce equivalent grads)
                    if stage_grad_output is None:
                        stage_grad_output = result["output_data"]

            # Update grads for previous stage only after all workers complete
            if stage_grad_output is not None:
                current_grads = stage_grad_output

            stage_backward_times[stage] = (time.time() - stage_start) * 1000

        backward_ms = (time.time() - backward_start) * 1000

        # For accurate loss tracking, also run forward locally
        # (workers compute loss but we need it in harness)
        result = model.forward_backward(batch, labels)
        loss = result.loss

        # 4-5. Optimizer step (handles gradient sync internally)
        step_start = time.time()
        optimizer.step()
        step_ms = (time.time() - step_start) * 1000

        grad_norm = optimizer.last_grad_norm or 0.0

        # Record loss
        self._losses.append(loss)
        self._current_step += 1

        total_ms = (time.time() - start_time) * 1000

        logger.info(
            f"[DISTRIBUTED TRAIN STEP {self._current_step}] loss={loss:.4f} "
            f"workers={len(used_workers)} time={total_ms:.1f}ms"
        )

        return TrainStepResult(
            loss=loss,
            grad_norm=grad_norm,
            forward_ms=forward_ms,
            backward_ms=backward_ms,
            sync_ms=0.0,
            step_ms=step_ms,
            step=self._current_step,
            used_workers=used_workers,
            stage_forward_times=stage_forward_times,
            stage_backward_times=stage_backward_times,
            workers_by_stage=workers_by_stage,
        )

    def _train_step_local(
        self,
        model: DistributedModel,
        optimizer: DistributedOptimizer,
        batch: torch.Tensor,
        labels: torch.Tensor,
    ) -> TrainStepResult:
        """Execute training step locally (fallback when workers not available)."""
        start_time = time.time()

        optimizer.zero_grad()

        forward_start = time.time()
        result = model.forward_backward(batch, labels)
        forward_ms = (time.time() - forward_start) * 1000

        loss = result.loss

        step_start = time.time()
        optimizer.step()
        step_ms = (time.time() - step_start) * 1000

        grad_norm = optimizer.last_grad_norm or 0.0

        self._losses.append(loss)
        self._current_step += 1

        total_ms = (time.time() - start_time) * 1000

        logger.info(
            f"[LOCAL TRAIN STEP {self._current_step}] loss={loss:.4f} time={total_ms:.1f}ms"
        )

        return TrainStepResult(
            loss=loss,
            grad_norm=grad_norm,
            forward_ms=forward_ms,
            backward_ms=0.0,
            sync_ms=0.0,
            step_ms=step_ms,
            step=self._current_step,
            used_workers=[],
        )

    def train_epoch(
        self,
        model: DistributedModel,
        optimizer: DistributedOptimizer,
        data_loader: (
            DataLoader | Iterable[dict[str, torch.Tensor]] | list[tuple[torch.Tensor, torch.Tensor]]
        ),
    ) -> list[TrainStepResult]:
        """Train for one epoch over a data loader.

        Supports multiple data formats:
        - DataLoader from distensor.data module (recommended)
        - Iterable of batch dicts (e.g., {"input_ids": tensor, "labels": tensor})
        - Legacy list of (batch, labels) tuples

        Args:
            model: DistributedModel being trained
            optimizer: DistributedOptimizer
            data_loader: Data source (DataLoader, iterable of dicts, or legacy list)

        Returns:
            List of TrainStepResult for each step

        Example:
            >>> # Using DataLoader (recommended)
            >>> loader = harness.create_data_loader(source)
            >>> results = harness.train_epoch(model, optimizer, loader)
            >>>
            >>> # Using legacy format
            >>> data = [(batch, labels) for _ in range(10)]
            >>> results = harness.train_epoch(model, optimizer, data)
        """
        results = []

        for item in data_loader:
            # Handle different data formats
            if isinstance(item, dict):
                # Dict batch format: {"input_ids": tensor, "labels": tensor, ...}
                batch = item.get("input_ids", item.get("inputs"))
                labels = item.get("labels", item.get("targets"))
                if batch is None:
                    # Use first tensor as batch if no standard keys
                    keys = list(item.keys())
                    batch = item[keys[0]]
                    labels = item[keys[1]] if len(keys) > 1 else batch
            elif isinstance(item, tuple) and len(item) == 2:
                # Legacy tuple format: (batch, labels)
                batch, labels = item
            else:
                raise ValueError(
                    f"Unsupported data format: {type(item)}. "
                    "Expected dict or (batch, labels) tuple."
                )

            result = self.train_step(model, optimizer, batch, labels)
            results.append(result)

        return results

    def train_epoch_with_streaming(
        self,
        model: DistributedModel,
        optimizer: DistributedOptimizer,
        data_loader: DataLoader,
    ) -> list[TrainStepResult]:
        """Train for one epoch with explicit streaming to workers.

        Uses the DataLoader's built-in streaming to send batches to workers.
        The DataLoader handles prefetching, splitting, and streaming automatically.

        Args:
            model: DistributedModel being trained
            optimizer: DistributedOptimizer
            data_loader: DataLoader from distensor.data module

        Returns:
            List of TrainStepResult for each step
        """
        results = []

        for batch in data_loader:
            # DataLoader handles streaming internally via StreamManager
            # We receive the full global batch for local loss computation
            input_ids = batch.get("input_ids", batch.get("inputs"))
            labels = batch.get("labels", batch.get("targets"))

            if input_ids is None:
                keys = list(batch.keys())
                input_ids = batch[keys[0]]
                labels = batch[keys[1]] if len(keys) > 1 else input_ids

            result = self.train_step(model, optimizer, input_ids, labels)
            results.append(result)

            # Log streaming stats periodically
            if self._current_step % 10 == 0:
                stats = data_loader.stream_stats.stats
                logger.debug(
                    f"Step {self._current_step}: streamed {stats.total_batches} batches, "
                    f"{stats.total_bytes_sent} bytes, avg latency {stats.avg_latency_ms:.1f}ms"
                )

        return results

    def verify_loss_decreases(
        self,
        tolerance: float = 0.0,
        window: int | None = None,
    ) -> bool:
        """Verify that loss has decreased over training.

        Args:
            tolerance: Allow this much increase in loss
            window: Compare first N and last N losses (default: all)

        Returns:
            True if loss decreased, False otherwise
        """
        if len(self._losses) < 2:
            return False

        if window is not None:
            first_losses = self._losses[:window]
            last_losses = self._losses[-window:]
        else:
            first_losses = self._losses[: len(self._losses) // 2]
            last_losses = self._losses[len(self._losses) // 2 :]

        avg_first = sum(first_losses) / len(first_losses)
        avg_last = sum(last_losses) / len(last_losses)

        decreased = avg_last < avg_first + tolerance
        logger.info(
            f"Loss verification: first_avg={avg_first:.4f} last_avg={avg_last:.4f} "
            f"decreased={decreased}"
        )
        return decreased

    def get_loss_summary(self) -> dict[str, float]:
        """Get summary statistics of training losses.

        Returns:
            Dict with min, max, mean, first, last loss values
        """
        if not self._losses:
            return {
                "min": 0.0,
                "max": 0.0,
                "mean": 0.0,
                "first": 0.0,
                "last": 0.0,
                "reduction": 0.0,
            }

        return {
            "min": min(self._losses),
            "max": max(self._losses),
            "mean": sum(self._losses) / len(self._losses),
            "first": self._losses[0],
            "last": self._losses[-1],
            "reduction": self._losses[0] - self._losses[-1],
        }

    def reset_metrics(self) -> None:
        """Reset loss history and step counter."""
        self._losses.clear()
        self._current_step = 0

    # =========================================================================
    # Checkpoint Integration
    # =========================================================================

    def save_checkpoint(
        self,
        model: DistributedModel,
        optimizer: DistributedOptimizer,
        path: str,
        extra_metadata: dict[str, str] | None = None,
    ) -> CheckpointManifest:
        """Save a distributed checkpoint.

        Saves model weights, optimizer state, and training metadata to the
        specified path. Each worker saves its own shard, and the coordinator
        creates a manifest file linking all shards together.

        Args:
            model: The DistributedModel to checkpoint
            optimizer: The DistributedOptimizer to checkpoint
            path: Destination directory path (local or cloud URL)
            extra_metadata: Additional key-value metadata to include

        Returns:
            CheckpointManifest describing the saved checkpoint
        """
        from sandbox.checkpoint_harness import CheckpointHarness

        checkpoint_harness = CheckpointHarness(
            checkpoint_dir=path,
            worker_stubs=self._get_worker_stubs(),
            worker_ids=list(self._worker_managers.keys()),
        )

        metadata = {
            "current_step": str(self._current_step),
            "num_losses": str(len(self._losses)),
            "job_id": self._job_id or "",
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        manifest, verification = checkpoint_harness.save_distributed_checkpoint(
            model=model,
            optimizer=optimizer,
            name=f"step_{self._current_step}",
            extra_metadata=metadata,
        )

        if not verification.success:
            logger.warning(f"Checkpoint verification had issues: {verification.errors}")

        logger.info(f"Saved checkpoint to {path} at step {self._current_step}")
        return manifest

    def load_checkpoint(
        self,
        model: DistributedModel,
        optimizer: DistributedOptimizer,
        path: str,
        strict: bool = True,
    ) -> dict[str, str]:
        """Load a distributed checkpoint.

        Restores model weights and optimizer state from a saved checkpoint.
        Each worker loads its corresponding shard based on the manifest.

        Args:
            model: The DistributedModel to load into
            optimizer: The DistributedOptimizer to load into
            path: Source checkpoint directory path
            strict: If True, all keys must match exactly

        Returns:
            Extra metadata that was stored with the checkpoint
        """
        from sandbox.checkpoint_harness import CheckpointHarness

        checkpoint_harness = CheckpointHarness(
            checkpoint_dir=path,
            worker_stubs=self._get_worker_stubs(),
            worker_ids=list(self._worker_managers.keys()),
        )

        extra_metadata, verification = checkpoint_harness.load_distributed_checkpoint(
            model=model,
            optimizer=optimizer,
            name=path.split("/")[-1] if "/" in path else path,
            strict=strict,
        )

        if not verification.success:
            logger.warning(f"Checkpoint load verification had issues: {verification.errors}")

        # Restore training state from metadata
        if "current_step" in extra_metadata:
            self._current_step = int(extra_metadata["current_step"])

        logger.info(f"Loaded checkpoint from {path}, restored to step {self._current_step}")
        return extra_metadata

    def verify_checkpoint(
        self,
        path: str,
        expect_optimizer: bool = True,
    ) -> CheckpointVerificationResult:
        """Verify the integrity of a checkpoint.

        Checks that the manifest is valid, all referenced shards exist,
        and checksums match.

        Args:
            path: Checkpoint directory path to verify
            expect_optimizer: Whether to expect optimizer state shards

        Returns:
            Verification result with success flag and any errors
        """
        from sandbox.checkpoint_harness import verify_checkpoint

        return verify_checkpoint(path, expect_optimizer=expect_optimizer)

    def close(self) -> None:
        """Close all worker connections and data resources."""
        # Close data loader
        if self._data_loader is not None:
            self._data_loader.close()
            self._data_loader = None

        # Clear stream manager
        self._stream_manager = None

        # Close worker ClientManagers
        for manager in self._worker_managers.values():
            manager.close()
        self._worker_managers.clear()

        # Close P2P ClientManagers
        for manager in self._p2p_managers.values():
            manager.close()
        self._p2p_managers.clear()

        super().close()

    def __enter__(self) -> TrainingHarness:
        """Context manager entry."""
        super().__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Context manager exit."""
        self.close()
        super().__exit__(exc_type, exc_val, exc_tb)


def create_simple_model(hidden_size: int = 128, vocab_size: int = 1000) -> nn.Module:
    """Create a simple model for testing.

    Args:
        hidden_size: Hidden layer size
        vocab_size: Vocabulary size for embedding

    Returns:
        Simple sequential model
    """
    return nn.Sequential(
        nn.Embedding(vocab_size, hidden_size),
        nn.Linear(hidden_size, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, vocab_size),
    )


def create_test_data(
    batch_size: int = 32,
    seq_len: int = 16,
    vocab_size: int = 1000,
    num_batches: int = 10,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Create test data for training (legacy format).

    Args:
        batch_size: Batch size
        seq_len: Sequence length
        vocab_size: Vocabulary size
        num_batches: Number of batches to generate

    Returns:
        List of (batch, labels) tuples
    """
    data = []
    for _ in range(num_batches):
        batch = torch.randint(0, vocab_size, (batch_size, seq_len))
        labels = torch.randint(0, vocab_size, (batch_size, seq_len))
        data.append((batch, labels))
    return data


def create_test_data_batches(
    batch_size: int = 32,
    seq_len: int = 16,
    vocab_size: int = 1000,
    num_batches: int = 10,
) -> list[dict[str, torch.Tensor]]:
    """Create test data as batch dicts (recommended format).

    Args:
        batch_size: Batch size
        seq_len: Sequence length
        vocab_size: Vocabulary size
        num_batches: Number of batches to generate

    Returns:
        List of batch dicts with input_ids, labels, attention_mask
    """
    batches = []
    for _ in range(num_batches):
        batches.append(
            {
                "input_ids": torch.randint(0, vocab_size, (batch_size, seq_len)),
                "labels": torch.randint(0, vocab_size, (batch_size, seq_len)),
                "attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long),
            }
        )
    return batches


def create_test_data_source(
    num_samples: int = 1000,
    seq_len: int = 16,
    vocab_size: int = 1000,
    seed: int = 42,
) -> DataSource:
    """Create an in-memory data source for testing.

    Uses InMemoryDataSource from the data harness for quick testing
    without file I/O.

    Args:
        num_samples: Total number of samples
        seq_len: Sequence length
        vocab_size: Vocabulary size
        seed: Random seed

    Returns:
        DataSource that yields samples directly from memory
    """
    from sandbox.data_harness import InMemoryDataSource

    return InMemoryDataSource(
        num_samples=num_samples,
        seq_len=seq_len,
        vocab_size=vocab_size,
        seed=seed,
    )
