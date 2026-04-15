"""High-level training orchestrator.

Provides the main Trainer class that coordinates distributed training
across worker nodes, integrating model distribution, data loading,
pipeline execution, and checkpointing.
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from distensor.comm import ClientConfig, ClientManager, client_config_for_hub
from distensor.core.exceptions import ConfigurationError, TrainingError
from distensor.data import BatchSplitter
from distensor.hub.registry.topology import format_dp_replicas, format_topology_assignment
from distensor.proto import (
    AssignTopologyRequest,
    JobId,
    ListNodesRequest,
    ParallelismConfig,
)
from distensor.training.hooks import TrainingCallback, TrainingState
from distensor.training.inputs import _validate_dict_batch as _inputs_validate_dict_batch
from distensor.training.inputs import split_batch_across_dp
from distensor.training.loss import DEFAULT_LOSS_CONFIG, LossConfig
from distensor.training.optimizer_step import distributed_optimizer_step
from distensor.training.scheduler import PipelineScheduler

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from distensor.checkpoint import CheckpointManifest
    from distensor.core.config import InputShardingPolicy
    from distensor.data import DataLoader
    from distensor.hub.registry.topology import TopologyAssignment
    from distensor.nn import DistributedModel
    from distensor.optim import DistributedOptimizer
    from distensor.training.plan import ExecutionPlan
    from distensor.training.preflight import PreflightReport

logger = logging.getLogger(__name__)


def _split_batch_across_dp(
    batch: torch.Tensor,
    labels: torch.Tensor,
    dp_degree: int,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Split a tensor batch and labels across DP replicas.

    This is a backward-compatible wrapper used by tests and older call sites.
    """
    return split_batch_across_dp(batch, labels, dp_degree)


@dataclass
class StepResult:
    """Result from a single training step.

    Attributes:
        loss: Aggregated loss value.
        grad_norm: Gradient norm (before clipping).
        forward_ms: Forward pass time in milliseconds.
        backward_ms: Backward pass time in milliseconds.
        sync_ms: Gradient sync time in milliseconds.
        step_ms: Optimizer step time in milliseconds.
        step: Current step number.
        micro_batch_losses: Per micro-batch losses.
        used_workers: Workers that participated in this step.

    Example:
        >>> from distensor.training.trainer import StepResult
        >>> result = StepResult(loss=1.0, step=1)
        >>> result.is_valid()
        True
    """

    loss: float
    grad_norm: float = 0.0
    forward_ms: float = 0.0
    backward_ms: float = 0.0
    sync_ms: float = 0.0
    step_ms: float = 0.0
    step: int = 0
    micro_batch_losses: list[float] = field(default_factory=list)
    used_workers: list[str] = field(default_factory=list)

    def is_valid(self) -> bool:
        """Check if loss and gradient norm are valid (not NaN/Inf).

        Example:
            >>> from distensor.training.trainer import StepResult
            >>> StepResult(loss=1.0).is_valid()
            True
        """
        import math

        return not (
            math.isnan(self.loss)
            or math.isinf(self.loss)
            or math.isnan(self.grad_norm)
            or math.isinf(self.grad_norm)
        )


@dataclass
class TrainingResult:
    """Result from a complete training run.

    Attributes:
        final_loss: Final loss value.
        total_steps: Total steps completed.
        total_epochs: Total epochs completed.
        elapsed_seconds: Total training time.
        loss_history: Loss values per step.
        best_loss: Best loss achieved.
        best_step: Step with best loss.

    Example:
        >>> from distensor.training.trainer import TrainingResult
        >>> result = TrainingResult(final_loss=0.5, total_steps=10, total_epochs=1)
        >>> result.best_loss
        inf
    """

    final_loss: float
    total_steps: int = 0
    total_epochs: int = 0
    elapsed_seconds: float = 0.0
    loss_history: list[float] = field(default_factory=list)
    best_loss: float = float("inf")
    best_step: int = 0


class Trainer:
    """High-level training orchestrator for distributed training.

    Coordinates all aspects of distributed training:
    - Worker connections and topology management
    - Model shard distribution
    - Data loading and streaming
    - Pipeline schedule execution
    - Gradient synchronization
    - Checkpointing

    Args:
        model: DistributedModel to train.
        optimizer: DistributedOptimizer for parameter updates.
        hub_endpoint: Hub gRPC endpoint (e.g., "localhost:50051").
        topology: Pre-configured topology (optional, fetched from hub if not provided).
        callbacks: List of training callbacks.
        micro_batch_size: Micro-batch size for pipeline parallelism.
        gradient_accumulation_steps: Number of micro-batches before optimizer step.
        preflight_comm_viz_max_workers: Maximum workers to render explicitly (per-worker)
            in preflight/dry-run visualizations.

    Example:
        >>> trainer = Trainer(
        ...     model=dist_model,
        ...     optimizer=optimizer,
        ...     hub_endpoint="localhost:50051",
        ... )
        >>> result = trainer.run(data_loader, epochs=10)
        >>> print(f"Final loss: {result.final_loss:.4f}")

        # Or step-by-step:
        >>> for batch in data_loader:
        ...     result = trainer.train_step(batch["input_ids"], batch["labels"])
        ...     print(f"Loss: {result.loss:.4f}")
    """

    def __init__(
        self,
        model: DistributedModel,
        optimizer: DistributedOptimizer,
        hub_endpoint: str | None = None,
        job_id: str | None = None,
        topology: TopologyAssignment | None = None,
        node_endpoints: dict[str, dict[str, str]] | None = None,
        callbacks: list[TrainingCallback] | None = None,
        micro_batch_size: int = 8,
        gradient_accumulation_steps: int = 1,
        *,
        preflight_comm_viz_max_workers: int = 64,
    ) -> None:
        self._model = model
        self._optimizer = optimizer
        self._hub_endpoint = hub_endpoint
        self._topology = topology
        self._node_endpoints: dict[str, dict[str, str]] = dict(node_endpoints or {})
        self._callbacks = callbacks or []
        self._micro_batch_size = micro_batch_size
        self._grad_accum_steps = gradient_accumulation_steps
        self._preflight_comm_viz_max_workers = preflight_comm_viz_max_workers
        self._preflight_report = None
        self._preflight_candidate_ids: list[str] | None = None

        # State
        self._current_step = 0
        self._current_epoch = 0
        self._losses: list[float] = []
        self._best_loss = float("inf")
        self._best_step = 0
        self._is_training = False
        self._job_id: str | None = job_id

        # Worker connections
        self._client_managers: dict[str, ClientManager] = {}
        self._schedulers: dict[int, PipelineScheduler] = {}
        self._batch_splitter = BatchSplitter()

        # Node endpoints: node_id -> {"compute": endpoint, "p2p": p2p_endpoint}
        self._node_endpoints: dict[str, dict[str, str]] = {}

        # Compiled execution plan (cached after first compile)
        self._execution_plan: ExecutionPlan | None = None

        # Validate configuration
        self._validate_config()

    def _validate_config(self) -> None:
        """Validate trainer configuration."""
        if self._hub_endpoint is None and self._topology is None:
            raise ConfigurationError(
                "Either hub_endpoint or topology must be provided",
                {"hub_endpoint": self._hub_endpoint, "topology": self._topology},
            )

    def _get_input_policy(self) -> InputShardingPolicy:
        """Get the input sharding policy from model config or default."""
        if self._execution_plan is not None:
            return self._execution_plan.input_policy
        cfg = self._model.parallel_config
        return cfg.get_input_policy()

    def _compile_execution_plan(self) -> ExecutionPlan:
        """Compile or return cached execution plan.

        Returns:
            Compiled ExecutionPlan for this training job.
        """
        if self._execution_plan is not None:
            return self._execution_plan

        from distensor.training.compiler import compile_execution_plan, topology_from_assignment

        if self._topology is None:
            raise ConfigurationError(
                "Cannot compile execution plan without topology",
                {},
            )

        job_id = self._job_id or str(uuid.uuid4())
        worker_topology = topology_from_assignment(self._topology)

        self._execution_plan = compile_execution_plan(
            job_id=job_id,
            topology=worker_topology,
            parallel_config=self._model.parallel_config,
            micro_batch_size=self._micro_batch_size,
            grad_accum_steps=self._grad_accum_steps,
        )
        logger.info(f"Compiled execution plan: {self._execution_plan}")
        return self._execution_plan

    def _get_hub_manager(self) -> ClientManager:
        """Get a ClientManager connected to the hub.

        TLS is enabled automatically when ``DISTENSOR_HUB_TLS=1`` (or
        ``DISTENSOR_HUB_TLS_CA`` is set) in the environment, so the
        trainer matches the worker side without callers having to
        pass any extra config.
        """
        if self._hub_endpoint is None:
            raise ConfigurationError("hub_endpoint is required for hub operations", {})
        return ClientManager(client_config_for_hub(self._hub_endpoint))

    @contextmanager
    def _managed_hub(self) -> Iterator[ClientManager]:
        hub = self._get_hub_manager()
        try:
            yield hub
        finally:
            hub.close()

    def _merge_node_endpoints(self, resp: Any) -> None:
        """Merge ListNodesResponse endpoints into the local node map."""
        for n in getattr(resp, "nodes", []):
            if n.node_id and n.endpoint:
                self._node_endpoints[n.node_id] = {
                    "compute": n.endpoint,
                    "p2p": getattr(n, "p2p_endpoint", ""),
                }

    def _refresh_node_endpoints(self) -> None:
        """Fetch node endpoints from hub MeshService and merge into local map."""
        with self._managed_hub() as hub:
            self._merge_node_endpoints(hub.mesh.list_nodes(ListNodesRequest()))

    def preflight(
        self,
        *,
        measure_mesh: bool = False,
        probe_payload_bytes: int = 1024,
        probe_trials: int = 3,
    ) -> PreflightReport:
        """Run a dry-run preflight without assigning workers.

        This performs a control-plane capacity check against the hub and returns a
        deterministic candidate worker set along with an expected comm-pattern
        visualization for DP/TP/PP flows and collectives.

        Args:
            measure_mesh: If True, also measure network topology (latency/bandwidth)
                between candidate workers using hub's MeasureTopology RPC.
            probe_payload_bytes: Payload size for network probes (default 1024).
            probe_trials: Number of probe trials per link (default 3).

        Returns:
            PreflightReport describing candidate workers and comm patterns.

        Raises:
            ConfigurationError: If hub_endpoint is missing or not enough nodes are registered.

        Example:
            >>> from distensor.training import Trainer
            >>> report = Trainer(model, optimizer, hub_endpoint="localhost:50051").preflight()
            >>> report.required_workers >= 1
            True
        """
        from distensor.sync.groups import WorkerTopology
        from distensor.sync.visualization import visualize_comm_pattern
        from distensor.training.preflight import PreflightReport

        if self._hub_endpoint is None and self._topology is None:
            raise ConfigurationError("hub_endpoint or topology is required for preflight", {})

        cfg = self._model.parallel_config
        stage_mapping = getattr(self._model, "stage_mapping", None)
        tp_spec = getattr(self._model, "tensor_parallel_spec", None)
        required = cfg.total_workers

        if self._job_id is None:
            self._job_id = str(uuid.uuid4())

        if self._topology is not None:
            # Topology is already assigned (or externally provided); preflight is informational.
            from distensor.training.compiler import topology_from_assignment

            topo = topology_from_assignment(self._topology)
            candidate_ids = [p.worker_id for p in topo.positions]
        else:
            with self._managed_hub() as hub:
                self._merge_node_endpoints(hub.mesh.list_nodes(ListNodesRequest()))

            node_ids = sorted(self._node_endpoints.keys())
            if len(node_ids) < required:
                raise ConfigurationError(
                    f"Not enough nodes registered: need {required}, have {len(node_ids)}",
                    {"required": required, "available": len(node_ids)},
                )
            candidate_ids = node_ids[:required]
            topo = WorkerTopology.from_worker_ids(candidate_ids, cfg)

        # Determine PP boundary semantics from plan or defaults.
        pp_semantics = None
        if self._execution_plan is not None:
            pp_semantics = self._execution_plan.invariants.pp_boundary_semantics

        viz = visualize_comm_pattern(
            topo,
            stage_mapping=stage_mapping,
            tp_spec=tp_spec,
            pp_boundary_semantics=pp_semantics,
            max_workers_explicit=self._preflight_comm_viz_max_workers,
        )

        # Optionally measure mesh topology
        mesh_topology = None
        graphviz_dot = ""

        if measure_mesh and self._hub_endpoint is not None:
            from distensor.mesh.visualization import MeshTopologySnapshot, generate_mesh_dot
            from distensor.proto import MeasureTopologyRequest

            try:
                with self._managed_hub() as hub:
                    resp = hub.mesh.measure_topology(
                        MeasureTopologyRequest(
                            worker_ids=candidate_ids,
                            payload_bytes=probe_payload_bytes,
                            trials=probe_trials,
                        )
                    )
                    if resp.success and resp.topology:
                        mesh_topology = MeshTopologySnapshot.from_proto(resp.topology)
                        graphviz_dot = generate_mesh_dot(
                            topo,
                            mesh_topology=mesh_topology,
                            stage_mapping=stage_mapping,
                            tp_spec=tp_spec,
                            pp_boundary_semantics=pp_semantics,
                        )
                        logger.info(
                            "Measured mesh topology: %d workers, avg latency=%.1fms",
                            len(mesh_topology.participant_ids),
                            sum(sum(row) / len(row) for row in mesh_topology.latency_matrix)
                            / len(mesh_topology.latency_matrix)
                            if mesh_topology.latency_matrix
                            else 0,
                        )
            except Exception as e:
                logger.warning(f"Failed to measure mesh topology: {e}")

        report = PreflightReport(
            job_id=self._job_id,
            required_workers=required,
            candidate_worker_ids=tuple(candidate_ids),
            comm=viz,
            mesh_topology=mesh_topology,
            graphviz_dot=graphviz_dot,
        )

        self._preflight_report = report
        self._preflight_candidate_ids = list(candidate_ids)
        logger.info("Preflight accepted (dry-run only). Candidate workers=%d", len(candidate_ids))
        logger.info("Preflight comm-pattern preview:\n%s", viz.ascii)
        return report

    def _assign_topology_from_hub(self) -> None:
        """Assign topology via hub SyncService and populate local TopologyAssignment."""
        if self._hub_endpoint is None:
            raise ConfigurationError("hub_endpoint is required to assign topology", {})

        if self._job_id is None:
            self._job_id = str(uuid.uuid4())

        cfg = self._model.parallel_config
        with self._managed_hub() as hub:
            # Prefer deterministic ordering of node selection.
            self._merge_node_endpoints(hub.mesh.list_nodes(ListNodesRequest()))
            node_ids = sorted(self._node_endpoints.keys())

            required = cfg.total_workers
            if len(node_ids) < required:
                raise ConfigurationError(
                    f"Not enough nodes registered: need {required}, have {len(node_ids)}",
                    {"required": required, "available": len(node_ids)},
                )

            worker_ids = (
                self._preflight_candidate_ids
                if self._preflight_candidate_ids is not None
                else node_ids[:required]
            )

            assign = hub.sync.assign_topology(
                AssignTopologyRequest(
                    job_id=JobId(uuid=self._job_id),
                    parallelism=ParallelismConfig(
                        data_parallel=cfg.data_parallel,
                        tensor_parallel=cfg.tensor_parallel,
                        pipeline_parallel=cfg.pipeline_parallel,
                    ),
                    worker_ids=worker_ids,
                )
            )
        if not assign.success:
            raise ConfigurationError(
                f"Topology assignment failed: {assign.error.message if assign.error else 'unknown'}",
                {},
            )

        from distensor.hub.registry.topology import NodePosition, TopologyAssignment

        self._topology = TopologyAssignment(
            job_id=self._job_id,
            dp_degree=cfg.data_parallel,
            tp_degree=cfg.tensor_parallel,
            pp_degree=cfg.pipeline_parallel,
            sp_degree=1,
            positions=[
                NodePosition(
                    node_id=w.worker_id,
                    dp_rank=w.dp_rank,
                    tp_rank=w.tp_rank,
                    pp_stage=w.pp_stage,
                    sp_rank=0,
                )
                for w in assign.assignments
            ],
        )

        # Extract compute endpoints for logging
        compute_endpoints = {
            node_id: info["compute"] for node_id, info in self._node_endpoints.items()
        }

        logger.info(
            format_topology_assignment(
                job_id=self._job_id,
                assignment=self._topology,
                node_endpoints=compute_endpoints,
            )
        )

    def visualize_comm_pattern(self) -> str:
        """Visualize the expected communication pattern for this trainer.

        If a topology is already assigned, this uses the assigned topology.
        Otherwise, it renders an abstract preview based on the parallel config,
        using rank-labeled placeholder worker IDs.

        Returns:
            Mermaid flowchart text (including the leading ``mermaid`` fence)
            suitable for embedding in docs or pasting into Mermaid renderers.

        Example:
            >>> from distensor.training import Trainer
            >>> mermaid = Trainer(
            ...     model, optimizer, hub_endpoint="localhost:50051"
            ... ).visualize_comm_pattern()
            >>> mermaid.startswith("```mermaid")
            True
        """
        from distensor.sync.groups import WorkerTopology
        from distensor.sync.visualization import visualize_comm_pattern

        cfg = self._model.parallel_config
        stage_mapping = getattr(self._model, "stage_mapping", None)
        tp_spec = getattr(self._model, "tensor_parallel_spec", None)
        if self._topology is not None:
            from distensor.training.compiler import topology_from_assignment

            topo = topology_from_assignment(self._topology)
        else:
            placeholders = [f"rank-{i}" for i in range(cfg.total_workers)]
            topo = WorkerTopology.from_worker_ids(placeholders, cfg)

        # Determine PP boundary semantics from plan or defaults.
        pp_semantics = None
        if self._execution_plan is not None:
            pp_semantics = self._execution_plan.invariants.pp_boundary_semantics

        viz = visualize_comm_pattern(
            topo,
            stage_mapping=stage_mapping,
            tp_spec=tp_spec,
            pp_boundary_semantics=pp_semantics,
            max_workers_explicit=self._preflight_comm_viz_max_workers,
        )
        return viz.mermaid

    @property
    def current_step(self) -> int:
        """Get current training step.

        Example:
            >>> from distensor.training import Trainer
            >>> trainer = Trainer(model, optimizer, hub_endpoint="localhost:50051")
            >>> trainer.current_step
            0
        """
        return self._current_step

    @property
    def current_epoch(self) -> int:
        """Get current epoch.

        Example:
            >>> from distensor.training import Trainer
            >>> trainer = Trainer(model, optimizer, hub_endpoint="localhost:50051")
            >>> trainer.current_epoch
            0
        """
        return self._current_epoch

    @property
    def losses(self) -> list[float]:
        """Get loss history.

        Example:
            >>> from distensor.training import Trainer
            >>> trainer = Trainer(model, optimizer, hub_endpoint="localhost:50051")
            >>> isinstance(trainer.losses, list)
            True
        """
        return list(self._losses)

    @property
    def best_loss(self) -> float:
        """Get best loss achieved.

        Example:
            >>> from distensor.training import Trainer
            >>> trainer = Trainer(model, optimizer, hub_endpoint="localhost:50051")
            >>> isinstance(trainer.best_loss, float)
            True
        """
        return self._best_loss

    @property
    def is_training(self) -> bool:
        """Check if currently training.

        Example:
            >>> from distensor.training import Trainer
            >>> trainer = Trainer(model, optimizer, hub_endpoint="localhost:50051")
            >>> trainer.is_training
            False
        """
        return self._is_training

    def _get_training_state(self) -> TrainingState:
        """Build current training state for callbacks."""
        return TrainingState(
            epoch=self._current_epoch,
            step=self._current_step,
            loss=self._losses[-1] if self._losses else 0.0,
            grad_norm=self._optimizer.last_grad_norm or 0.0,
            learning_rate=self._get_current_lr(),
            is_training=self._is_training,
        )

    def _get_current_lr(self) -> float:
        """Get current learning rate from optimizer."""
        for param_group in self._optimizer._base_optimizer.param_groups:
            return param_group.get("lr", 0.0)
        return 0.0

    def _split_into_chunks(
        self,
        tensor: torch.Tensor,
        chunk_size: int,
    ) -> list[torch.Tensor]:
        """Split a tensor into chunks of specified size.

        Args:
            tensor: Input tensor with batch dimension first.
            chunk_size: Size of each chunk.

        Returns:
            List of tensor chunks.
        """
        batch_size = tensor.size(0)
        if batch_size <= chunk_size:
            return [tensor]

        chunks = []
        for i in range(0, batch_size, chunk_size):
            end_idx = min(i + chunk_size, batch_size)
            chunks.append(tensor[i:end_idx])
        return chunks

    def _setup_workers(self) -> None:
        """Set up connections to worker nodes."""
        if self._topology is None:
            self._assign_topology_from_hub()

        if self._topology is None:
            raise ConfigurationError("Topology could not be assigned", {})

        self._job_id = self._topology.job_id

        # Ensure endpoints are populated (especially if topology was passed in).
        if self._hub_endpoint is not None:
            self._refresh_node_endpoints()

        # Create client managers for each worker from topology positions.
        for pos in self._topology.positions:
            worker_id = pos.node_id
            if worker_id in self._client_managers:
                continue
            node_info = self._node_endpoints.get(worker_id)
            if not node_info or not node_info.get("compute"):
                raise ConfigurationError(
                    f"Missing compute endpoint for worker {worker_id}",
                    {"worker_id": worker_id},
                )
            self._client_managers[worker_id] = ClientManager(
                ClientConfig(
                    endpoint=node_info["compute"],
                    timeout_seconds=30.0,
                    max_retries=3,
                    insecure=True,
                )
            )

        # Compile execution plan for validation and to determine schedule type
        plan = self._compile_execution_plan()

        self._schedulers.clear()
        for dp_rank in range(self._topology.dp_degree):
            self._schedulers[dp_rank] = PipelineScheduler(
                topology=self._topology,
                client_managers=self._client_managers,
                job_id=self._job_id,
                dp_rank=dp_rank,
                schedule_type=plan.algorithms.pipeline_schedule,  # From compiled plan
            )

        logger.info(
            "Trainer setup complete: workers=%d stages=%d dp_degree=%d schedule=%s",
            len(self._client_managers),
            self._topology.pp_degree,
            self._topology.dp_degree,
            plan.algorithms.pipeline_schedule,
        )
        logger.info(format_dp_replicas(self._topology))

    def _extract_batch_and_labels(
        self,
        item: Any,
        *,
        strict: bool,
    ) -> tuple[torch.Tensor | dict[str, torch.Tensor], torch.Tensor] | None:
        """Extract (batch, labels) from a dataloader item.

        Args:
            item: A single item yielded by the data loader.
            strict: If True, raises on unsupported formats; otherwise returns None.

        Returns:
            A (batch, labels) tuple, or None if strict=False and extraction failed.

        Raises:
            TrainingError: If strict=True and extraction fails.
        """
        if isinstance(item, dict):
            batch = item
            labels = item.get("labels")
            if labels is None:
                labels = item.get("targets")
            if labels is None:
                # Best-effort fallback for simple dict datasets without standardized keys.
                preferred = [
                    v
                    for k, v in item.items()
                    if k not in {"input_ids", "inputs"} and isinstance(v, torch.Tensor)
                ]
                if preferred:
                    labels = preferred[0]
                else:
                    values = [v for v in item.values() if isinstance(v, torch.Tensor)]
                    labels = values[1] if len(values) > 1 else (values[0] if values else None)

            if isinstance(labels, torch.Tensor):
                return batch, labels
            if strict:
                raise TrainingError(
                    "Could not infer labels from dict batch; expected 'labels'/'targets' or a tensor.",
                    {"batch_keys": sorted(item.keys())},
                )
            return None

        if isinstance(item, (tuple, list)) and len(item) >= 2:
            batch, labels = item[0], item[1]
            if isinstance(labels, torch.Tensor):
                return batch, labels
            if strict:
                raise TrainingError(
                    "Unsupported labels type from sequence batch.",
                    {"labels_type": str(type(labels))},
                )
            return None

        if strict:
            raise TrainingError(
                f"Unsupported batch format: {type(item)}",
                {"batch_type": str(type(item))},
            )
        return None

    def _should_stop(self) -> bool:
        """Check callback early-stopping condition."""
        state = self._get_training_state()
        if self._invoke_callbacks("should_stop", self, state):
            logger.info("Early stopping requested by callback")
            return True
        return False

    def _load_model_shards(self) -> None:
        """Load pipeline stage shards onto workers.

        Uses the ShardLoader to distribute model subgraphs to workers.
        Supports arbitrary model architectures (not just nn.Sequential).
        Sends optimizer_config to each node so they can create matching local
        optimizers for their shards.
        """
        if self._topology is None or self._job_id is None:
            raise ConfigurationError("Topology/job_id must be set before loading shards", {})

        base_model = getattr(self._model, "_model", None)
        stage_mapping = getattr(self._model, "stage_mapping", None)
        if base_model is None or stage_mapping is None:
            raise ConfigurationError("DistributedModel missing base model or stage mapping", {})

        from distensor.training.shard_loader import ShardLoader, extract_optimizer_config

        # Extract optimizer config to send to workers
        optimizer_config = extract_optimizer_config(self._optimizer)
        logger.info(
            f"Sending optimizer config to workers: {optimizer_config.optimizer_type} "
            f"lr={optimizer_config.learning_rate}"
        )

        # Create shard loader with TP spec for TP sync configuration
        tp_spec = getattr(self._model, "tensor_parallel_spec", None)
        loader = ShardLoader(
            model=base_model,
            topology=self._topology,
            client_managers=self._client_managers,
            job_id=self._job_id,
            node_endpoints=self._node_endpoints,
            tp_spec=tp_spec,
        )

        # Load shards using stage mapping
        result = loader.load_shards(
            stage_mapping=stage_mapping,
            optimizer_config=optimizer_config,
        )

        if not result.success:
            raise ConfigurationError(
                f"Failed to load shards: {result.errors}",
                {"errors": result.errors},
            )

    def _teardown_workers(self) -> None:
        """Close worker connections."""
        for manager in self._client_managers.values():
            manager.close()
        self._client_managers.clear()
        self._schedulers.clear()

    def _invoke_callbacks(
        self,
        method: str,
        *args: Any,
        **kwargs: Any,
    ) -> bool:
        """Invoke a method on all callbacks.

        Args:
            method: Callback method name.
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            True if any callback requested stop (for should_stop).
        """
        stop_requested = False
        for callback in self._callbacks:
            cb_method = getattr(callback, method, None)
            if cb_method is not None:
                result = cb_method(*args, **kwargs)
                if method == "should_stop" and result:
                    stop_requested = True
        return stop_requested

    def train_step(
        self,
        batch: torch.Tensor | dict[str, torch.Tensor],
        labels: torch.Tensor,
        loss_config: LossConfig | None = None,
    ) -> StepResult:
        """Execute one training step.

        Performs:
        1. Split batch into micro-batches
        2. Forward pass through pipeline
        3. Backward pass through pipeline
        4. Gradient accumulation
        5. Optimizer step (if accumulation complete)

        Args:
            batch: Input batch tensor or dict.
            labels: Target labels tensor.
            loss_config: Loss function configuration. If None, uses CrossEntropyLoss
                with default settings. See LossConfig for options including:
                - loss_type: "cross_entropy", "mse", "bce", "nll"
                - label_smoothing: Float for label smoothing
                - class_weights: Per-class weights for imbalanced data
                - ignore_index: Target value to ignore

        Returns:
            StepResult with loss and timing information.

        Example:
            >>> # Default CrossEntropyLoss
            >>> result = trainer.train_step(batch, labels)

            >>> # With label smoothing
            >>> from distensor.training import LossConfig
            >>> result = trainer.train_step(
            ...     batch, labels, loss_config=LossConfig(label_smoothing=0.1)
            ... )

            >>> # MSE for regression
            >>> result = trainer.train_step(batch, labels, loss_config=LossConfig(loss_type="mse"))
        """
        # Use default loss config if not specified
        if loss_config is None:
            loss_config = DEFAULT_LOSS_CONFIG
        start_time = time.time()
        state = self._get_training_state()

        # Invoke step begin callbacks
        self._invoke_callbacks("on_step_begin", self, state)

        # Zero gradients at start of accumulation
        if self._current_step % self._grad_accum_steps == 0:
            self._optimizer.zero_grad()

        # Handle dict vs tensor batch
        is_dict_batch = isinstance(batch, dict)
        input_policy = self._get_input_policy()

        if is_dict_batch:
            # Validate dict batch against input sharding policy
            # Note: labels/targets are passed separately, so don't require them in dict
            _inputs_validate_dict_batch(batch, input_policy, ignore_missing={"labels", "targets"})

            if self._schedulers:
                # Distributed execution: for now, we extract the primary input tensor
                # and validate that the dict doesn't have extra tensors that would be lost.
                # Future: Phase 2 (proto-named-inputs) will support full dict transport.
                input_keys = [k for k in ("input_ids", "inputs") if k in batch]
                if not input_keys:
                    raise TrainingError(
                        "Distributed train_step() requires an input tensor under 'input_ids' or "
                        "'inputs' when batch is a dict.",
                        {"batch_keys": sorted(batch.keys())},
                    )

                # Check for sharded keys that would be dropped in distributed mode
                sharded_keys = input_policy.sharded_keys() & set(batch.keys())
                primary_key = input_keys[0]
                extra_sharded = sharded_keys - {primary_key, "labels", "targets"}
                if extra_sharded:
                    raise TrainingError(
                        "Distributed train_step() cannot transport multi-tensor dict batches yet. "
                        "Extra sharded tensors would be dropped. "
                        "Use Phase 2 (proto-named-inputs) or pass a single input tensor.",
                        {"dropped_keys": sorted(extra_sharded), "batch_keys": sorted(batch.keys())},
                    )

            batch_tensor = batch.get("input_ids", batch.get("inputs"))
            if batch_tensor is None:
                batch_tensor = next(iter(batch.values()))
        else:
            batch_tensor = batch

        # Split into micro-batches
        # Execute forward/backward
        if self._schedulers:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            dp_degree = self._topology.dp_degree if self._topology is not None else 1
            dp_splits = split_batch_across_dp(batch_tensor, labels, dp_degree)

            def run_dp(
                dp_rank: int, local_batch: torch.Tensor, local_labels: torch.Tensor
            ) -> tuple[int, list[float], float, int, float, float, float]:
                scheduler = self._schedulers[dp_rank]
                micro_batches = self._split_into_chunks(local_batch, self._micro_batch_size)
                micro_labels = self._split_into_chunks(local_labels, self._micro_batch_size)
                micro_results = scheduler.execute_forward_backward(
                    micro_batches, micro_labels, loss_config=loss_config
                )

                weighted_loss_sum = 0.0
                total_samples = 0
                micro_losses: list[float] = []
                for mb_lab, r in zip(micro_labels, micro_results, strict=False):
                    if not r.success:
                        continue
                    micro_losses.append(r.loss)
                    n = int(mb_lab.size(0))
                    weighted_loss_sum += r.loss * n
                    total_samples += n

                return (
                    dp_rank,
                    micro_losses,
                    weighted_loss_sum,
                    total_samples,
                    sum(r.forward_time_ms for r in micro_results),
                    sum(r.backward_time_ms for r in micro_results),
                    max((r.grad_norm for r in micro_results), default=0.0),
                )

            total_weighted_loss = 0.0
            total_samples = 0
            mb_losses = []
            forward_ms = 0.0
            backward_ms = 0.0
            grad_norm = 0.0

            with ThreadPoolExecutor(max_workers=len(dp_splits)) as executor:
                futures = [
                    executor.submit(run_dp, dp_rank, b, y) for dp_rank, (b, y) in dp_splits.items()
                ]
                for fut in as_completed(futures):
                    _, losses_i, loss_sum_i, n_i, f_ms, b_ms, gn = fut.result()
                    mb_losses.extend(losses_i)
                    total_weighted_loss += loss_sum_i
                    total_samples += n_i
                    forward_ms += f_ms
                    backward_ms += b_ms
                    grad_norm = max(grad_norm, gn)

            loss = total_weighted_loss / total_samples if total_samples > 0 else 0.0
        else:
            # Local execution fallback
            result = self._model.forward_backward(batch, labels, loss_config=loss_config)
            loss = result.loss
            mb_losses = result.micro_batch_losses
            forward_ms = 0.0
            backward_ms = 0.0
            grad_norm = 0.0

        # Optimizer step (at end of accumulation)
        step_start = time.time()
        if (self._current_step + 1) % self._grad_accum_steps == 0:
            if self._schedulers:
                # Distributed optimizer step:
                # 1. Send SyncGradients to trigger DP AllReduce (if dp_degree > 1)
                # 2. Send OptimizerStepCommand to apply local updates on each node
                grad_norm = self._distributed_optimizer_step()
            else:
                self._optimizer.step()
                grad_norm = self._optimizer.last_grad_norm or grad_norm
        step_ms = (time.time() - step_start) * 1000

        # Update state
        self._current_step += 1
        self._losses.append(loss)
        if loss < self._best_loss:
            self._best_loss = loss
            self._best_step = self._current_step

        total_ms = (time.time() - start_time) * 1000

        step_result = StepResult(
            loss=loss,
            grad_norm=grad_norm,
            forward_ms=forward_ms,
            backward_ms=backward_ms,
            sync_ms=0.0,  # Tracked by optimizer
            step_ms=step_ms,
            step=self._current_step,
            micro_batch_losses=mb_losses,
        )

        # Invoke step end callbacks
        state = self._get_training_state()
        self._invoke_callbacks("on_step_end", self, state, step_result)

        logger.debug(
            f"[Step {self._current_step}] loss={loss:.4f} "
            f"grad_norm={grad_norm:.4f} time={total_ms:.1f}ms"
        )

        return step_result

    def _distributed_optimizer_step(self) -> float:
        """Execute distributed optimizer step on all worker nodes.

        This method:
        1. Sends SyncGradients command to trigger DP gradient AllReduce (or ZeRO collectives)
        2. Sends OptimizerStepCommand to apply local optimizer updates

        Each node has a local optimizer matching the user's DistributedOptimizer
        configuration. After gradient sync across DP replicas, each node
        independently applies the parameter update.

        Returns:
            Maximum gradient norm across all workers.
        """
        job_id = self._job_id or "default"
        grad_clip = self._optimizer.grad_clip if self._optimizer.grad_clip else 0.0

        # Get algorithm selections from execution plan or model config
        cfg = self._model.parallel_config
        allreduce_algorithm = cfg.allreduce_op
        optimizer_strategy = cfg.optimizer_strategy

        max_grad_norm = distributed_optimizer_step(
            self._client_managers,
            current_step=self._current_step,
            job_id=job_id,
            grad_clip=grad_clip,
            allreduce_algorithm=allreduce_algorithm,
            optimizer_strategy=optimizer_strategy,
        )
        logger.debug(
            f"[DISTRIBUTED_OPT_STEP] step={self._current_step + 1} "
            f"grad_norm={max_grad_norm:.4f} workers={len(self._client_managers)}"
        )
        return max_grad_norm

    def run(
        self,
        data_loader: DataLoader | Iterable,
        epochs: int = 1,
        resume_from: str | None = None,
    ) -> TrainingResult:
        """Run complete training loop.

        Args:
            data_loader: Data source (DataLoader or iterable of batches).
            epochs: Number of epochs to train.
            resume_from: Checkpoint path to resume from.

        Returns:
            TrainingResult with final metrics.

        Example:
            >>> result = trainer.run(data_loader, epochs=10)
            >>> print(f"Trained for {result.total_steps} steps")
        """
        start_time = time.time()

        # Setup
        self._is_training = True
        self._model.train()

        if self._hub_endpoint is not None or self._topology is not None:
            self._setup_workers()
            self._load_model_shards()

        # Resume from checkpoint if specified
        if resume_from:
            self.load_checkpoint(resume_from)

        state = self._get_training_state()
        self._invoke_callbacks("on_train_begin", self, state)

        try:
            for epoch in range(epochs):
                self._current_epoch = epoch
                state = self._get_training_state()
                self._invoke_callbacks("on_epoch_begin", self, state)

                for item in data_loader:
                    extracted = self._extract_batch_and_labels(item, strict=True)
                    if extracted is None:
                        raise TrainingError(
                            "Failed to extract batch/labels from data loader item.", {}
                        )
                    batch, labels = extracted

                    self.train_step(batch, labels)
                    if self._should_stop():
                        break

                state = self._get_training_state()
                self._invoke_callbacks("on_epoch_end", self, state)

                # Check for early stopping at epoch boundary
                if self._should_stop():
                    break

        finally:
            state = self._get_training_state()
            self._invoke_callbacks("on_train_end", self, state)
            self._is_training = False

            if self._schedulers:
                self._teardown_workers()

        elapsed = time.time() - start_time

        return TrainingResult(
            final_loss=self._losses[-1] if self._losses else 0.0,
            total_steps=self._current_step,
            total_epochs=self._current_epoch + 1,
            elapsed_seconds=elapsed,
            loss_history=list(self._losses),
            best_loss=self._best_loss,
            best_step=self._best_step,
        )

    def save_checkpoint(
        self,
        path: str,
        extra_metadata: dict[str, str] | None = None,
    ) -> CheckpointManifest:
        """Save a distributed checkpoint.

        Saves model weights, optimizer state, and training metadata.

        Args:
            path: Checkpoint directory path.
            extra_metadata: Additional metadata to include.

        Returns:
            CheckpointManifest describing saved checkpoint.

        Example:
            >>> from distensor.training import Trainer
            >>> trainer = Trainer(model, optimizer, hub_endpoint="localhost:50051")
            >>> manifest = trainer.save_checkpoint("/tmp/checkpoint")
        """
        metadata = {
            "current_step": str(self._current_step),
            "current_epoch": str(self._current_epoch),
            "best_loss": str(self._best_loss),
            "best_step": str(self._best_step),
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        # Distributed path: when we have live workers, route through
        # DistributedCheckpointer.save_distributed so each worker dumps its
        # own post-step shard. The legacy save_local path snapshots the
        # driver's *initial* weights for a DistributedModel, which is
        # meaningless once training has started.
        if self._client_managers and self._topology is not None:
            manifest = self._save_distributed_checkpoint(path, metadata)
        else:
            from distensor.checkpoint import save_checkpoint

            manifest = save_checkpoint(
                model=self._model,
                optimizer=self._optimizer,
                path=path,
                extra=metadata,
            )

        state = self._get_training_state()
        self._invoke_callbacks("on_checkpoint_save", self, state, path)

        logger.info(f"Saved checkpoint to {path} at step {self._current_step}")
        return manifest

    def _save_distributed_checkpoint(
        self, path: str, metadata: dict[str, str]
    ) -> CheckpointManifest:
        """Route through DistributedCheckpointer.save_distributed.

        Each worker writes its own shard to the shared checkpoint volume
        via ``SaveCheckpointShard``. The manifest is tagged with every
        shard's ``(pp_stage, dp_rank, tp_rank)`` using ``self._topology``.
        """
        from pathlib import Path

        from distensor.checkpoint.distributed import DistributedCheckpointer
        from distensor.checkpoint.storage import CompressionType, LocalStorage
        from distensor.core.exceptions import CheckpointError

        assert self._topology is not None  # guarded by caller

        path_obj = Path(path).absolute()
        path_obj.mkdir(parents=True, exist_ok=True)

        worker_clients = {
            worker_id: manager.worker for worker_id, manager in self._client_managers.items()
        }

        # Root the storage at ``/`` so ``checkpoint_dir`` passes through
        # as an absolute path unchanged. LocalStorage._resolve strips the
        # leading ``/`` and joins with the root, so root=/ + absolute
        # checkpoint_dir avoids a double-rooted manifest path like
        # ``/checkpoints/checkpoints/.../manifest.json``.
        storage = LocalStorage(Path("/"))
        checkpointer = DistributedCheckpointer(
            storage=storage,
            compression=CompressionType.NONE,
        )
        result = checkpointer.save_distributed(
            worker_clients=worker_clients,
            checkpoint_dir=str(path_obj),
            step=self._current_step,
            job_id=getattr(self, "_job_id", None) or "default",
            save_optimizer=True,
            extra=metadata,
            topology=self._topology,
        )
        if not result.success:
            raise CheckpointError(
                f"Distributed checkpoint save failed: {len(result.failed_shards)} shard(s) failed",
                {"failed_shards": result.failed_shards},
            )
        return result.manifest

    def load_checkpoint(
        self,
        path: str,
    ) -> dict[str, str]:
        """Load a checkpoint.

        Restores model weights, optimizer state, and training progress.

        Args:
            path: Checkpoint path.

        Returns:
            Extra metadata from checkpoint.

        Example:
            >>> from distensor.training import Trainer
            >>> trainer = Trainer(model, optimizer, hub_endpoint="localhost:50051")
            >>> metadata = trainer.load_checkpoint("/tmp/checkpoint")
        """
        from distensor.checkpoint import load_checkpoint

        metadata = load_checkpoint(
            model=self._model,
            optimizer=self._optimizer,
            path=path,
        )

        # Restore training state
        if "current_step" in metadata:
            self._current_step = int(metadata["current_step"])
        if "current_epoch" in metadata:
            self._current_epoch = int(metadata["current_epoch"])
        if "best_loss" in metadata:
            self._best_loss = float(metadata["best_loss"])
        if "best_step" in metadata:
            self._best_step = int(metadata["best_step"])

        state = self._get_training_state()
        self._invoke_callbacks("on_checkpoint_load", self, state, path)

        logger.info(f"Loaded checkpoint from {path}, restored to step {self._current_step}")
        return metadata

    def evaluate(
        self,
        data_loader: DataLoader | Iterable,
    ) -> dict[str, float]:
        """Run evaluation on a dataset.

        Args:
            data_loader: Evaluation data source.

        Returns:
            Dict with evaluation metrics (loss, etc.).

        Example:
            >>> from distensor.training import Trainer
            >>> trainer = Trainer(model, optimizer, hub_endpoint="localhost:50051")
            >>> metrics = trainer.evaluate(data_loader)
            >>> "loss" in metrics
            True
        """
        self._model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for item in data_loader:
                extracted = self._extract_batch_and_labels(item, strict=False)
                if extracted is None:
                    continue
                batch, labels = extracted
                result = self._model.forward_backward(batch, labels)
                total_loss += result.loss
                num_batches += 1

        self._model.train()

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return {
            "loss": avg_loss,
            "num_batches": num_batches,
        }

    def reset(self) -> None:
        """Reset trainer state.

        Example:
            >>> from distensor.training import Trainer
            >>> trainer = Trainer(model, optimizer, hub_endpoint="localhost:50051")
            >>> trainer.reset()
        """
        self._current_step = 0
        self._current_epoch = 0
        self._losses.clear()
        self._best_loss = float("inf")
        self._best_step = 0
