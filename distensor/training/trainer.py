"""High-level training orchestrator.

Provides the main Trainer class that coordinates distributed training
across worker nodes, integrating model distribution, data loading,
pipeline execution, and checkpointing.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from distensor.comm import ClientConfig, ClientManager
from distensor.core.exceptions import ConfigurationError, TrainingError
from distensor.data import BatchSplitter
from distensor.proto import (
    AssignTopologyRequest,
    JobId,
    ListNodesRequest,
    OptimizerConfig,
    OptimizerStepCommand,
    ParallelismConfig,
    PipelineCommand,
    ReductionOp,
    SyncGradients,
)
from distensor.training.hooks import TrainingCallback, TrainingState
from distensor.training.loss import DEFAULT_LOSS_CONFIG, LossConfig
from distensor.training.scheduler import PipelineScheduler

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from distensor.checkpoint import CheckpointManifest
    from distensor.data import DataLoader
    from distensor.hub.registry.topology import TopologyAssignment
    from distensor.nn import DistributedModel
    from distensor.optim import DistributedOptimizer

logger = logging.getLogger(__name__)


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
        """Check if loss and gradient norm are valid (not NaN/Inf)."""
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

    Example:
        >>> trainer = Trainer(
        ...     model=dist_model,
        ...     optimizer=optimizer,
        ...     hub_endpoint="localhost:50051",
        ... )
        >>> result = trainer.fit(data_loader, epochs=10)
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
        node_endpoints: dict[str, str] | None = None,
        callbacks: list[TrainingCallback] | None = None,
        micro_batch_size: int = 8,
        gradient_accumulation_steps: int = 1,
    ) -> None:
        self._model = model
        self._optimizer = optimizer
        self._hub_endpoint = hub_endpoint
        self._topology = topology
        self._node_endpoints: dict[str, str] = dict(node_endpoints or {})
        self._callbacks = callbacks or []
        self._micro_batch_size = micro_batch_size
        self._grad_accum_steps = gradient_accumulation_steps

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
        self._scheduler: PipelineScheduler | None = None
        self._batch_splitter = BatchSplitter()

        # Validate configuration
        self._validate_config()

    def _validate_config(self) -> None:
        """Validate trainer configuration."""
        if self._hub_endpoint is None and self._topology is None:
            raise ConfigurationError(
                "Either hub_endpoint or topology must be provided",
                {"hub_endpoint": self._hub_endpoint, "topology": self._topology},
            )

    def _get_hub_manager(self) -> ClientManager:
        """Get a ClientManager connected to the hub."""
        if self._hub_endpoint is None:
            raise ConfigurationError("hub_endpoint is required for hub operations", {})
        return ClientManager(
            ClientConfig(
                endpoint=self._hub_endpoint,
                timeout_seconds=30.0,
                max_retries=3,
                insecure=True,
            )
        )

    def _refresh_node_endpoints(self) -> None:
        """Fetch node endpoints from hub MeshService and merge into local map."""
        hub = self._get_hub_manager()
        resp = hub.mesh.list_nodes(ListNodesRequest())
        for n in resp.nodes:
            if n.node_id and n.endpoint:
                self._node_endpoints[n.node_id] = n.endpoint

    def _assign_topology_from_hub(self) -> None:
        """Assign topology via hub SyncService and populate local TopologyAssignment."""
        if self._hub_endpoint is None:
            raise ConfigurationError("hub_endpoint is required to assign topology", {})

        if self._job_id is None:
            self._job_id = str(uuid.uuid4())

        # Prefer deterministic ordering of node selection.
        self._refresh_node_endpoints()
        node_ids = sorted(self._node_endpoints.keys())

        cfg = self._model.parallel_config
        required = cfg.total_workers
        if len(node_ids) < required:
            raise ConfigurationError(
                f"Not enough nodes registered: need {required}, have {len(node_ids)}",
                {"required": required, "available": len(node_ids)},
            )

        hub = self._get_hub_manager()
        assign = hub.sync.assign_topology(
            AssignTopologyRequest(
                job_id=JobId(uuid=self._job_id),
                parallelism=ParallelismConfig(
                    data_parallel=cfg.data_parallel,
                    tensor_parallel=cfg.tensor_parallel,
                    pipeline_parallel=cfg.pipeline_parallel,
                ),
                worker_ids=node_ids[:required],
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

    @property
    def current_step(self) -> int:
        """Get current training step."""
        return self._current_step

    @property
    def current_epoch(self) -> int:
        """Get current epoch."""
        return self._current_epoch

    @property
    def losses(self) -> list[float]:
        """Get loss history."""
        return list(self._losses)

    @property
    def best_loss(self) -> float:
        """Get best loss achieved."""
        return self._best_loss

    @property
    def is_training(self) -> bool:
        """Check if currently training."""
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
            endpoint = self._node_endpoints.get(worker_id)
            if not endpoint:
                raise ConfigurationError(
                    f"Missing endpoint for worker {worker_id}",
                    {"worker_id": worker_id},
                )
            self._client_managers[worker_id] = ClientManager(
                ClientConfig(
                    endpoint=endpoint,
                    timeout_seconds=30.0,
                    max_retries=3,
                    insecure=True,
                )
            )

        # Create pipeline scheduler
        self._scheduler = PipelineScheduler(
            topology=self._topology,
            client_managers=self._client_managers,
            job_id=self._job_id,
        )

        logger.info(
            f"Trainer setup complete: workers={len(self._client_managers)}, "
            f"stages={self._scheduler.num_stages}"
        )

    def _extract_optimizer_config(self) -> OptimizerConfig:
        """Extract optimizer configuration from DistributedOptimizer.

        Reads the base optimizer's type and hyperparameters to create
        a matching OptimizerConfig proto for worker nodes.

        Returns:
            OptimizerConfig proto message.
        """
        base_opt = self._optimizer.base_optimizer
        param_group = base_opt.param_groups[0]

        # Determine optimizer type from class name
        opt_class = base_opt.__class__.__name__.lower()

        # Extract betas (for Adam variants)
        betas = param_group.get("betas", (0.9, 0.999))

        return OptimizerConfig(
            optimizer_type=opt_class,
            learning_rate=param_group.get("lr", 1e-4),
            weight_decay=param_group.get("weight_decay", 0.0),
            beta1=betas[0] if isinstance(betas, (tuple, list)) else 0.9,
            beta2=betas[1] if isinstance(betas, (tuple, list)) else 0.999,
            eps=param_group.get("eps", 1e-8),
            momentum=param_group.get("momentum", 0.0),
            nesterov=param_group.get("nesterov", False),
        )

    def _load_model_shards(self) -> None:
        """Load pipeline stage shards onto workers.

        This is a minimal implementation used by the sandbox scenarios. It supports
        `nn.Sequential` toy models where stage mapping entries are integer indices.

        Sends optimizer_config to each node so they can create matching local
        optimizers for their shards.
        """
        if self._topology is None or self._job_id is None:
            raise ConfigurationError("Topology/job_id must be set before loading shards", {})

        base_model = getattr(self._model, "_model", None)
        stage_mapping = getattr(self._model, "stage_mapping", None)
        if base_model is None or stage_mapping is None:
            raise ConfigurationError("DistributedModel missing base model or stage mapping", {})

        if not isinstance(base_model, nn.Sequential):
            raise ConfigurationError(
                "Sandbox shard loading only supports nn.Sequential toy models",
                {"model_type": str(type(base_model))},
            )

        import io

        from distensor.proto import LoadShardRequest

        # Extract optimizer config to send to workers
        optimizer_config = self._extract_optimizer_config()
        logger.info(
            f"Sending optimizer config to workers: {optimizer_config.optimizer_type} "
            f"lr={optimizer_config.learning_rate}"
        )

        for stage_id in sorted(stage_mapping.stages.keys()):
            module_names: Sequence[str] = stage_mapping.stages[stage_id]
            layers: list[nn.Module] = []
            for name in module_names:
                try:
                    layers.append(base_model[int(name)])
                except Exception as e:
                    raise ConfigurationError(
                        f"Invalid stage mapping entry for Sequential model: {name}",
                        {"name": name, "stage_id": stage_id},
                    ) from e

            stage_module = nn.Sequential(*layers)

            buf = io.BytesIO()
            torch.save(stage_module, buf)
            blob = buf.getvalue()

            for pos in self._topology.positions:
                if pos.pp_stage != stage_id:
                    continue
                manager = self._client_managers.get(pos.node_id)
                if manager is None:
                    continue

                # Send LoadShardRequest with optimizer config and parallelism info
                manager.worker.load_model_shard(
                    LoadShardRequest(
                        job_id=JobId(uuid=self._job_id),
                        stage_id=stage_id,
                        layer_names=list(module_names),
                        model_state=blob,
                        is_first_stage=stage_id == 0,
                        is_last_stage=stage_id == (self._topology.pp_degree - 1),
                        optimizer_config=optimizer_config,
                        dp_rank=pos.dp_rank,
                        dp_degree=self._topology.dp_degree,
                        tp_rank=pos.tp_rank,
                        tp_degree=self._topology.tp_degree,
                    )
                )

    def _teardown_workers(self) -> None:
        """Close worker connections."""
        for manager in self._client_managers.values():
            manager.close()
        self._client_managers.clear()
        self._scheduler = None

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
            ...     batch, labels,
            ...     loss_config=LossConfig(label_smoothing=0.1)
            ... )

            >>> # MSE for regression
            >>> result = trainer.train_step(
            ...     batch, labels,
            ...     loss_config=LossConfig(loss_type="mse")
            ... )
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

        # Extract tensor from dict if needed
        if isinstance(batch, dict):
            batch_tensor = batch.get("input_ids", batch.get("inputs"))
            if batch_tensor is None:
                batch_tensor = next(iter(batch.values()))
        else:
            batch_tensor = batch

        # Split into micro-batches
        micro_batches = self._split_into_chunks(batch_tensor, self._micro_batch_size)
        micro_labels = self._split_into_chunks(labels, self._micro_batch_size)

        # Execute forward/backward
        if self._scheduler is not None:
            # Distributed execution - pass loss_config to workers
            micro_results = self._scheduler.execute_forward_backward(
                micro_batches, micro_labels, loss_config=loss_config
            )
            mb_losses = [r.loss for r in micro_results if r.success]
            loss = sum(mb_losses) / len(mb_losses) if mb_losses else 0.0
            forward_ms = sum(r.forward_time_ms for r in micro_results)
            backward_ms = sum(r.backward_time_ms for r in micro_results)
            grad_norm = max((r.grad_norm for r in micro_results), default=0.0)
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
            if self._scheduler is not None:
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
        1. Sends SyncGradients command to trigger DP gradient AllReduce
        2. Sends OptimizerStepCommand to apply local optimizer updates

        Each node has a local optimizer matching the user's DistributedOptimizer
        configuration. After gradient sync across DP replicas, each node
        independently applies the parameter update.

        Returns:
            Maximum gradient norm across all workers.
        """
        job_id = self._job_id or "default"
        sync_id = f"grad_sync_{self._current_step + 1}"
        max_grad_norm = 0.0

        # Step 1: Sync gradients across DP replicas
        # This triggers AllReduce and scales gradients by 1/dp_degree
        for manager in self._client_managers.values():
            sync_cmd = PipelineCommand(
                sync=SyncGradients(
                    sync_id=sync_id,
                    reduction_op=ReductionOp.REDUCTION_OP_MEAN,
                    param_names=[],
                    job_id=JobId(uuid=job_id),
                )
            )
            results = list(manager.worker.execute_command(iter([sync_cmd])))
            for result in results:
                if result.grad_norm > max_grad_norm:
                    max_grad_norm = result.grad_norm

        # Step 2: Apply optimizer step on each node
        # Each node has a local optimizer that applies param updates
        grad_clip = self._optimizer.grad_clip if self._optimizer.grad_clip else 0.0

        for manager in self._client_managers.values():
            opt_cmd = PipelineCommand(
                optimizer_step=OptimizerStepCommand(
                    job_id=JobId(uuid=job_id),
                    step=self._current_step + 1,
                    gradient_clip_norm=grad_clip,
                    zero_grad_after=True,
                )
            )
            results = list(manager.worker.execute_command(iter([opt_cmd])))
            for result in results:
                if result.grad_norm > max_grad_norm:
                    max_grad_norm = result.grad_norm

        logger.debug(
            f"[DISTRIBUTED_OPT_STEP] step={self._current_step + 1} "
            f"grad_norm={max_grad_norm:.4f} workers={len(self._client_managers)}"
        )

        return max_grad_norm

    def fit(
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
            >>> result = trainer.fit(data_loader, epochs=10)
            >>> print(f"Trained for {result.total_steps} steps")
        """
        start_time = time.time()

        # Setup
        self._is_training = True
        self._model.train()

        if self._hub_endpoint is not None or self._topology is not None:
            self._setup_workers()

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

                for batch in data_loader:
                    # Extract batch and labels
                    if isinstance(batch, dict):
                        labels = batch.get("labels", batch.get("targets"))
                        if labels is None:
                            keys = list(batch.keys())
                            labels = batch[keys[1]] if len(keys) > 1 else batch[keys[0]]
                    elif isinstance(batch, (tuple, list)) and len(batch) >= 2:
                        batch, labels = batch[0], batch[1]
                    else:
                        raise TrainingError(
                            f"Unsupported batch format: {type(batch)}",
                            {"batch_type": str(type(batch))},
                        )

                    self.train_step(batch, labels)

                    # Check for early stopping
                    state = self._get_training_state()
                    if self._invoke_callbacks("should_stop", self, state):
                        logger.info("Early stopping requested by callback")
                        break

                state = self._get_training_state()
                self._invoke_callbacks("on_epoch_end", self, state)

                # Check for early stopping at epoch boundary
                if self._invoke_callbacks("should_stop", self, state):
                    logger.info("Early stopping requested by callback")
                    break

        finally:
            state = self._get_training_state()
            self._invoke_callbacks("on_train_end", self, state)
            self._is_training = False

            if self._scheduler is not None:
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
        """
        from distensor.checkpoint import save_checkpoint

        metadata = {
            "current_step": str(self._current_step),
            "current_epoch": str(self._current_epoch),
            "best_loss": str(self._best_loss),
            "best_step": str(self._best_step),
        }
        if extra_metadata:
            metadata.update(extra_metadata)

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
        """
        self._model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in data_loader:
                if isinstance(batch, dict):
                    labels = batch.get("labels", batch.get("targets"))
                elif isinstance(batch, (tuple, list)):
                    batch, labels = batch[0], batch[1]
                else:
                    continue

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
        """Reset trainer state."""
        self._current_step = 0
        self._current_epoch = 0
        self._losses.clear()
        self._best_loss = float("inf")
        self._best_step = 0
