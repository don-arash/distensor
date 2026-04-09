"""Model shard management for compute nodes."""

from __future__ import annotations

import io
import logging
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.optim as optim

if TYPE_CHECKING:
    from torch import Tensor

    from distensor.optim.zero3 import Zero3ShardHandle
    from distensor.sync.pp_transfer import PPTransferExecutor
    from distensor.sync.tp_sync import TPSyncExecutor

from distensor.node.config import DPSyncConfig, OptimizerSpec, ShardMetadata
from distensor.training.loss import DEFAULT_LOSS_CONFIG, LossConfig, compute_loss

logger = logging.getLogger(__name__)


@dataclass
class ForwardResult:
    """Result of a forward pass.

    Attributes:
        output: Output tensor from forward pass.
        loss: Loss value if this is the last stage.
        activations_saved: Whether activations were saved for backward.
    """

    output: Tensor
    loss: float | None = None
    activations_saved: bool = False


@dataclass
class BackwardResult:
    """Result of a backward pass.

    Attributes:
        grad_input: Gradient w.r.t. input (to send to previous stage).
        grad_norms: Dict of parameter name to gradient norm.
    """

    grad_input: Tensor | None = None
    grad_norms: dict[str, float] = field(default_factory=dict)


@dataclass
class OptimizerStepResult:
    """Result of an optimizer step.

    Attributes:
        success: Whether the step completed successfully.
        grad_norm_before_clip: Gradient L2 norm before clipping.
        grad_norm_after_clip: Gradient L2 norm after clipping.
        learning_rate: Current learning rate.
        step_count: Optimizer step count after this step.
    """

    success: bool = True
    grad_norm_before_clip: float = 0.0
    grad_norm_after_clip: float = 0.0
    learning_rate: float = 0.0
    step_count: int = 0


class ModelShard:
    """A shard of a distributed model held by a compute node.

    Each node holds one or more shards, corresponding to pipeline stages.
    The shard manages:
    - Module storage and execution
    - Activation checkpointing for backward pass
    - Gradient accumulation
    - Local optimizer for parameter updates
    - TP synchronization during forward/backward (optional)
    - DP gradient sync before optimizer step (optional)

    Example:
        >>> from distensor.node.config import OptimizerSpec, ShardMetadata
        >>> metadata = ShardMetadata(job_id="job_1", stage_id=0)
        >>> spec = OptimizerSpec(optimizer_type="adamw", learning_rate=1e-4)
        >>> shard = ModelShard(metadata=metadata, device="cuda:0", optimizer_spec=spec)
        >>> # shard.load_module(my_module)
        >>> # out = shard.forward(input_tensor)
    """

    def __init__(
        self,
        metadata: ShardMetadata | None = None,
        device: str = "cpu",
        tp_executor: TPSyncExecutor | None = None,
        pp_executor: PPTransferExecutor | None = None,
        sync_point_patterns: list[str] | None = None,
        allgather_point_patterns: list[str] | None = None,
        optimizer_spec: OptimizerSpec | None = None,
        dp_sync_config: DPSyncConfig | None = None,
    ) -> None:
        """Initialize model shard.

        Args:
            metadata: Shard metadata.
            device: Device to place the shard on.
            tp_executor: Optional TPSyncExecutor for TP AllReduce/AllGather during forward.
            pp_executor: Optional PPTransferExecutor for P2P activation/gradient transfers.
            sync_point_patterns: Layer name patterns requiring TP AllReduce.
            allgather_point_patterns: Layer name patterns requiring TP AllGather.
            optimizer_spec: Optimizer configuration for local updates.
            dp_sync_config: DP sync configuration for gradient averaging.
        """
        self.metadata = metadata or ShardMetadata()
        self._device = torch.device(device)
        self._module: nn.Module | None = None

        # Optimizer configuration
        self._optimizer_spec = optimizer_spec
        self._optimizer: optim.Optimizer | None = None
        self._optimizer_state: dict[str, Any] = {}  # For checkpoint restore before module load
        self._step_count = 0

        # DP sync configuration
        self._dp_sync_config = dp_sync_config or DPSyncConfig()

        # TP sync configuration
        self._tp_executor = tp_executor
        self._sync_patterns = sync_point_patterns or []
        self._allgather_patterns = allgather_point_patterns or []

        # PP transfer executor (activations/gradients between stages)
        self._pp_executor = pp_executor

        # ZeRO-3 state
        self._zero3_handle: Zero3ShardHandle | None = None
        self._zero3_materialized: bool = False

        # Activation storage for backward pass
        self._saved_activations: dict[int, Tensor] = {}  # micro_batch_id -> input
        self._saved_outputs: dict[int, Tensor] = {}  # micro_batch_id -> output
        self._backward_done: set[int] = set()  # micro_batch_ids where backward was done in loss
        self._backward_done_lock = threading.Lock()

    @property
    def module(self) -> nn.Module | None:
        """Get the underlying PyTorch module."""
        return self._module

    @property
    def pp_executor(self) -> PPTransferExecutor | None:
        """Get the PP transfer executor (if configured)."""
        return self._pp_executor

    @property
    def device(self) -> torch.device:
        """Get the device this shard is on."""
        return self._device

    def load_from_bytes(self, data: bytes) -> None:
        """Load shard from serialized state dict.

        Supports two formats:
        1. Our format: {state_dict, module_class, module_config, metadata}
        2. Legacy format: just the state dict

        Args:
            data: Serialized state dict bytes.
        """
        buffer = io.BytesIO(data)
        payload = torch.load(buffer, map_location=self._device, weights_only=True)

        if isinstance(payload, dict):
            if "state_dict" in payload:
                # Our format
                state_dict = payload["state_dict"]
                module_class = payload.get("module_class")
                module_config = payload.get("module_config", {})
                layer_specs = payload.get("layer_specs")

                # Reconstruct module if we have class info
                if module_class is not None and self._module is None:
                    self._module = _reconstruct_module(module_class, module_config)

                # Reconstruct Sequential from layer specs
                if self._module is None and layer_specs is not None:
                    self._module = _reconstruct_sequential(layer_specs)

                if self._module is not None:
                    self._module.load_state_dict(state_dict)
                    self._module.to(self._device)

                # Load metadata
                if "metadata" in payload:
                    meta = payload["metadata"]
                    self.metadata.stage_id = meta.get("stage_id", self.metadata.stage_id)
                    self.metadata.layer_names = meta.get("layer_names", self.metadata.layer_names)
                    self.metadata.is_first_stage = meta.get(
                        "is_first_stage", self.metadata.is_first_stage
                    )
                    self.metadata.is_last_stage = meta.get(
                        "is_last_stage", self.metadata.is_last_stage
                    )
            elif self._module is not None:
                # Legacy format: just state dict
                self._module.load_state_dict(payload)
                self._module.to(self._device)
            else:
                logger.warning("Received state dict without module structure")

        self._update_metadata()
        self._create_optimizer()
        logger.info(
            f"Loaded shard stage={self.metadata.stage_id} params={self.metadata.param_count}"
        )

    def load_module(self, module: nn.Module) -> None:
        """Load a PyTorch module directly.

        Args:
            module: The module to load.
        """
        self._module = module.to(self._device)
        self._update_metadata()
        self._create_optimizer()

    def _update_metadata(self) -> None:
        """Update metadata from current module."""
        if self._module is None:
            return

        param_count = 0
        param_bytes = 0
        layer_names = []

        for name, param in self._module.named_parameters():
            param_count += param.numel()
            param_bytes += param.numel() * param.element_size()
            layer_names.append(name)

        self.metadata.param_count = param_count
        self.metadata.param_bytes = param_bytes
        self.metadata.layer_names = layer_names

    def _create_optimizer(self) -> None:
        """Create local optimizer for this shard's parameters.

        Uses the optimizer_spec to create a matching PyTorch optimizer.
        For ZeRO-3, creates a Zero3ShardHandle instead which manages
        sharded parameters and a shard-local optimizer.

        Restores optimizer state if previously set via set_optimizer_state.
        """
        if self._module is None or self._optimizer_spec is None:
            return

        spec = self._optimizer_spec
        params = list(self._module.parameters())

        if not params:
            logger.warning("No parameters to optimize in this shard")
            return

        opt_type = spec.optimizer_type.lower()

        # Check if ZeRO-3 is enabled
        if self._dp_sync_config.optimizer_strategy == "zero3":
            self._create_zero3_optimizer(spec, opt_type)
            return

        if opt_type == "adam":
            self._optimizer = optim.Adam(
                params,
                lr=spec.learning_rate,
                betas=spec.betas,
                eps=spec.eps,
                weight_decay=spec.weight_decay,
            )
        elif opt_type == "adamw":
            self._optimizer = optim.AdamW(
                params,
                lr=spec.learning_rate,
                betas=spec.betas,
                eps=spec.eps,
                weight_decay=spec.weight_decay,
            )
        elif opt_type == "sgd":
            self._optimizer = optim.SGD(
                params,
                lr=spec.learning_rate,
                momentum=spec.momentum,
                weight_decay=spec.weight_decay,
                nesterov=spec.nesterov,
            )
        else:
            raise ValueError(f"Unsupported optimizer type: {spec.optimizer_type}")

        # Restore state if we had one from checkpoint
        if self._optimizer_state:
            try:
                self._optimizer.load_state_dict(self._optimizer_state)
                logger.info(f"Restored optimizer state for {opt_type}")
            except Exception as e:
                logger.warning(f"Failed to restore optimizer state: {e}")
            self._optimizer_state = {}

        logger.info(
            f"Created {opt_type} optimizer: lr={spec.learning_rate}, "
            f"params={len(params)}, device={self._device}"
        )

    def _create_zero3_optimizer(self, spec: OptimizerSpec, opt_type: str) -> None:
        """Create ZeRO-3 sharded optimizer.

        Args:
            spec: Optimizer specification.
            opt_type: Optimizer type string (lowercase).
        """
        from distensor.optim.zero3 import Zero3ShardHandle

        if self._module is None:
            return

        if self._dp_sync_config.dp_degree <= 1:
            logger.warning("ZeRO-3 requires dp_degree > 1, falling back to standard optimizer")
            # Fall back to standard optimizer
            self._dp_sync_config = DPSyncConfig(
                dp_rank=self._dp_sync_config.dp_rank,
                dp_degree=self._dp_sync_config.dp_degree,
                peer_endpoints=self._dp_sync_config.peer_endpoints,
                allreduce_algorithm=self._dp_sync_config.allreduce_algorithm,
                optimizer_strategy="dp",
            )
            self._create_optimizer()
            return

        # Create ZeRO-3 handle
        self._zero3_handle = Zero3ShardHandle(
            module=self._module,
            dp_rank=self._dp_sync_config.dp_rank,
            dp_degree=self._dp_sync_config.dp_degree,
        )

        # Create optimizer on the shard
        self._zero3_handle.create_optimizer(
            optimizer_type=opt_type,
            lr=spec.learning_rate,
            weight_decay=spec.weight_decay,
            betas=spec.betas,
            eps=spec.eps,
        )

        logger.info(
            f"Created ZeRO-3 {opt_type} optimizer: lr={spec.learning_rate}, "
            f"dp_rank={self._dp_sync_config.dp_rank}/{self._dp_sync_config.dp_degree}, "
            f"device={self._device}"
        )

    @property
    def is_zero3(self) -> bool:
        """Check if ZeRO-3 is enabled."""
        return self._zero3_handle is not None

    def configure_optimizer(self, spec: OptimizerSpec) -> None:
        """Configure or reconfigure the optimizer.

        Args:
            spec: New optimizer specification.
        """
        self._optimizer_spec = spec
        if self._module is not None:
            self._create_optimizer()

    def configure_dp_sync(self, config: DPSyncConfig) -> None:
        """Configure DP gradient synchronization.

        Args:
            config: DP sync configuration.
        """
        self._dp_sync_config = config

    def zero3_materialize(
        self,
        send_chunk: Any,
        recv_chunk: Any,
        sync_id: str,
        timeout_seconds: float = 30.0,
    ) -> None:
        """Materialize full parameters via DP AllGather for ZeRO-3.

        Must be called before forward/backward when using ZeRO-3.
        No-op if ZeRO-3 is not enabled or already materialized.

        Args:
            send_chunk: Callback to send bytes to target rank.
            recv_chunk: Callback to receive bytes.
            sync_id: Unique sync ID for this operation.
            timeout_seconds: Timeout per chunk.
        """
        if self._zero3_handle is None:
            return
        if self._zero3_materialized:
            return

        self._zero3_handle.materialize(
            send_chunk=send_chunk,
            recv_chunk=recv_chunk,
            sync_id=sync_id,
            timeout_seconds=timeout_seconds,
        )
        self._zero3_materialized = True

    def zero3_reduce_scatter_grads(
        self,
        send_chunk: Any,
        recv_chunk: Any,
        sync_id: str,
        timeout_seconds: float = 30.0,
    ) -> None:
        """Reduce-scatter gradients for ZeRO-3.

        Called after backward to partition gradients across DP ranks.
        No-op if ZeRO-3 is not enabled.

        Args:
            send_chunk: Callback to send bytes to target rank.
            recv_chunk: Callback to receive bytes.
            sync_id: Unique sync ID for this operation.
            timeout_seconds: Timeout per chunk.
        """
        if self._zero3_handle is None:
            return

        self._zero3_handle.reduce_scatter_grads(
            send_chunk=send_chunk,
            recv_chunk=recv_chunk,
            sync_id=sync_id,
            timeout_seconds=timeout_seconds,
        )

    def zero3_release(self) -> None:
        """Release transient full parameters for ZeRO-3.

        Call after forward/backward to reclaim memory.
        No-op if ZeRO-3 is not enabled.
        """
        if self._zero3_handle is None:
            return

        self._zero3_handle.release()
        self._zero3_materialized = False

    @property
    def has_optimizer(self) -> bool:
        """Check if optimizer is configured."""
        return self._optimizer is not None or self._zero3_handle is not None

    @property
    def step_count(self) -> int:
        """Get optimizer step count."""
        return self._step_count

    def optimizer_step(
        self,
        grad_clip_norm: float | None = None,
        zero_grad_after: bool = False,
    ) -> OptimizerStepResult:
        """Apply optimizer update to parameters.

        This method:
        1. Computes gradient norm (for monitoring)
        2. Applies gradient clipping (if configured)
        3. Calls optimizer.step() to update param.data
        4. Optionally zeros gradients

        Note: DP gradient sync should happen BEFORE calling this method.
        The SyncGradients command handles DP AllReduce (or ReduceScatter for ZeRO).

        For ZeRO-3, this method operates on the local param shard only.

        Args:
            grad_clip_norm: Maximum gradient norm for clipping (None = no clipping).
            zero_grad_after: Zero gradients after step.

        Returns:
            OptimizerStepResult with metrics.

        Raises:
            RuntimeError: If no optimizer is configured.
        """
        # ZeRO-3 path: use the shard handle's optimizer
        if self._zero3_handle is not None:
            grad_norm = self._zero3_handle.optimizer_step()
            self._step_count += 1

            # Get learning rate from ZeRO-3 optimizer
            lr = 0.0
            if self._zero3_handle.optimizer is not None:
                lr = self._zero3_handle.optimizer.param_groups[0].get("lr", 0.0)

            return OptimizerStepResult(
                success=True,
                grad_norm_before_clip=grad_norm,
                grad_norm_after_clip=grad_norm,
                learning_rate=lr,
                step_count=self._step_count,
            )

        # Standard optimizer path
        if self._optimizer is None:
            raise RuntimeError(
                "No optimizer configured. Set optimizer_spec when creating ModelShard."
            )

        if self._module is None:
            raise RuntimeError("No module loaded")

        # Compute gradient norm before clipping
        grad_norm_before = self._compute_grad_norm()

        # Gradient clipping
        grad_norm_after = grad_norm_before
        if grad_clip_norm is not None and grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(self._module.parameters(), grad_clip_norm)
            grad_norm_after = self._compute_grad_norm()

        # Apply optimizer update
        self._optimizer.step()
        self._step_count += 1

        # Get current learning rate
        lr = self._optimizer.param_groups[0].get("lr", 0.0)

        # Zero gradients if requested
        if zero_grad_after:
            self._optimizer.zero_grad()

        logger.debug(
            f"[OPTIMIZER_STEP] step={self._step_count} "
            f"grad_norm={grad_norm_before:.4f}->{grad_norm_after:.4f} lr={lr}"
        )

        return OptimizerStepResult(
            success=True,
            grad_norm_before_clip=grad_norm_before,
            grad_norm_after_clip=grad_norm_after,
            learning_rate=lr,
            step_count=self._step_count,
        )

    def _compute_grad_norm(self) -> float:
        """Compute L2 norm of all gradients."""
        if self._module is None:
            return 0.0

        total_norm_sq = 0.0
        for param in self._module.parameters():
            if param.grad is not None:
                total_norm_sq += param.grad.norm().pow(2).item()

        return total_norm_sq**0.5

    def scale_gradients(self, scale: float) -> None:
        """Scale all gradients by a factor.

        Used for gradient accumulation (scale = 1/accum_steps)
        or after DP gradient sync (scale = 1/dp_degree).

        Args:
            scale: Scaling factor to apply to all gradients.
        """
        if self._module is None:
            return

        for param in self._module.parameters():
            if param.grad is not None:
                param.grad.mul_(scale)

    def to_bytes(self) -> bytes:
        """Serialize shard to bytes.

        Returns:
            Serialized shard data.
        """
        if self._module is None:
            return b""

        module_config = _extract_module_config(self._module)
        payload: dict[str, Any] = {
            "state_dict": self._module.state_dict(),
            "module_class": self._module.__class__.__name__,
            "module_config": module_config,
            "metadata": {
                "stage_id": self.metadata.stage_id,
                "layer_names": self.metadata.layer_names,
                "param_count": self.metadata.param_count,
                "param_bytes": self.metadata.param_bytes,
                "is_first_stage": self.metadata.is_first_stage,
                "is_last_stage": self.metadata.is_last_stage,
            },
        }

        # Include layer_specs for Sequential reconstruction with weights_only=True
        if "layer_specs" in module_config:
            payload["layer_specs"] = module_config["layer_specs"]

        buffer = io.BytesIO()
        torch.save(payload, buffer)
        return buffer.getvalue()

    def _matches_sync_pattern(self, layer_name: str) -> bool:
        """Check if a layer matches any TP sync point pattern (AllReduce).

        Uses glob-style pattern matching from tp_sync module.

        Args:
            layer_name: Name of the layer to check.

        Returns:
            True if the layer requires TP AllReduce.
        """
        if not self._sync_patterns:
            return False
        from distensor.sync.tp_sync import _matches_layer

        return any(_matches_layer(layer_name, p) for p in self._sync_patterns)

    def _matches_allgather_pattern(self, layer_name: str) -> bool:
        """Check if a layer matches any TP AllGather point pattern.

        Used for column-parallel layers (Shard dim=0) that produce sharded outputs.

        Args:
            layer_name: Name of the layer to check.

        Returns:
            True if the layer requires TP AllGather.
        """
        if not self._allgather_patterns:
            return False
        from distensor.sync.tp_sync import _matches_layer

        return any(_matches_layer(layer_name, p) for p in self._allgather_patterns)

    def _forward_with_tp_sync(self, x: Tensor, micro_batch_id: int) -> Tensor:
        """Execute forward pass with TP sync at detected sync points.

        Iterates through child modules, executing each layer and performing:
        - TP AllReduce after row-parallel layers (Shard dim=1)
        - TP AllGather after column-parallel layers (Shard dim=0)

        Args:
            x: Input tensor.
            micro_batch_id: Micro-batch identifier for sync_id generation.

        Returns:
            Output tensor after all layers and syncs.
        """
        if self._module is None:
            raise RuntimeError("No module loaded")

        # For non-container modules, execute directly with sync after
        if not isinstance(self._module, (nn.Sequential, nn.ModuleList)):
            output = self._module(x)
            layer_name = self._module.__class__.__name__
            if self._tp_executor:
                if self._matches_sync_pattern(layer_name):
                    sync_id = f"tp_mb{micro_batch_id}_root"
                    output = self._tp_executor.allreduce(output, sync_id=sync_id)
                elif self._matches_allgather_pattern(layer_name):
                    sync_id = f"tp_ag_mb{micro_batch_id}_root"
                    output = self._tp_executor.allgather(output, gather_dim=-1, sync_id=sync_id)
            return output

        # For Sequential/ModuleList, iterate through layers
        for name, layer in self._module.named_children():
            x = layer(x)
            if self._tp_executor:
                if self._matches_sync_pattern(name):
                    sync_id = f"tp_mb{micro_batch_id}_{name}"
                    logger.debug(f"TP AllReduce at layer {name}, sync_id={sync_id}")
                    x = self._tp_executor.allreduce(x, sync_id=sync_id)
                elif self._matches_allgather_pattern(name):
                    sync_id = f"tp_ag_mb{micro_batch_id}_{name}"
                    logger.debug(f"TP AllGather at layer {name}, sync_id={sync_id}")
                    x = self._tp_executor.allgather(x, gather_dim=-1, sync_id=sync_id)

        return x

    def forward(
        self,
        input_tensor: Tensor | dict[str, Tensor],
        labels: Tensor | None = None,
        micro_batch_id: int = 0,
        loss_config: LossConfig | None = None,
    ) -> ForwardResult:
        """Execute forward pass.

        When tp_executor is configured, performs TP AllReduce at sync points.

        Args:
            input_tensor: Input tensor or dict of named tensors (Phase 2 transport).
                For dict inputs, the model's forward() is called with ``**input_dict``.
            labels: Labels for loss computation (last stage only).
            micro_batch_id: Micro-batch identifier for activation storage.
            loss_config: Loss function configuration. If None, auto-detects
                based on output shape (CrossEntropyLoss for classification,
                MSELoss for scalar outputs).

        Returns:
            Forward pass result.
        """
        if self._module is None:
            raise RuntimeError("No module loaded")

        # Handle dict vs tensor input
        is_dict_input = isinstance(input_tensor, dict)

        if is_dict_input:
            # Move all tensors in dict to device and enable gradients
            input_dict: dict[str, Tensor] = {}
            for key, tensor in input_tensor.items():
                tensor = tensor.to(self._device)
                if tensor.is_floating_point():
                    tensor = tensor.requires_grad_(True)
                input_dict[key] = tensor
            if labels is not None:
                labels = labels.to(self._device)
            # Save for backward (use first float tensor as activation reference)
            for tensor in input_dict.values():
                if tensor.is_floating_point():
                    self._saved_activations[micro_batch_id] = tensor
                    break
            else:
                # No float tensor, save first
                self._saved_activations[micro_batch_id] = next(iter(input_dict.values()))

            # Forward pass with dict unpacking
            # Note: TP sync path currently only supports single tensor input
            output = self._module(**input_dict)
        else:
            # Move input to device
            input_tensor = input_tensor.to(self._device)
            if labels is not None:
                labels = labels.to(self._device)

            # Enable gradient tracking only for float tensors
            # Integer inputs (e.g., token IDs for first stage) can't require gradients
            if input_tensor.is_floating_point():
                input_tensor.requires_grad_(True)

            # Save input for backward pass
            self._saved_activations[micro_batch_id] = input_tensor

            # Forward pass - with TP sync if configured
            if self._tp_executor and (self._sync_patterns or self._allgather_patterns):
                output = self._forward_with_tp_sync(input_tensor, micro_batch_id)
            else:
                output = self._module(input_tensor)

        # Save output for backward pass
        self._saved_outputs[micro_batch_id] = output

        # If PP is enabled and this is not the last stage, proactively send the activation
        # to the next stage via P2P. We still return output to the caller for backward
        # compatibility with orchestrated pipelines.
        if self._pp_executor is not None and not self.metadata.is_last_stage:
            self._pp_executor.send_activation(
                output.detach(),
                micro_batch_id=micro_batch_id,
                tp_rank=int(getattr(self.metadata, "tp_rank", 0)),
            )

        # Compute loss if this is the last stage and labels provided
        loss = None
        if self.metadata.is_last_stage and labels is not None:
            loss = self._compute_loss(output, labels, micro_batch_id, loss_config)

        self._check_activation_capacity()

        return ForwardResult(
            output=output.detach(),
            loss=loss,
            activations_saved=True,
        )

    def _compute_loss(
        self,
        output: Tensor,
        labels: Tensor,
        micro_batch_id: int,
        loss_config: LossConfig | None = None,
    ) -> float:
        """Compute loss and trigger backward.

        Args:
            output: Model output.
            labels: Target labels.
            micro_batch_id: Micro-batch identifier.
            loss_config: Loss function configuration. If None, uses default
                (CrossEntropyLoss for classification, MSE for scalar outputs).

        Returns:
            Loss value as float.
        """
        if loss_config is None:
            # Auto-detect loss type based on output shape for backward compatibility
            if output.dim() > 1 and output.size(-1) > 1:
                loss_config = DEFAULT_LOSS_CONFIG  # CrossEntropyLoss
            else:
                loss_config = LossConfig(loss_type="mse")

        loss_tensor = compute_loss(output, labels, loss_config)

        # Backward from loss - this populates gradients for all parameters
        # and computes input.grad for the previous stage
        loss_tensor.backward()

        # Mark that backward was done for this micro-batch (so backward() skips redundant call)
        with self._backward_done_lock:
            self._backward_done.add(micro_batch_id)

        return float(loss_tensor.item())

    def backward(
        self,
        grad_output: Tensor | None = None,
        micro_batch_id: int = 0,
    ) -> BackwardResult:
        """Execute backward pass.

        Args:
            grad_output: Gradient from next stage (None for last stage).
            micro_batch_id: Micro-batch identifier.

        Returns:
            Backward pass result.
        """
        if self._module is None:
            raise RuntimeError("No module loaded")

        # Check if backward was already done during loss computation
        with self._backward_done_lock:
            backward_already_done = micro_batch_id in self._backward_done
            if backward_already_done:
                self._backward_done.discard(micro_batch_id)

        # Get saved tensors
        output = self._saved_outputs.pop(micro_batch_id, None)
        input_tensor = self._saved_activations.pop(micro_batch_id, None)

        if output is None or input_tensor is None:
            raise RuntimeError(f"No saved activations for micro_batch {micro_batch_id}")

        # If PP is enabled and this is not the last stage, gradients can be received
        # from the next stage via P2P when not provided by the caller.
        if (
            grad_output is None
            and self._pp_executor is not None
            and not self.metadata.is_last_stage
        ):
            grad_output = self._pp_executor.recv_gradient(
                micro_batch_id=micro_batch_id,
                tp_rank=int(getattr(self.metadata, "tp_rank", 0)),
            )

        # Backward pass (skip if already done during loss computation)
        if backward_already_done:
            # Last stage with loss: backward already executed in _compute_loss
            logger.debug(f"Backward skipped for micro_batch {micro_batch_id}: already done in loss")
        elif grad_output is not None:
            # Have grad_output from downstream - use it for backward
            grad_output = grad_output.to(self._device)
            output.backward(grad_output)
        elif not self.metadata.is_last_stage:
            # Intermediate stage without grad_output - error
            raise RuntimeError("grad_output required for non-final stage")
        # else: final stage without grad_output and backward not done - this shouldn't happen

        # Get gradient w.r.t. input (to send to previous stage)
        grad_input = input_tensor.grad

        # If PP is enabled and this is not the first stage, proactively send the gradient
        # upstream via P2P (if available).
        if (
            grad_input is not None
            and self._pp_executor is not None
            and not self.metadata.is_first_stage
        ):
            self._pp_executor.send_gradient(
                grad_input.detach(),
                micro_batch_id=micro_batch_id,
                tp_rank=int(getattr(self.metadata, "tp_rank", 0)),
            )

        # Compute gradient norms
        grad_norms = {}
        for name, param in self._module.named_parameters():
            if param.grad is not None:
                grad_norms[name] = float(param.grad.norm().item())

        return BackwardResult(
            grad_input=grad_input.detach() if grad_input is not None else None,
            grad_norms=grad_norms,
        )

    def zero_grad(self) -> None:
        """Zero all gradients."""
        if self._module is not None:
            self._module.zero_grad()

    def clear_activations(self) -> None:
        """Clear saved activations, outputs, and backward-done flags."""
        self._saved_activations.clear()
        self._saved_outputs.clear()
        with self._backward_done_lock:
            self._backward_done.clear()

    def _check_activation_capacity(self, max_saved: int = 64) -> None:
        """Warn if saved activations exceed expected capacity.

        Args:
            max_saved: Maximum number of saved activations before warning.
        """
        count = len(self._saved_activations)
        if count > max_saved:
            logger.warning(
                "Activation storage has %d entries (max expected %d). "
                "Possible memory leak — call clear_activations() between steps.",
                count,
                max_saved,
            )

    def parameters(self) -> list[nn.Parameter]:
        """Get all parameters."""
        if self._module is None:
            return []
        return list(self._module.parameters())

    def get_gradients(self) -> dict[str, Tensor]:
        """Get all gradients as a dict."""
        gradients = {}
        if self._module is not None:
            for name, param in self._module.named_parameters():
                if param.grad is not None:
                    gradients[name] = param.grad.clone()
        return gradients

    def set_gradients(self, gradients: dict[str, Tensor]) -> None:
        """Set gradients from a dict (after AllReduce)."""
        if self._module is not None:
            for name, param in self._module.named_parameters():
                if name in gradients:
                    if param.grad is None:
                        param.grad = gradients[name].to(self._device)
                    else:
                        param.grad.copy_(gradients[name].to(self._device))

    def state_dict(self) -> dict[str, Any]:
        """Get state dict."""
        if self._module is None:
            return {}
        return self._module.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load state dict."""
        if self._module is not None:
            self._module.load_state_dict(state_dict)

    def get_optimizer_state(self) -> dict[str, Any]:
        """Get optimizer state for checkpointing.

        Returns:
            Optimizer state dict, or empty dict if no optimizer.
        """
        if self._optimizer is not None:
            return {
                "optimizer_state_dict": self._optimizer.state_dict(),
                "step_count": self._step_count,
                "optimizer_spec": self._optimizer_spec.to_dict() if self._optimizer_spec else {},
            }
        return self._optimizer_state

    def set_optimizer_state(self, state: dict[str, Any]) -> None:
        """Set optimizer state from checkpoint.

        Args:
            state: Optimizer state dict from checkpoint.
        """
        if self._optimizer is not None:
            # Restore directly to optimizer
            if "optimizer_state_dict" in state:
                self._optimizer.load_state_dict(state["optimizer_state_dict"])
            else:
                # Legacy format: state is the state_dict itself
                self._optimizer.load_state_dict(state)
            self._step_count = state.get("step_count", 0)
        else:
            # Store for later when optimizer is created
            self._optimizer_state = state
            self._step_count = state.get("step_count", 0)


def _extract_module_config(module: nn.Module) -> dict[str, Any]:
    """Extract configuration needed to reconstruct a module.

    Args:
        module: The module to extract config from.

    Returns:
        Configuration dict.
    """
    config: dict[str, Any] = {}

    # Handle common module types
    if isinstance(module, nn.Linear):
        config["in_features"] = module.in_features
        config["out_features"] = module.out_features
        config["bias"] = module.bias is not None
    elif isinstance(module, nn.Embedding):
        config["num_embeddings"] = module.num_embeddings
        config["embedding_dim"] = module.embedding_dim
    elif isinstance(module, nn.Sequential):
        config["is_sequential"] = True
        layer_specs = []
        for name, child in module.named_children():
            spec: dict[str, Any] = {"name": name, "type": child.__class__.__name__}
            if isinstance(child, nn.Linear):
                spec["in_features"] = child.in_features
                spec["out_features"] = child.out_features
                spec["bias"] = child.bias is not None
            elif isinstance(child, nn.Embedding):
                spec["num_embeddings"] = child.num_embeddings
                spec["embedding_dim"] = child.embedding_dim
            layer_specs.append(spec)
        config["layer_specs"] = layer_specs

    return config


def _reconstruct_sequential(layer_specs: list[dict[str, Any]]) -> nn.Module | None:
    """Reconstruct a Sequential module from layer specifications.

    Args:
        layer_specs: List of dicts describing each layer (name, type, params).

    Returns:
        Reconstructed Sequential module or None if unsupported layer found.
    """
    from collections import OrderedDict

    layers: OrderedDict[str, nn.Module] = OrderedDict()
    for spec in layer_specs:
        name = spec["name"]
        layer_type = spec.get("type", "")
        if layer_type == "Linear":
            layers[name] = nn.Linear(
                spec["in_features"], spec["out_features"], bias=spec.get("bias", True)
            )
        elif layer_type == "Embedding":
            layers[name] = nn.Embedding(spec["num_embeddings"], spec["embedding_dim"])
        else:
            logger.warning("Unsupported layer type %s in layer_specs", layer_type)
            return None
    return nn.Sequential(layers)


def _reconstruct_module(class_name: str, config: dict[str, Any]) -> nn.Module | None:
    """Reconstruct a module from class name and config.

    Args:
        class_name: Name of the module class.
        config: Configuration dict.

    Returns:
        Reconstructed module or None if not supported.
    """
    if class_name == "Linear":
        return nn.Linear(
            config["in_features"],
            config["out_features"],
            bias=config.get("bias", True),
        )
    elif class_name == "Embedding":
        return nn.Embedding(
            config["num_embeddings"],
            config["embedding_dim"],
        )

    # For complex modules, caller must provide the module
    return None


def serialize_tensor(tensor: Tensor) -> bytes:
    """Serialize a tensor to bytes.

    Args:
        tensor: Tensor to serialize.

    Returns:
        Serialized bytes.
    """
    buffer = io.BytesIO()
    torch.save(tensor, buffer)
    return buffer.getvalue()


def deserialize_tensor(data: bytes, device: str = "cpu") -> Tensor:
    """Deserialize a tensor from bytes.

    Args:
        data: Serialized tensor bytes.
        device: Device to load tensor to.

    Returns:
        Deserialized tensor.
    """
    buffer = io.BytesIO(data)
    return torch.load(buffer, map_location=device, weights_only=True)
