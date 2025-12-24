"""Model shard management for compute nodes."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from torch import Tensor

    from distensor.sync.tp_sync import TPSyncExecutor

from distensor.node.config import ShardMetadata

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


class ModelShard:
    """A shard of a distributed model held by a compute node.

    Each node holds one or more shards, corresponding to pipeline stages.
    The shard manages:
    - Module storage and execution
    - Activation checkpointing for backward pass
    - Gradient accumulation
    - Optimizer state (if applicable)
    - TP synchronization during forward/backward (optional)

    Example:
        metadata = ShardMetadata(job_id="job_1", stage_id=0)
        shard = ModelShard(metadata=metadata, device="cuda:0")
        shard.load_module(my_module)
        result = shard.forward(input_tensor)

    With TP sync:
        from distensor.sync.tp_sync import TPSyncExecutor
        executor = TPSyncExecutor(tp_group=my_tp_group, p2p_managers=managers)
        shard = ModelShard(
            metadata=metadata,
            device="cuda:0",
            tp_executor=executor,
            sync_point_patterns=["layers.*.self_attn.o_proj"],
        )
    """

    def __init__(
        self,
        metadata: ShardMetadata | None = None,
        device: str = "cpu",
        tp_executor: TPSyncExecutor | None = None,
        sync_point_patterns: list[str] | None = None,
    ) -> None:
        """Initialize model shard.

        Args:
            metadata: Shard metadata.
            device: Device to place the shard on.
            tp_executor: Optional TPSyncExecutor for TP AllReduce during forward.
            sync_point_patterns: Layer name patterns requiring TP sync.
        """
        self.metadata = metadata or ShardMetadata()
        self._device = torch.device(device)
        self._module: nn.Module | None = None
        self._optimizer_state: dict[str, Any] = {}

        # TP sync configuration
        self._tp_executor = tp_executor
        self._sync_patterns = sync_point_patterns or []

        # Activation storage for backward pass
        self._saved_activations: dict[int, Tensor] = {}  # micro_batch_id -> input
        self._saved_outputs: dict[int, Tensor] = {}  # micro_batch_id -> output
        self._backward_done: set[int] = set()  # micro_batch_ids where backward was done in loss

    @property
    def module(self) -> nn.Module | None:
        """Get the underlying PyTorch module."""
        return self._module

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
        payload = torch.load(buffer, map_location=self._device, weights_only=False)

        if isinstance(payload, nn.Module):
            # Direct module serialization
            self._module = payload.to(self._device)
        elif isinstance(payload, dict):
            if "state_dict" in payload:
                # Our format
                state_dict = payload["state_dict"]
                module_class = payload.get("module_class")
                module_config = payload.get("module_config", {})

                # Reconstruct module if we have class info
                if module_class is not None and self._module is None:
                    self._module = _reconstruct_module(module_class, module_config)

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
            elif "_module" in payload:
                # Alternative format with _module key
                self._module = payload["_module"].to(self._device)
            elif self._module is not None:
                # Legacy format: just state dict
                self._module.load_state_dict(payload)
                self._module.to(self._device)
            else:
                logger.warning("Received state dict without module structure")

        self._update_metadata()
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

    def to_bytes(self) -> bytes:
        """Serialize shard to bytes.

        Returns:
            Serialized shard data.
        """
        if self._module is None:
            return b""

        payload = {
            "state_dict": self._module.state_dict(),
            "module_class": self._module.__class__.__name__,
            "module_config": _extract_module_config(self._module),
            "metadata": {
                "stage_id": self.metadata.stage_id,
                "layer_names": self.metadata.layer_names,
                "param_count": self.metadata.param_count,
                "param_bytes": self.metadata.param_bytes,
                "is_first_stage": self.metadata.is_first_stage,
                "is_last_stage": self.metadata.is_last_stage,
            },
        }

        buffer = io.BytesIO()
        torch.save(payload, buffer)
        return buffer.getvalue()

    def _matches_sync_pattern(self, layer_name: str) -> bool:
        """Check if a layer matches any TP sync point pattern.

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

    def _forward_with_tp_sync(self, x: Tensor, micro_batch_id: int) -> Tensor:
        """Execute forward pass with TP sync at detected sync points.

        Iterates through child modules, executing each layer and performing
        TP AllReduce after layers that match sync point patterns.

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
            # Check if the module itself is a sync point
            if self._tp_executor and self._matches_sync_pattern(self._module.__class__.__name__):
                sync_id = f"tp_mb{micro_batch_id}_root"
                output = self._tp_executor.allreduce(output, sync_id=sync_id)
            return output

        # For Sequential/ModuleList, iterate through layers
        for name, layer in self._module.named_children():
            x = layer(x)
            if self._tp_executor and self._matches_sync_pattern(name):
                sync_id = f"tp_mb{micro_batch_id}_{name}"
                logger.debug(f"TP sync at layer {name}, sync_id={sync_id}")
                x = self._tp_executor.allreduce(x, sync_id=sync_id)

        return x

    def forward(
        self,
        input_tensor: Tensor,
        labels: Tensor | None = None,
        micro_batch_id: int = 0,
    ) -> ForwardResult:
        """Execute forward pass.

        When tp_executor is configured, performs TP AllReduce at sync points.

        Args:
            input_tensor: Input tensor.
            labels: Labels for loss computation (last stage only).
            micro_batch_id: Micro-batch identifier for activation storage.

        Returns:
            Forward pass result.
        """
        if self._module is None:
            raise RuntimeError("No module loaded")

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
        if self._tp_executor and self._sync_patterns:
            output = self._forward_with_tp_sync(input_tensor, micro_batch_id)
        else:
            output = self._module(input_tensor)

        # Save output for backward pass
        self._saved_outputs[micro_batch_id] = output

        # Compute loss if this is the last stage and labels provided
        loss = None
        if self.metadata.is_last_stage and labels is not None:
            loss = self._compute_loss(output, labels, micro_batch_id)

        return ForwardResult(
            output=output.detach(),
            loss=loss,
            activations_saved=True,
        )

    def _compute_loss(self, output: Tensor, labels: Tensor, micro_batch_id: int) -> float:
        """Compute loss and trigger backward.

        Args:
            output: Model output.
            labels: Target labels.
            micro_batch_id: Micro-batch identifier.

        Returns:
            Loss value as float.
        """
        # Use cross-entropy for classification, MSE for regression
        if output.dim() > 1 and output.size(-1) > 1:
            loss_fn = nn.CrossEntropyLoss()
            if output.dim() == 3:
                # Flatten for cross-entropy: (batch, seq, vocab) -> (batch*seq, vocab)
                _batch, _seq, vocab = output.shape
                loss_tensor = loss_fn(output.view(-1, vocab), labels.view(-1))
            else:
                loss_tensor = loss_fn(output, labels)
        else:
            loss_fn = nn.MSELoss()
            loss_tensor = loss_fn(output.squeeze(), labels.float())

        # Backward from loss - this populates gradients for all parameters
        # and computes input.grad for the previous stage
        loss_tensor.backward()

        # Mark that backward was done for this micro-batch (so backward() skips redundant call)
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
        backward_already_done = micro_batch_id in self._backward_done
        if backward_already_done:
            self._backward_done.discard(micro_batch_id)

        # Get saved tensors
        output = self._saved_outputs.pop(micro_batch_id, None)
        input_tensor = self._saved_activations.pop(micro_batch_id, None)

        if output is None or input_tensor is None:
            raise RuntimeError(f"No saved activations for micro_batch {micro_batch_id}")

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
                        param.grad.copy_(gradients[name])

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
        """Get optimizer state."""
        return self._optimizer_state

    def set_optimizer_state(self, state: dict[str, Any]) -> None:
        """Set optimizer state."""
        self._optimizer_state = state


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

    return config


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
