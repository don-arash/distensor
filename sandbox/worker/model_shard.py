"""ModelShard - Holds and executes model chunks on workers.

This module provides the ModelShard class that workers use to hold
actual nn.Module chunks and execute forward/backward passes.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class ShardMetadata:
    """Metadata about a model shard.

    Attributes:
        stage_id: Pipeline stage this shard belongs to
        layer_names: Names of layers in this shard
        param_count: Total number of parameters
        param_bytes: Total size of parameters in bytes
        is_first_stage: Whether this is the first pipeline stage
        is_last_stage: Whether this is the last pipeline stage
    """

    stage_id: int
    layer_names: list[str]
    param_count: int = 0
    param_bytes: int = 0
    is_first_stage: bool = False
    is_last_stage: bool = False


@dataclass
class ForwardResult:
    """Result from a forward pass.

    Attributes:
        output: Output tensor from forward pass
        loss: Loss value if this is the last stage
        micro_batch_id: ID of the micro-batch
    """

    output: torch.Tensor
    loss: float | None = None
    micro_batch_id: int = 0


@dataclass
class BackwardResult:
    """Result from a backward pass.

    Attributes:
        grad_input: Gradient w.r.t. input (to send to previous stage)
        grad_norms: Dict of parameter name to gradient norm
        micro_batch_id: ID of the micro-batch
    """

    grad_input: torch.Tensor | None
    grad_norms: dict[str, float] = field(default_factory=dict)
    micro_batch_id: int = 0


class ModelShard:
    """Holds and executes a model shard on a worker.

    ModelShard wraps an nn.Module and provides:
    - Serialization/deserialization for transfer over gRPC
    - Forward pass execution with activation storage
    - Backward pass execution with gradient computation
    - Gradient retrieval for DP sync

    Attributes:
        module: The PyTorch module for this shard
        metadata: Shard metadata (stage, layers, etc.)
        device: Device to run computations on
    """

    def __init__(
        self,
        module: nn.Module | None = None,
        metadata: ShardMetadata | None = None,
        device: str = "cpu",
    ) -> None:
        """Initialize ModelShard.

        Args:
            module: PyTorch module for this shard
            metadata: Shard metadata
            device: Device to run computations on
        """
        self._module = module
        self._metadata = metadata or ShardMetadata(stage_id=0, layer_names=[])
        self._device = device

        # Activation storage for backward pass
        self._saved_inputs: dict[int, torch.Tensor] = {}  # micro_batch_id -> input
        self._saved_outputs: dict[int, torch.Tensor] = {}  # micro_batch_id -> output

        if module is not None:
            self._module.to(device)
            self._update_metadata()

    @property
    def module(self) -> nn.Module | None:
        """Get the underlying PyTorch module."""
        return self._module

    @property
    def metadata(self) -> ShardMetadata:
        """Get shard metadata."""
        return self._metadata

    @property
    def device(self) -> str:
        """Get the device."""
        return self._device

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

        self._metadata.param_count = param_count
        self._metadata.param_bytes = param_bytes
        self._metadata.layer_names = layer_names

    def load_from_bytes(self, data: bytes) -> None:
        """Load module state from serialized bytes.

        Args:
            data: Serialized state dict bytes
        """
        buffer = io.BytesIO(data)
        payload = torch.load(buffer, map_location=self._device, weights_only=False)

        # Handle direct module serialization
        if isinstance(payload, nn.Module):
            self._module = payload.to(self._device)
            self._update_metadata()
            logger.info(
                f"Loaded shard stage={self._metadata.stage_id} params={self._metadata.param_count}"
            )
            return

        # Payload contains both module and metadata
        if isinstance(payload, dict) and "state_dict" in payload:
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
                self._metadata = ShardMetadata(
                    stage_id=meta.get("stage_id", 0),
                    layer_names=meta.get("layer_names", []),
                    param_count=meta.get("param_count", 0),
                    param_bytes=meta.get("param_bytes", 0),
                    is_first_stage=meta.get("is_first_stage", False),
                    is_last_stage=meta.get("is_last_stage", False),
                )
        else:
            # Legacy format: just state dict
            if self._module is not None:
                self._module.load_state_dict(payload)
                self._module.to(self._device)

        self._update_metadata()
        logger.info(
            f"Loaded shard stage={self._metadata.stage_id} params={self._metadata.param_count}"
        )

    def to_bytes(self) -> bytes:
        """Serialize module state to bytes.

        Returns:
            Serialized state dict bytes
        """
        if self._module is None:
            return b""

        payload = {
            "state_dict": self._module.state_dict(),
            "module_class": self._module.__class__.__name__,
            "module_config": _extract_module_config(self._module),
            "metadata": {
                "stage_id": self._metadata.stage_id,
                "layer_names": self._metadata.layer_names,
                "param_count": self._metadata.param_count,
                "param_bytes": self._metadata.param_bytes,
                "is_first_stage": self._metadata.is_first_stage,
                "is_last_stage": self._metadata.is_last_stage,
            },
        }

        buffer = io.BytesIO()
        torch.save(payload, buffer)
        return buffer.getvalue()

    def forward(
        self,
        input_tensor: torch.Tensor,
        labels: torch.Tensor | None = None,
        micro_batch_id: int = 0,
    ) -> ForwardResult:
        """Execute forward pass.

        Args:
            input_tensor: Input tensor from previous stage or data
            labels: Labels for loss computation (only used in last stage)
            micro_batch_id: ID of the micro-batch

        Returns:
            ForwardResult with output tensor and optional loss
        """
        if self._module is None:
            raise RuntimeError("No module loaded")

        # Move input to device
        input_tensor = input_tensor.to(self._device)
        if labels is not None:
            labels = labels.to(self._device)

        # Enable gradient tracking
        input_tensor.requires_grad_(True)

        # Save input for backward
        self._saved_inputs[micro_batch_id] = input_tensor

        # Forward pass
        output = self._module(input_tensor)

        # Save output for backward
        self._saved_outputs[micro_batch_id] = output

        # Compute loss if last stage
        loss = None
        if self._metadata.is_last_stage and labels is not None:
            loss = self._compute_loss(output, labels)

        return ForwardResult(
            output=output.detach(),
            loss=loss,
            micro_batch_id=micro_batch_id,
        )

    def backward(
        self,
        grad_output: torch.Tensor | None = None,
        micro_batch_id: int = 0,
    ) -> BackwardResult:
        """Execute backward pass.

        Args:
            grad_output: Gradient from next stage (None for last stage)
            micro_batch_id: ID of the micro-batch

        Returns:
            BackwardResult with input gradients and gradient norms
        """
        if self._module is None:
            raise RuntimeError("No module loaded")

        output = self._saved_outputs.get(micro_batch_id)
        input_tensor = self._saved_inputs.get(micro_batch_id)

        if output is None or input_tensor is None:
            raise RuntimeError(f"No saved activations for micro_batch {micro_batch_id}")

        # For last stage, grad_output comes from loss.backward()
        if grad_output is not None:
            grad_output = grad_output.to(self._device)
            output.backward(grad_output)
        else:
            # Last stage - loss backward already called
            pass

        # Get gradient w.r.t. input (to send to previous stage)
        grad_input = input_tensor.grad

        # Compute gradient norms
        grad_norms = {}
        for name, param in self._module.named_parameters():
            if param.grad is not None:
                grad_norms[name] = float(param.grad.norm().item())

        # Clean up saved activations
        del self._saved_inputs[micro_batch_id]
        del self._saved_outputs[micro_batch_id]

        return BackwardResult(
            grad_input=grad_input.detach() if grad_input is not None else None,
            grad_norms=grad_norms,
            micro_batch_id=micro_batch_id,
        )

    def _compute_loss(self, output: torch.Tensor, labels: torch.Tensor) -> float:
        """Compute loss and trigger backward.

        Args:
            output: Model output
            labels: Target labels

        Returns:
            Loss value as float
        """
        # Use cross-entropy for classification, MSE for regression
        if output.dim() > 1 and output.size(-1) > 1:
            # Classification: reshape for cross-entropy
            loss_fn = nn.CrossEntropyLoss()
            # Flatten for cross-entropy: (batch, seq, vocab) -> (batch*seq, vocab)
            if output.dim() == 3:
                _batch, _seq, vocab = output.shape
                loss = loss_fn(output.view(-1, vocab), labels.view(-1))
            else:
                loss = loss_fn(output, labels)
        else:
            # Regression
            loss_fn = nn.MSELoss()
            loss = loss_fn(output.squeeze(), labels.float())

        # Backward from loss
        loss.backward(retain_graph=True)

        return float(loss.item())

    def get_gradients(self) -> dict[str, torch.Tensor]:
        """Get all parameter gradients.

        Returns:
            Dict mapping parameter names to gradient tensors
        """
        if self._module is None:
            return {}

        gradients = {}
        for name, param in self._module.named_parameters():
            if param.grad is not None:
                gradients[name] = param.grad.clone()
        return gradients

    def set_gradients(self, gradients: dict[str, torch.Tensor]) -> None:
        """Set parameter gradients (e.g., after AllReduce).

        Args:
            gradients: Dict mapping parameter names to gradient tensors
        """
        if self._module is None:
            return

        for name, param in self._module.named_parameters():
            if name in gradients:
                if param.grad is None:
                    param.grad = gradients[name].to(self._device)
                else:
                    param.grad.copy_(gradients[name])

    def zero_grad(self) -> None:
        """Zero all gradients."""
        if self._module is not None:
            self._module.zero_grad()

    def parameters(self) -> list[nn.Parameter]:
        """Get all parameters.

        Returns:
            List of parameters
        """
        if self._module is None:
            return []
        return list(self._module.parameters())

    def state_dict(self) -> dict[str, Any]:
        """Get module state dict.

        Returns:
            State dict or empty dict if no module
        """
        if self._module is None:
            return {}
        return self._module.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load module state dict.

        Args:
            state_dict: State dict to load
        """
        if self._module is not None:
            self._module.load_state_dict(state_dict)

    def get_optimizer_state(self) -> dict[str, Any] | None:
        """Get stored optimizer state for this shard.

        Returns:
            Optimizer state dict if stored, None otherwise
        """
        return getattr(self, "_optimizer_state", None)

    def set_optimizer_state(self, state: dict[str, Any]) -> None:
        """Set optimizer state for this shard.

        Args:
            state: Optimizer state dict
        """
        self._optimizer_state = state


def _extract_module_config(module: nn.Module) -> dict[str, Any]:
    """Extract configuration needed to reconstruct a module.

    Args:
        module: The module to extract config from

    Returns:
        Configuration dict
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
        class_name: Name of the module class
        config: Configuration dict

    Returns:
        Reconstructed module or None if not supported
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


def serialize_tensor(tensor: torch.Tensor) -> bytes:
    """Serialize a tensor to bytes.

    Args:
        tensor: Tensor to serialize

    Returns:
        Serialized bytes
    """
    buffer = io.BytesIO()
    torch.save(tensor, buffer)
    return buffer.getvalue()


def deserialize_tensor(data: bytes, device: str = "cpu") -> torch.Tensor:
    """Deserialize a tensor from bytes.

    Args:
        data: Serialized tensor bytes
        device: Device to load tensor to

    Returns:
        Deserialized tensor
    """
    buffer = io.BytesIO(data)
    return torch.load(buffer, map_location=device, weights_only=True)
