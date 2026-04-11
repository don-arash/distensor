"""Large model support with meta device initialization and remote weights.

Note:
    For advanced weight loading features (sharding, caching, cloud sources),
    use the distensor.weights module directly. The WeightsSource class in
    this module is a simple dataclass for basic use cases.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from distensor.nn.sharding import ShardingSpec, StageMapping  # noqa: TC001

if TYPE_CHECKING:
    from collections.abc import Iterator


@contextmanager
def meta() -> Iterator[torch.device]:
    """Context manager for instantiating models on meta device.

    Models created within this context are placed on the meta device,
    meaning they have structure (layers, shapes) but no allocated memory
    for weights. This is essential for models too large to fit in memory.

    Yields:
        The meta device object (can be ignored).

    Example:
        >>> from distensor.nn import meta
        >>>
        >>> with meta():
        ...     model = MyLargeTransformer()
        >>> # model.parameters() are on meta device (no memory used)
    """
    meta_device = torch.device("meta")
    with torch.device(meta_device):
        yield meta_device


def is_meta_device(model: nn.Module) -> bool:
    """Check if a model is on the meta device.

    Models on meta device have structure but no actual weight data.

    Args:
        model: PyTorch model to check

    Returns:
        True if model is on meta device
    """
    return any(param.device.type == "meta" for param in model.parameters())


def get_model_structure(model: nn.Module) -> dict[str, tuple[int, ...]]:
    """Extract model structure (parameter shapes) without loading weights.

    Works even for models on meta device.

    Args:
        model: PyTorch model

    Returns:
        Dict mapping parameter name to shape
    """
    structure = {}
    for name, param in model.named_parameters():
        structure[name] = tuple(param.shape)
    return structure


def get_module_names(model: nn.Module) -> list[str]:
    """Get all *callable* module names from a model.

    Container modules (``nn.ModuleList`` / ``nn.ModuleDict`` / ``nn.Sequential``)
    are skipped: they're not independently runnable, and the new
    ``StageCompiler`` walks them implicitly when their leaf children are
    listed in the stage mapping.

    Args:
        model: PyTorch model

    Returns:
        List of module names in definition order
    """
    names = []
    for name, module in model.named_modules():
        if not name:
            continue  # skip root
        if isinstance(module, (nn.ModuleList, nn.ModuleDict)):
            continue
        # nn.Sequential is callable, so leave it in.
        names.append(name)
    return names


def estimate_model_size(model: nn.Module, dtype: torch.dtype = torch.float32) -> float:
    """Estimate total model size in GB.

    Args:
        model: PyTorch model
        dtype: Data type for size calculation

    Returns:
        Estimated size in GB
    """
    bytes_per_element = {
        torch.float32: 4,
        torch.float16: 2,
        torch.bfloat16: 2,
        torch.float64: 8,
    }.get(dtype, 4)

    total_elements = 0
    for param in model.parameters():
        numel = 1
        for dim in param.shape:
            numel *= dim
        total_elements += numel

    return (total_elements * bytes_per_element) / 1e9


@dataclass
class ModelConfig:
    """Configuration extracted from a model for distributed setup.

    Attributes:
        num_layers: Number of transformer layers (if detected)
        hidden_size: Hidden dimension
        num_attention_heads: Number of attention heads
        intermediate_size: MLP intermediate dimension
        vocab_size: Vocabulary size
        model_type: Model architecture type (e.g., "llama", "gpt2")
    """

    num_layers: int = 0
    hidden_size: int = 0
    num_attention_heads: int = 0
    intermediate_size: int = 0
    vocab_size: int = 0
    model_type: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "num_attention_heads": self.num_attention_heads,
            "intermediate_size": self.intermediate_size,
            "vocab_size": self.vocab_size,
            "model_type": self.model_type,
        }


def detect_model_config(model: nn.Module) -> ModelConfig:
    """Detect model configuration from structure.

    Attempts to infer transformer config from module names and shapes.

    Args:
        model: PyTorch model

    Returns:
        ModelConfig with detected values (0 for undetected)
    """
    config = ModelConfig()

    # Count layers by looking for numbered modules
    max_layer_idx = -1
    for name, _module in model.named_modules():
        name_lower = name.lower()
        if "layer" in name_lower or "block" in name_lower:
            parts = name.split(".")
            for part in parts:
                if part.isdigit():
                    max_layer_idx = max(max_layer_idx, int(part))

    if max_layer_idx >= 0:
        config = ModelConfig(num_layers=max_layer_idx + 1)

    # Try to detect hidden size from embedding or linear layers
    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding):
            config = ModelConfig(
                num_layers=config.num_layers,
                hidden_size=module.embedding_dim,
                vocab_size=module.num_embeddings,
                model_type=config.model_type,
            )
            break
        if isinstance(module, nn.Linear) and "embed" in name.lower():
            config = ModelConfig(
                num_layers=config.num_layers,
                hidden_size=module.out_features,
                model_type=config.model_type,
            )
            break

    return config


@dataclass
class WeightsSource:
    """Source for loading model weights.

    Supports various backends for weight storage and streaming.

    Attributes:
        source_type: Type of source ("huggingface", "s3", "local", "url")
        path: Path or identifier for the weights
        token: Optional authentication token
        revision: Optional model revision/commit
    """

    source_type: str
    path: str
    token: str | None = None
    revision: str | None = None

    @classmethod
    def from_huggingface(
        cls,
        model_id: str,
        token: str | None = None,
        revision: str | None = None,
    ) -> WeightsSource:
        """Create a HuggingFace weights source.

        Args:
            model_id: HuggingFace model ID (e.g., "meta-llama/Llama-2-7b")
            token: Optional auth token for gated models
            revision: Optional model revision

        Returns:
            WeightsSource configured for HuggingFace
        """
        return cls(
            source_type="huggingface",
            path=model_id,
            token=token,
            revision=revision,
        )

    @classmethod
    def from_local(cls, path: str) -> WeightsSource:
        """Create a local filesystem weights source.

        Args:
            path: Path to weights directory or file

        Returns:
            WeightsSource configured for local access
        """
        return cls(source_type="local", path=path)

    @classmethod
    def from_url(cls, url: str) -> WeightsSource:
        """Create a URL weights source.

        Args:
            url: URL to weights file

        Returns:
            WeightsSource configured for URL download
        """
        return cls(source_type="url", path=url)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "source_type": self.source_type,
            "path": self.path,
            "token": self.token is not None,  # Don't leak token
            "revision": self.revision,
        }


def validate_sharding_for_model(
    model: nn.Module,
    stage_mapping: StageMapping,
    tensor_spec: ShardingSpec | None = None,
    tp_degree: int = 1,
) -> list[str]:
    """Validate sharding configuration against model structure.

    Works with models on meta device.

    Args:
        model: PyTorch model
        stage_mapping: User-defined stage mapping
        tensor_spec: Optional tensor parallel spec (required if tp_degree > 1)
        tp_degree: Tensor parallel degree

    Returns:
        List of error messages (empty if valid)
    """
    errors = []

    # Get all module names from model
    model_modules = set(get_module_names(model))

    # Validate stage mapping
    mapping_errors = stage_mapping.validate_against_modules(model_modules)
    errors.extend(mapping_errors)

    # Validate tensor spec if provided
    if tensor_spec:
        param_shapes = get_model_structure(model)
        spec_errors = tensor_spec.validate_against_params(param_shapes, tp_degree)
        errors.extend(spec_errors)
    elif tp_degree > 1:
        errors.append("tensor_parallel > 1 but no TensorParallelSpec provided")

    return errors
