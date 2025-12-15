"""Model profiling for resource estimation."""

from distensor.mesh.types import LayerProfile, ModelProfile

# Type checking import for nn.Module
try:
    from torch import nn
except ImportError:
    nn = None  # type: ignore[assignment, misc]

# Bytes per parameter for different dtypes
_DTYPE_BYTES = {
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
    "float64": 8,
    "int32": 4,
    "int64": 8,
    "int16": 2,
    "int8": 1,
}

# Multiplier for optimizer state memory (Adam: params + momentum + variance)
_OPTIMIZER_STATE_MULTIPLIER = 3

# Layer type classification patterns
_LAYER_TYPE_PATTERNS = {
    "attention": ["attention", "attn", "multihead"],
    "mlp": ["mlp", "feedforward", "ff", "linear"],
    "embedding": ["embedding", "embed"],
    "normalization": ["layernorm", "batchnorm", "groupnorm", "rmsnorm", "norm"],
    "convolution": ["conv1d", "conv2d", "conv3d", "conv"],
    "pooling": ["pool", "avgpool", "maxpool"],
    "dropout": ["dropout"],
    "activation": ["relu", "gelu", "silu", "tanh", "sigmoid"],
}


def _classify_layer_type(name: str, module_type: str) -> str:
    """Classify layer type based on name and module type."""
    name_lower = name.lower()
    type_lower = module_type.lower()

    for layer_type, patterns in _LAYER_TYPE_PATTERNS.items():
        for pattern in patterns:
            if pattern in name_lower or pattern in type_lower:
                return layer_type

    return "other"


def _estimate_flops_for_linear(in_features: int, out_features: int) -> int:
    """Estimate FLOPs for a linear layer (2 * in * out for matmul)."""
    return 2 * in_features * out_features


def _estimate_flops_for_attention(
    seq_len: int,
    hidden_dim: int,
    num_heads: int,  # noqa: ARG001
) -> int:
    """Estimate FLOPs for self-attention (rough estimate)."""
    # Q, K, V projections
    qkv_flops = 3 * 2 * hidden_dim * hidden_dim
    # Attention scores: Q @ K^T
    attn_flops = 2 * seq_len * hidden_dim * seq_len
    # Attention output: scores @ V
    output_flops = 2 * seq_len * seq_len * hidden_dim
    # Output projection
    proj_flops = 2 * hidden_dim * hidden_dim
    return qkv_flops + attn_flops + output_flops + proj_flops


def profile_model(model: "nn.Module") -> ModelProfile:  # type: ignore[name-defined]
    """Profile a PyTorch model for resource estimation.

    This performs static analysis of the model to count parameters,
    estimate memory requirements, and approximate FLOPs. Works on CPU
    and can handle models on meta device.

    Args:
        model: PyTorch model to profile

    Returns:
        ModelProfile with resource estimates

    Example:
        >>> import torch.nn as nn
        >>> import distensor as ds
        >>> model = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 10))
        >>> profile = ds.profile_model(model)
        >>> print(f"Total params: {profile.total_params:,}")
    """
    import torch

    total_params = 0
    trainable_params = 0
    param_memory_bytes = 0
    layer_breakdown: dict[str, LayerProfile] = {}
    recommendations: list[str] = []

    # Count parameters and estimate memory
    for name, module in model.named_modules():
        module_params = 0
        module_trainable = 0
        module_memory = 0

        for _param_name, param in module.named_parameters(recurse=False):
            param_count = param.numel()
            param_bytes = param_count * _get_dtype_bytes(param.dtype)

            module_params += param_count
            module_memory += param_bytes

            if param.requires_grad:
                module_trainable += param_count

        if module_params > 0:
            module_type = type(module).__name__
            layer_type = _classify_layer_type(name, module_type)

            # Estimate FLOPs based on layer type
            estimated_flops = 0
            if isinstance(module, torch.nn.Linear):
                estimated_flops = _estimate_flops_for_linear(
                    module.in_features, module.out_features
                )
            elif isinstance(module, torch.nn.Conv2d):
                # Rough estimate: kernel_size^2 * in_channels * out_channels * output_size
                # Assume output_size ~= input_size for simplicity
                estimated_flops = (
                    module.kernel_size[0]
                    * module.kernel_size[1]
                    * module.in_channels
                    * module.out_channels
                    * 2
                )

            layer_breakdown[name or "root"] = LayerProfile(
                name=name or "root",
                layer_type=layer_type,
                params=module_params,
                memory_bytes=module_memory,
                estimated_flops=estimated_flops,
            )

        total_params += module_params
        trainable_params += module_trainable
        param_memory_bytes += module_memory

    # Deduplicate: only count parameters from leaf modules
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_memory_bytes = sum(p.numel() * _get_dtype_bytes(p.dtype) for p in model.parameters())

    # Estimate activation memory (rough heuristic: 2x param memory per sample)
    estimated_activation_memory = param_memory_bytes * 2

    # Calculate total FLOPs
    estimated_flops = sum(lp.estimated_flops for lp in layer_breakdown.values())

    # Generate recommendations
    if total_params > 1_000_000_000:
        recommendations.append("Large model (>1B params): Consider pipeline parallelism")
    if total_params > 100_000_000:
        recommendations.append(
            "Medium-large model: Consider tensor parallelism for attention layers"
        )
    if trainable_params < total_params:
        frozen_pct = (total_params - trainable_params) / total_params * 100
        recommendations.append(f"{frozen_pct:.1f}% of parameters frozen - memory savings possible")

    return ModelProfile(
        total_params=total_params,
        trainable_params=trainable_params,
        param_memory_bytes=param_memory_bytes,
        estimated_activation_memory_bytes=estimated_activation_memory,
        estimated_flops_per_sample=estimated_flops,
        layer_breakdown=layer_breakdown,
        recommendations=recommendations,
    )


def _get_dtype_bytes(dtype: "torch.dtype") -> int:  # type: ignore[name-defined]  # noqa: F821
    """Get bytes per element for a torch dtype."""
    import torch

    dtype_map = {
        torch.float32: 4,
        torch.float16: 2,
        torch.bfloat16: 2,
        torch.float64: 8,
        torch.int32: 4,
        torch.int64: 8,
        torch.int16: 2,
        torch.int8: 1,
        torch.uint8: 1,
        torch.bool: 1,
    }
    return dtype_map.get(dtype, 4)


def estimate_training_memory(
    profile: ModelProfile,
    batch_size: int = 1,
    optimizer: str = "adam",
) -> dict[str, int]:
    """Estimate total memory required for training.

    Args:
        profile: Model profile from profile_model()
        batch_size: Training batch size
        optimizer: Optimizer type (adam, sgd, etc.)

    Returns:
        Dict with memory breakdown in bytes
    """
    # Parameter memory
    param_mem = profile.param_memory_bytes

    # Gradient memory (same as params for most cases)
    grad_mem = param_mem

    # Optimizer state memory
    if optimizer.lower() == "adam":
        optimizer_mem = param_mem * 2  # momentum + variance
    elif optimizer.lower() == "sgd":
        optimizer_mem = param_mem  # momentum only if used
    else:
        optimizer_mem = param_mem * 2  # Conservative estimate

    # Activation memory (scales with batch size)
    activation_mem = profile.estimated_activation_memory_bytes * batch_size

    return {
        "parameters": param_mem,
        "gradients": grad_mem,
        "optimizer_state": optimizer_mem,
        "activations": activation_mem,
        "total": param_mem + grad_mem + optimizer_mem + activation_mem,
    }
