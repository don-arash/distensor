"""Compute and memory estimation for FX graph nodes."""

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    import torch.fx as fx

# Bytes per element for different dtypes
_DTYPE_BYTES: dict[torch.dtype, int] = {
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


def get_dtype_bytes(dtype: torch.dtype) -> int:
    """Get bytes per element for a torch dtype.

    Args:
        dtype: PyTorch dtype

    Returns:
        Number of bytes per element
    """
    return _DTYPE_BYTES.get(dtype, 4)


def estimate_linear_flops(
    in_features: int,
    out_features: int,
    batch_size: int = 1,
    seq_len: int = 1,
) -> int:
    """Estimate FLOPs for a linear layer.

    FLOPs = 2 * batch * seq * in_features * out_features
    (multiply-add counted as 2 ops)

    Args:
        in_features: Input feature dimension
        out_features: Output feature dimension
        batch_size: Batch size
        seq_len: Sequence length

    Returns:
        Estimated FLOPs
    """
    return 2 * batch_size * seq_len * in_features * out_features


def estimate_matmul_flops(
    shape_a: tuple[int, ...],
    shape_b: tuple[int, ...],
) -> int:
    """Estimate FLOPs for a matrix multiplication.

    Args:
        shape_a: Shape of first matrix
        shape_b: Shape of second matrix

    Returns:
        Estimated FLOPs
    """
    if len(shape_a) < 2 or len(shape_b) < 2:
        return 0

    # Get batch dimensions
    batch_dims_a = shape_a[:-2]
    batch_dims_b = shape_b[:-2]

    # Broadcast batch dimensions
    batch_size = 1
    for dim in batch_dims_a:
        batch_size *= dim
    for dim in batch_dims_b:
        if dim not in batch_dims_a:
            batch_size *= dim

    m, k = shape_a[-2], shape_a[-1]
    n = shape_b[-1]

    return 2 * batch_size * m * k * n


def estimate_attention_flops(
    batch_size: int,
    seq_len: int,
    hidden_dim: int,
    num_heads: int,  # noqa: ARG001
) -> int:
    """Estimate FLOPs for self-attention.

    Includes Q, K, V projections, attention scores, and output projection.

    Args:
        batch_size: Batch size
        seq_len: Sequence length
        hidden_dim: Hidden dimension
        num_heads: Number of attention heads (not used but kept for API)

    Returns:
        Estimated FLOPs
    """
    # Q, K, V projections: 3 * 2 * batch * seq * hidden * hidden
    qkv_flops = 3 * 2 * batch_size * seq_len * hidden_dim * hidden_dim

    # Attention scores: batch * heads * seq * head_dim * seq
    # Simplified: 2 * batch * seq^2 * hidden
    attn_scores_flops = 2 * batch_size * seq_len * seq_len * hidden_dim

    # Attention output: batch * heads * seq * seq * head_dim
    # Simplified: 2 * batch * seq^2 * hidden
    attn_output_flops = 2 * batch_size * seq_len * seq_len * hidden_dim

    # Output projection: 2 * batch * seq * hidden * hidden
    proj_flops = 2 * batch_size * seq_len * hidden_dim * hidden_dim

    return qkv_flops + attn_scores_flops + attn_output_flops + proj_flops


def estimate_embedding_flops(
    batch_size: int,
    seq_len: int,
    vocab_size: int,  # noqa: ARG001
    hidden_dim: int,  # noqa: ARG001
) -> int:
    """Estimate FLOPs for embedding lookup.

    Embedding is memory-bound, not compute-bound, so FLOPs are minimal.

    Args:
        batch_size: Batch size
        seq_len: Sequence length
        vocab_size: Vocabulary size (not used)
        hidden_dim: Embedding dimension (not used)

    Returns:
        Estimated FLOPs (essentially 0 for lookup)
    """
    # Embedding lookup is O(batch * seq) for indexing
    return batch_size * seq_len


def estimate_norm_flops(
    batch_size: int,
    seq_len: int,
    hidden_dim: int,
) -> int:
    """Estimate FLOPs for normalization layers.

    LayerNorm: mean, variance, normalize = ~5 ops per element

    Args:
        batch_size: Batch size
        seq_len: Sequence length
        hidden_dim: Hidden dimension

    Returns:
        Estimated FLOPs
    """
    num_elements = batch_size * seq_len * hidden_dim
    return 5 * num_elements


def estimate_activation_flops(
    batch_size: int,
    seq_len: int,
    hidden_dim: int,
    activation: str = "relu",
) -> int:
    """Estimate FLOPs for activation functions.

    Args:
        batch_size: Batch size
        seq_len: Sequence length
        hidden_dim: Hidden dimension
        activation: Activation function name

    Returns:
        Estimated FLOPs
    """
    num_elements = batch_size * seq_len * hidden_dim

    # FLOPs per element for different activations
    flops_per_element = {
        "relu": 1,
        "gelu": 8,  # Approximation using tanh
        "silu": 4,  # x * sigmoid(x)
        "tanh": 6,
        "sigmoid": 4,
        "softmax": 5,  # exp + sum + div
    }

    ops = flops_per_element.get(activation.lower(), 1)
    return ops * num_elements


def estimate_tensor_memory(
    shape: tuple[int, ...],
    dtype: torch.dtype = torch.float32,
) -> int:
    """Estimate memory for a tensor.

    Args:
        shape: Tensor shape
        dtype: Tensor dtype

    Returns:
        Memory in bytes
    """
    numel = 1
    for dim in shape:
        numel *= dim
    return numel * get_dtype_bytes(dtype)


def estimate_conv2d_flops(
    batch_size: int,
    in_channels: int,
    out_channels: int,
    kernel_size: tuple[int, int],
    output_size: tuple[int, int],
) -> int:
    """Estimate FLOPs for a 2D convolution.

    Args:
        batch_size: Batch size
        in_channels: Input channels
        out_channels: Output channels
        kernel_size: (height, width) of kernel
        output_size: (height, width) of output

    Returns:
        Estimated FLOPs
    """
    k_h, k_w = kernel_size
    o_h, o_w = output_size

    # Each output element: 2 * in_channels * kernel_h * kernel_w
    flops_per_output = 2 * in_channels * k_h * k_w
    total_outputs = batch_size * out_channels * o_h * o_w

    return flops_per_output * total_outputs


def estimate_node_resources(
    node: "fx.Node",
    shapes: dict[str, tuple[int, ...]],
    dtype: torch.dtype = torch.float32,
) -> tuple[int, int]:
    """Estimate FLOPs and memory for an FX node.

    Args:
        node: FX graph node
        shapes: Dict of node name to output shape
        dtype: Default dtype for memory estimation

    Returns:
        Tuple of (flops, memory_bytes)
    """
    target_str = str(node.target).lower()
    output_shape = shapes.get(node.name, ())

    # Get input shapes
    input_shapes = []
    for arg in node.args:
        if hasattr(arg, "name") and arg.name in shapes:
            input_shapes.append(shapes[arg.name])

    flops = 0
    memory_bytes = estimate_tensor_memory(output_shape, dtype)

    # Estimate based on operation type
    if "linear" in target_str or node.op == "call_module":
        if input_shapes and output_shape:
            in_features = input_shapes[0][-1] if input_shapes[0] else 0
            out_features = output_shape[-1] if output_shape else 0
            batch_seq = 1
            for dim in output_shape[:-1]:
                batch_seq *= dim
            flops = estimate_linear_flops(in_features, out_features, batch_seq, 1)

    elif "matmul" in target_str or "mm" in target_str or "bmm" in target_str:
        if len(input_shapes) >= 2:
            flops = estimate_matmul_flops(input_shapes[0], input_shapes[1])

    elif any(x in target_str for x in ["relu", "gelu", "silu", "tanh", "sigmoid"]) and output_shape:
        num_elements = 1
        for dim in output_shape:
            num_elements *= dim
        flops = estimate_activation_flops(1, 1, num_elements)

    elif "norm" in target_str and output_shape:
        num_elements = 1
        for dim in output_shape:
            num_elements *= dim
        flops = 5 * num_elements

    return flops, memory_bytes

