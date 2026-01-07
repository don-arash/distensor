"""Shared visualization utilities for DOT/Mermaid graph generation.

This module provides common formatting and helper functions used by
visualization modules across distensor (graph, mesh, sync).
"""

from __future__ import annotations


def format_bytes(b: int) -> str:
    """Format bytes as human-readable string.

    Args:
        b: Number of bytes.

    Returns:
        Formatted string (e.g., "1.5MB", "256KB").

    Example:
        >>> format_bytes(1536)
        '1.5KB'
        >>> format_bytes(1_000_000_000)
        '953.67MB'
    """
    if b < 1024:
        return f"{b}B"
    elif b < 1024 * 1024:
        return f"{b / 1024:.1f}KB"
    elif b < 1024 * 1024 * 1024:
        return f"{b / (1024 * 1024):.1f}MB"
    else:
        return f"{b / (1024 * 1024 * 1024):.2f}GB"


def format_flops(flops: int) -> str:
    """Format FLOPs as human-readable string.

    Args:
        flops: Number of floating point operations.

    Returns:
        Formatted string (e.g., "1.5M FLOPs", "2.3G FLOPs").

    Example:
        >>> format_flops(1_500_000)
        '1.5M FLOPs'
        >>> format_flops(500)
        '500 FLOPs'
    """
    if flops < 1000:
        return f"{flops} FLOPs"
    elif flops < 1_000_000:
        return f"{flops / 1000:.1f}K FLOPs"
    elif flops < 1_000_000_000:
        return f"{flops / 1_000_000:.1f}M FLOPs"
    else:
        return f"{flops / 1_000_000_000:.2f}G FLOPs"


def format_shape(shape: tuple[int, ...]) -> str:
    """Format tensor shape as string.

    Args:
        shape: Tensor shape tuple.

    Returns:
        Formatted string (e.g., "512x256x10").

    Example:
        >>> format_shape((512, 256, 10))
        '512x256x10'
        >>> format_shape(())
        '?'
    """
    if not shape:
        return "?"
    return "x".join(str(d) for d in shape)


def sanitize_dot_id(name: str) -> str:
    """Sanitize a name for use as a DOT graph identifier.

    DOT identifiers cannot contain dots, dashes, or other special characters.

    Args:
        name: Original name (may contain dots, dashes, etc.).

    Returns:
        Sanitized identifier safe for DOT.

    Example:
        >>> sanitize_dot_id("layer.0.weight")
        'layer_0_weight'
    """
    return name.replace(".", "_").replace("-", "_").replace("/", "_")


def short_id(identifier: str, *, max_len: int = 10) -> str:
    """Shorten an identifier for display.

    Args:
        identifier: Original identifier.
        max_len: Maximum length before truncation.

    Returns:
        Shortened identifier.

    Example:
        >>> short_id("very-long-worker-identifier-123", max_len=10)
        'very-long-'
    """
    if len(identifier) <= max_len:
        return identifier
    return identifier[:max_len]


def make_node_id(
    *,
    dp_rank: int | None = None,
    tp_rank: int | None = None,
    pp_stage: int | None = None,
) -> str:
    """Generate a DOT node ID from parallelism coordinates.

    Args:
        dp_rank: Data parallel rank.
        tp_rank: Tensor parallel rank.
        pp_stage: Pipeline parallel stage.

    Returns:
        Node ID string like "D0_P1_T2".

    Example:
        >>> make_node_id(dp_rank=0, tp_rank=1, pp_stage=2)
        'D0_P2_T1'
    """
    parts = []
    if dp_rank is not None:
        parts.append(f"D{dp_rank}")
    if pp_stage is not None:
        parts.append(f"P{pp_stage}")
    if tp_rank is not None:
        parts.append(f"T{tp_rank}")
    return "_".join(parts) if parts else "node"
