"""Node classification and information for FX graph analysis."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

import torch.nn as nn

if TYPE_CHECKING:
    import torch.fx as fx


# Map torch.nn module types to categories
_MODULE_TYPE_CATEGORIES: dict[type, NodeCategory] = {}


def _init_module_categories() -> None:
    """Initialize module type to category mapping after enum is defined."""
    global _MODULE_TYPE_CATEGORIES
    _MODULE_TYPE_CATEGORIES = {
        nn.Linear: NodeCategory.LINEAR,
        nn.Embedding: NodeCategory.EMBEDDING,
        nn.LayerNorm: NodeCategory.NORM,
        nn.BatchNorm1d: NodeCategory.NORM,
        nn.BatchNorm2d: NodeCategory.NORM,
        nn.GroupNorm: NodeCategory.NORM,
        nn.ReLU: NodeCategory.ACTIVATION,
        nn.GELU: NodeCategory.ACTIVATION,
        nn.SiLU: NodeCategory.ACTIVATION,
        nn.Tanh: NodeCategory.ACTIVATION,
        nn.Sigmoid: NodeCategory.ACTIVATION,
        nn.Softmax: NodeCategory.ACTIVATION,
        nn.LeakyReLU: NodeCategory.ACTIVATION,
        nn.ELU: NodeCategory.ACTIVATION,
        nn.Dropout: NodeCategory.OTHER,
        nn.Flatten: NodeCategory.MEMORY,
    }


class NodeCategory(Enum):
    """Categories for classifying FX graph nodes.

    Attributes:
        EMBEDDING: Embedding lookups
        ATTENTION: Self/cross attention operations
        LINEAR: Linear/projection layers
        NORM: LayerNorm, RMSNorm, BatchNorm, etc.
        ACTIVATION: ReLU, GELU, SiLU, etc.
        MEMORY: Reshape, transpose, contiguous, view
        OTHER: Other operations
    """

    EMBEDDING = "embedding"
    ATTENTION = "attention"
    LINEAR = "linear"
    NORM = "norm"
    ACTIVATION = "activation"
    MEMORY = "memory"
    OTHER = "other"


# Patterns for classifying nodes by their target name or type
_CATEGORY_PATTERNS: dict[NodeCategory, tuple[str, ...]] = {
    NodeCategory.EMBEDDING: ("embedding", "embed"),
    NodeCategory.ATTENTION: (
        "attention",
        "attn",
        "multihead",
        "self_attn",
        "cross_attn",
        "scaled_dot_product",
    ),
    NodeCategory.LINEAR: ("linear", "fc", "proj", "dense", "matmul", "mm", "bmm"),
    NodeCategory.NORM: (
        "layernorm",
        "layer_norm",
        "batchnorm",
        "batch_norm",
        "groupnorm",
        "group_norm",
        "rmsnorm",
        "rms_norm",
        "norm",
    ),
    NodeCategory.ACTIVATION: (
        "relu",
        "gelu",
        "silu",
        "tanh",
        "sigmoid",
        "softmax",
        "leaky_relu",
        "elu",
        "swish",
        "mish",
    ),
    NodeCategory.MEMORY: (
        "reshape",
        "view",
        "transpose",
        "permute",
        "contiguous",
        "flatten",
        "squeeze",
        "unsqueeze",
        "expand",
        "repeat",
        "cat",
        "stack",
        "split",
        "chunk",
    ),
}


def classify_node(
    node: fx.Node,
    graph_module: fx.GraphModule | None = None,
) -> NodeCategory:
    """Classify an FX node into a category.

    Args:
        node: FX graph node to classify
        graph_module: Optional traced GraphModule for looking up module types

    Returns:
        NodeCategory for this node
    """
    # Initialize module categories on first call
    if not _MODULE_TYPE_CATEGORIES:
        _init_module_categories()

    # For call_module nodes, try to look up the actual module type
    if node.op == "call_module" and graph_module is not None:
        try:
            module = graph_module.get_submodule(str(node.target))
            module_type = type(module)
            if module_type in _MODULE_TYPE_CATEGORIES:
                return _MODULE_TYPE_CATEGORIES[module_type]
            # Check base classes
            for base in module_type.__mro__:
                if base in _MODULE_TYPE_CATEGORIES:
                    return _MODULE_TYPE_CATEGORIES[base]
        except AttributeError:
            pass

    target_str = _get_target_string(node)

    for category, patterns in _CATEGORY_PATTERNS.items():
        for pattern in patterns:
            if pattern in target_str:
                return category

    return NodeCategory.OTHER


def _get_target_string(node: fx.Node) -> str:
    """Get a normalized string representation of the node target."""
    target = node.target

    if isinstance(target, str):
        return target.lower()

    # Handle callable targets (functions, methods)
    if callable(target):
        name = getattr(target, "__name__", "")
        module = getattr(target, "__module__", "")
        return f"{module}.{name}".lower()

    return str(target).lower()


@dataclass(frozen=True)
class NodeInfo:
    """Information about an analyzed FX graph node.

    Attributes:
        name: Node name in the graph
        category: Classification category
        module_name: Name of the module (for call_module nodes)
        target: String representation of the node target
        estimated_flops: Estimated FLOPs for this operation
        estimated_memory_bytes: Estimated output memory in bytes
        input_shapes: Shapes of input tensors
        output_shape: Shape of output tensor
    """

    name: str
    category: NodeCategory
    module_name: str | None = None
    target: str = ""
    estimated_flops: int = 0
    estimated_memory_bytes: int = 0
    input_shapes: tuple[tuple[int, ...], ...] = ()
    output_shape: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "name": self.name,
            "category": self.category.value,
            "module_name": self.module_name,
            "target": self.target,
            "estimated_flops": self.estimated_flops,
            "estimated_memory_bytes": self.estimated_memory_bytes,
            "input_shapes": [list(s) for s in self.input_shapes],
            "output_shape": list(self.output_shape),
        }


def get_node_module_name(node: fx.Node) -> str | None:
    """Get the module name for a call_module node.

    Args:
        node: FX graph node

    Returns:
        Module name string, or None if not a call_module node
    """
    if node.op == "call_module":
        return str(node.target)
    return None
