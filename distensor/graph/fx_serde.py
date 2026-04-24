"""FX graph serialization and deserialization for shard distribution.

Converts a traced ``torch.fx.GraphModule`` to a portable dict that can be
serialized with ``torch.save(weights_only=True)`` and reconstructed on a
remote worker **without executing arbitrary code**.

The graph is stored as a list of node descriptors (op, name, target, args,
kwargs).  ``call_function`` targets are resolved against an explicit
allowlist of safe functions; anything outside the allowlist causes
deserialization to fail loudly.

Used by:
- ``distensor.training.shard_loader`` (trainer side — serialize)
- ``distensor.node.shard`` (worker side — deserialize)
"""

from __future__ import annotations

import builtins
import logging
import operator
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from distensor.nn.module_registry import extract_layer_spec, reconstruct_layer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Allowlisted callable targets for call_function nodes.
# Only these are permitted during deserialization.
# ---------------------------------------------------------------------------

_SAFE_FUNCTIONS: dict[str, Any] = {}


def _qualified_name(fn: Any) -> str:
    """Return a stable qualified name for a callable."""
    mod = getattr(fn, "__module__", None) or ""
    qual = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", "")
    return f"{mod}.{qual}"


def _register_safe(module: Any, names: list[str]) -> None:
    for name in names:
        fn = getattr(module, name, None)
        if fn is not None:
            # Register under both the canonical module path and the actual
            # qualified name (which may differ, e.g. operator.add has
            # __module__=_operator).
            canonical = f"{module.__name__}.{name}"
            actual = _qualified_name(fn)
            _SAFE_FUNCTIONS[canonical] = fn
            if actual != canonical:
                _SAFE_FUNCTIONS[actual] = fn


# torch.nn.functional
_register_safe(
    F,
    [
        "relu",
        "gelu",
        "silu",
        "sigmoid",
        "tanh",
        "softmax",
        "log_softmax",
        "leaky_relu",
        "elu",
        "selu",
        "mish",
        "dropout",
        "layer_norm",
        "batch_norm",
        "group_norm",
        "linear",
        "conv1d",
        "conv2d",
        "embedding",
        "cross_entropy",
        "mse_loss",
        "scaled_dot_product_attention",
    ],
)

# torch top-level
_register_safe(
    torch,
    [
        "matmul",
        "bmm",
        "mm",
        "addmm",
        "cat",
        "stack",
        "split",
        "chunk",
        "reshape",
        "transpose",
        "permute",
        "contiguous",
        "flatten",
        "unflatten",
        "squeeze",
        "unsqueeze",
        "zeros",
        "ones",
        "full",
        "empty",
        "arange",
        "abs",
        "neg",
        "exp",
        "log",
        "sqrt",
        "rsqrt",
        "pow",
        "sum",
        "mean",
        "max",
        "min",
        "clamp",
        "where",
        "masked_fill",
        "einsum",
        "triu",
        "tril",
    ],
)

# operator module
_register_safe(
    operator,
    [
        "add",
        "sub",
        "mul",
        "truediv",
        "floordiv",
        "mod",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "and_",
        "or_",
        "not_",
        "neg",
        "getitem",
    ],
)

# builtins
_register_safe(builtins, ["getattr"])

# Tensor methods called via call_method are safe by design (they operate
# on the proxy tensor, not on host state).  No allowlist needed for those.

# TP graph-transform markers (Step 2 of the shard distribution rework). The
# import lives at the bottom of the module to keep the dependency one-way:
# tp_ops only depends on torch, so this is not a cycle.
from distensor.graph import tp_ops as _tp_ops  # noqa: E402

_register_safe(_tp_ops, ["tp_allreduce", "tp_allgather", "tp_grad_allreduce"])


def _resolve_target(qname: str) -> Any:
    """Resolve a qualified name back to the callable, or raise."""
    fn = _SAFE_FUNCTIONS.get(qname)
    if fn is not None:
        return fn
    raise ValueError(
        f"Function {qname!r} is not in the FX deserialization allowlist. "
        f"If this is a legitimate function, add it to _SAFE_FUNCTIONS in "
        f"distensor.graph.fx_serde."
    )


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _serialize_arg(arg: Any) -> Any:
    """Recursively serialize a node argument."""
    if isinstance(arg, fx.Node):
        return {"__node__": arg.name}
    if isinstance(arg, (list, tuple)):
        serialized = [_serialize_arg(a) for a in arg]
        return {"__tuple__": serialized} if isinstance(arg, tuple) else serialized
    if isinstance(arg, dict):
        return {k: _serialize_arg(v) for k, v in arg.items()}
    if isinstance(arg, slice):
        return {"__slice__": [arg.start, arg.stop, arg.step]}
    if isinstance(arg, torch.dtype):
        return {"__dtype__": str(arg)}
    # Primitives (int, float, str, bool, None) pass through
    return arg


def _deserialize_arg(arg: Any, node_map: dict[str, fx.Node]) -> Any:
    """Recursively deserialize a node argument."""
    if isinstance(arg, dict):
        if "__node__" in arg:
            return node_map[arg["__node__"]]
        if "__tuple__" in arg:
            return tuple(_deserialize_arg(a, node_map) for a in arg["__tuple__"])
        if "__slice__" in arg:
            parts = arg["__slice__"]
            return slice(parts[0], parts[1], parts[2])
        if "__dtype__" in arg:
            return getattr(torch, arg["__dtype__"].split(".")[-1])
        return {k: _deserialize_arg(v, node_map) for k, v in arg.items()}
    if isinstance(arg, list):
        return [_deserialize_arg(a, node_map) for a in arg]
    return arg


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def serialize_stage_as_fx(stage_module: fx.GraphModule) -> dict[str, Any]:
    """Serialize a traced FX GraphModule to a portable dict.

    The result can be saved with ``torch.save()`` and loaded with
    ``weights_only=True``.

    Args:
        stage_module: A traced FX GraphModule.

    Returns:
        Dict with keys ``format``, ``state_dict``, ``graph_nodes``,
        and ``module_specs``.
    """
    # Serialize graph nodes
    nodes: list[dict[str, Any]] = []
    for node in stage_module.graph.nodes:
        entry: dict[str, Any] = {
            "op": node.op,
            "name": node.name,
            "args": _serialize_arg(node.args),
            "kwargs": _serialize_arg(node.kwargs),
        }
        if node.op == "call_function":
            entry["target"] = _qualified_name(node.target)
        elif node.op in ("call_module", "get_attr"):
            entry["target"] = node.target  # string module path
        elif node.op == "call_method":
            entry["target"] = node.target  # method name string
        elif node.op == "placeholder":
            entry["target"] = node.target  # argument name
        elif node.op == "output":
            entry["target"] = "output"
        nodes.append(entry)

    # Serialize child module specs (for reconstruction)
    module_specs: dict[str, dict[str, Any]] = {}
    for name, child in stage_module.named_children():
        module_specs[name] = extract_layer_spec(name, child)

    return {
        "format": "fx_graph",
        "state_dict": stage_module.state_dict(),
        "graph_nodes": nodes,
        "module_specs": module_specs,
    }


def deserialize_fx_stage(
    payload: dict[str, Any],
    device: torch.device | str = "cpu",
) -> fx.GraphModule:
    """Deserialize a portable dict back into a runnable FX GraphModule.

    Args:
        payload: Dict produced by ``serialize_stage_as_fx()``.
        device: Target device for the reconstructed module.

    Returns:
        Runnable FX GraphModule with loaded weights.

    Raises:
        ValueError: If a call_function target is not in the allowlist,
            or if a child module type is not in the module registry.
    """
    # 1. Reconstruct child modules
    module_specs: dict[str, dict[str, Any]] = payload["module_specs"]
    children: dict[str, nn.Module] = {}
    for name, spec in module_specs.items():
        children[name] = reconstruct_layer(spec)

    # Build a container to hold the children (GraphModule expects a module root)
    root = nn.Module()
    for name, child in children.items():
        root.add_module(name, child)

    # 2. Rebuild the FX graph
    graph = fx.Graph()
    node_map: dict[str, fx.Node] = {}

    for entry in payload["graph_nodes"]:
        op = entry["op"]
        name = entry["name"]
        args = _deserialize_arg(entry["args"], node_map)
        kwargs = _deserialize_arg(entry["kwargs"], node_map)

        if op == "placeholder":
            node = graph.placeholder(name)
        elif op == "call_function":
            target = _resolve_target(entry["target"])
            node = graph.call_function(target, args=args, kwargs=kwargs)
            node.name = name
        elif op == "call_module":
            node = graph.call_module(entry["target"], args=args, kwargs=kwargs)
            node.name = name
        elif op == "call_method":
            node = graph.call_method(entry["target"], args=args, kwargs=kwargs)
            node.name = name
        elif op == "get_attr":
            node = graph.get_attr(entry["target"])
            node.name = name
        elif op == "output":
            node = graph.output(args[0] if len(args) == 1 else args)
        else:
            raise ValueError(f"Unknown FX node op: {op!r}")

        node_map[name] = node

    # 3. Build GraphModule, load state_dict, move to device
    gm = fx.GraphModule(root, graph)
    gm.load_state_dict(payload["state_dict"])
    gm.to(device)
    return gm
