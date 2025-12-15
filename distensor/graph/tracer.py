"""PyTorch FX model tracing with strict mode and actionable error reporting."""

from typing import Any

import torch.fx as fx
import torch.nn as nn

from distensor.core.exceptions import TraceabilityError


def trace_model(
    model: nn.Module,
    concrete_args: dict[str, Any] | None = None,
) -> fx.GraphModule:
    """Trace a PyTorch model using torch.fx.symbolic_trace.

    This function performs strict FX tracing with no fallbacks. If tracing
    fails, a TraceabilityError is raised with actionable diagnostics.

    Args:
        model: PyTorch model to trace
        concrete_args: Optional dict of argument names to concrete values
            for resolving dynamic control flow

    Returns:
        fx.GraphModule: The traced graph module

    Raises:
        TraceabilityError: If model is not traceable, with diagnostics

    Example:
        >>> import torch.nn as nn
        >>> from distensor.graph import trace_model
        >>> model = nn.Sequential(nn.Linear(10, 5), nn.ReLU())
        >>> traced = trace_model(model)
        >>> print(traced.graph)
    """
    try:
        return fx.symbolic_trace(model, concrete_args=concrete_args)
    except Exception as e:
        raise _wrap_trace_error(e, model) from e


def _wrap_trace_error(error: Exception, model: nn.Module) -> TraceabilityError:
    """Wrap a tracing exception with actionable diagnostics."""
    error_msg = str(error)
    error_type = type(error).__name__

    # Extract useful context
    model_name = model.__class__.__name__
    details: dict[str, Any] = {
        "model_class": model_name,
        "error_type": error_type,
        "original_error": error_msg,
    }

    # Analyze error and provide suggestions
    suggestion = _get_suggestion(error_msg, error_type)
    if suggestion:
        details["suggestion"] = suggestion

    # Find problematic module if possible
    problematic_module = _find_problematic_module(error_msg, model)
    if problematic_module:
        details["problematic_module"] = problematic_module

    message = (
        f"Failed to trace model '{model_name}': {error_msg}\n"
        f"Ensure the model is fully compatible with torch.fx.symbolic_trace()."
    )
    if suggestion:
        message += f"\nSuggestion: {suggestion}"

    return TraceabilityError(message, details)


def _get_suggestion(error_msg: str, error_type: str) -> str | None:
    """Get an actionable suggestion based on error patterns."""
    error_lower = error_msg.lower()

    if "data-dependent" in error_lower or "dynamic" in error_lower:
        return (
            "Model contains data-dependent control flow. "
            "Use concrete_args to provide fixed values, or refactor "
            "to remove dynamic conditionals."
        )

    if "symbolic" in error_lower and "bool" in error_lower:
        return (
            "Model uses tensor values in boolean context. "
            "Replace 'if tensor:' with explicit comparisons and use "
            "concrete_args for known branches."
        )

    if "getattr" in error_lower or "proxy" in error_lower:
        return (
            "Model accesses dynamic attributes. "
            "Ensure all attribute access is static and known at trace time."
        )

    if "not supported" in error_lower:
        return (
            "Model uses an operation not supported by FX tracing. "
            "Replace with an equivalent supported operation or wrap in "
            "a custom leaf module using fx.wrap()."
        )

    if error_type == "TypeError":
        return (
            "Type mismatch during tracing. "
            "Ensure all operations use tensors or supported types."
        )

    if "meta" in error_lower:
        return (
            "Model may have tensors on meta device. "
            "Ensure model is on CPU or CUDA before tracing."
        )

    return None


def _find_problematic_module(error_msg: str, model: nn.Module) -> str | None:
    """Try to identify which module caused the tracing failure."""
    # Look for module names mentioned in the error
    for name, _module in model.named_modules():
        if name and name in error_msg:
            return name

    # Check for common patterns
    if "forward" in error_msg.lower():
        # Try to find which module's forward is mentioned
        for name, module in model.named_modules():
            module_class = module.__class__.__name__
            if module_class in error_msg:
                return name or module_class

    return None


def is_traceable(model: nn.Module, concrete_args: dict[str, Any] | None = None) -> bool:
    """Check if a model is traceable without raising an exception.

    Args:
        model: PyTorch model to check
        concrete_args: Optional concrete args for tracing

    Returns:
        True if model can be traced, False otherwise
    """
    try:
        trace_model(model, concrete_args)
        return True
    except TraceabilityError:
        return False


def get_graph_signature(graph_module: fx.GraphModule) -> dict[str, Any]:
    """Extract signature information from a traced graph.

    Args:
        graph_module: Traced FX GraphModule

    Returns:
        Dict with input/output signature info
    """
    graph = graph_module.graph

    inputs: list[str] = []
    outputs: list[str] = []

    for node in graph.nodes:
        if node.op == "placeholder":
            inputs.append(node.name)
        elif node.op == "output":
            # Output args can be tuples
            if isinstance(node.args[0], (list, tuple)):
                outputs.extend(str(arg) for arg in node.args[0])
            else:
                outputs.append(str(node.args[0]))

    return {
        "inputs": inputs,
        "outputs": outputs,
        "num_nodes": len(graph.nodes),
    }

