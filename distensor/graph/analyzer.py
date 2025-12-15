"""Graph analysis for traced PyTorch models."""

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn

from distensor.graph.estimator import estimate_node_resources, get_dtype_bytes
from distensor.graph.node import (
    NodeInfo,
    classify_node,
    get_node_module_name,
)
from distensor.graph.tracer import trace_model


@dataclass
class AnalyzedGraph:
    """Result of analyzing a traced PyTorch model.

    Attributes:
        fx_graph: The traced FX graph
        nodes: List of analyzed node information
        total_params: Total parameter count
        total_flops: Total estimated FLOPs
        peak_memory_bytes: Peak memory estimate in bytes
        module_list: Module names in execution order
        parameter_shapes: Parameter name to shape mapping
    """

    fx_graph: fx.Graph
    nodes: list[NodeInfo] = field(default_factory=list)
    total_params: int = 0
    total_flops: int = 0
    peak_memory_bytes: int = 0
    module_list: list[str] = field(default_factory=list)
    parameter_shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "nodes": [n.to_dict() for n in self.nodes],
            "total_params": self.total_params,
            "total_flops": self.total_flops,
            "peak_memory_bytes": self.peak_memory_bytes,
            "module_list": self.module_list,
            "parameter_shapes": {k: list(v) for k, v in self.parameter_shapes.items()},
        }


class GraphAnalyzer:
    """Analyzer for PyTorch model graphs using FX tracing.

    Example:
        >>> import torch.nn as nn
        >>> from distensor.graph import GraphAnalyzer
        >>> model = nn.Sequential(nn.Linear(512, 256), nn.ReLU())
        >>> analyzer = GraphAnalyzer(model)
        >>> result = analyzer.analyze()
        >>> print(f"Total params: {result.total_params:,}")
    """

    def __init__(
        self,
        model: nn.Module,
        concrete_args: dict[str, Any] | None = None,
    ) -> None:
        """Initialize analyzer with a model.

        Args:
            model: PyTorch model to analyze
            concrete_args: Optional concrete args for FX tracing
        """
        self._model = model
        self._concrete_args = concrete_args
        self._traced: fx.GraphModule | None = None
        self._analyzed: AnalyzedGraph | None = None

    def analyze(
        self,
        example_input: torch.Tensor | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> AnalyzedGraph:
        """Trace and analyze the model.

        Args:
            example_input: Optional example input for shape inference
            dtype: Default dtype for memory estimation

        Returns:
            AnalyzedGraph with analysis results
        """
        # Trace the model
        self._traced = trace_model(self._model, self._concrete_args)

        # Collect parameter info
        parameter_shapes = self._collect_parameters()
        total_params = sum(
            self._shape_numel(shape) for shape in parameter_shapes.values()
        )

        # Analyze nodes
        nodes, shapes = self._analyze_nodes(example_input, dtype)

        # Calculate totals
        total_flops = sum(n.estimated_flops for n in nodes)
        peak_memory = self._estimate_peak_memory(nodes, shapes, dtype)

        # Get module list in execution order
        module_list = self._get_module_execution_order()

        self._analyzed = AnalyzedGraph(
            fx_graph=self._traced.graph,
            nodes=nodes,
            total_params=total_params,
            total_flops=total_flops,
            peak_memory_bytes=peak_memory,
            module_list=module_list,
            parameter_shapes=parameter_shapes,
        )
        return self._analyzed

    def get_critical_path(self) -> list[NodeInfo]:
        """Get the longest dependency chain in the graph.

        Returns:
            List of NodeInfo representing the critical path
        """
        if not self._analyzed:
            self.analyze()
        assert self._analyzed is not None

        # Build dependency graph
        node_map = {n.name: n for n in self._analyzed.nodes}
        depths: dict[str, int] = {}
        parents: dict[str, str | None] = {}

        for fx_node in self._analyzed.fx_graph.nodes:
            deps = []
            for arg in fx_node.args:
                if hasattr(arg, "name") and arg.name in depths:
                    deps.append((depths[arg.name], arg.name))

            if deps:
                max_depth, parent = max(deps, key=lambda x: x[0])
                depths[fx_node.name] = max_depth + 1
                parents[fx_node.name] = parent
            else:
                depths[fx_node.name] = 0
                parents[fx_node.name] = None

        # Find end of critical path
        if not depths:
            return []

        end_node = max(depths.keys(), key=lambda k: depths[k])

        # Trace back
        path: list[NodeInfo] = []
        current: str | None = end_node
        while current is not None:
            if current in node_map:
                path.append(node_map[current])
            current = parents.get(current)

        return list(reversed(path))

    def get_compute_distribution(self) -> dict[str, float]:
        """Get compute fraction per module.

        Returns:
            Dict mapping module name to fraction of total FLOPs
        """
        if not self._analyzed:
            self.analyze()
        assert self._analyzed is not None

        if self._analyzed.total_flops == 0:
            return {}

        distribution: dict[str, float] = {}
        for node in self._analyzed.nodes:
            key = node.module_name or node.name
            if key not in distribution:
                distribution[key] = 0.0
            distribution[key] += node.estimated_flops / self._analyzed.total_flops

        return distribution

    def get_memory_distribution(self) -> dict[str, int]:
        """Get memory usage per module.

        Returns:
            Dict mapping module name to memory in bytes
        """
        if not self._analyzed:
            self.analyze()
        assert self._analyzed is not None

        distribution: dict[str, int] = {}
        for node in self._analyzed.nodes:
            key = node.module_name or node.name
            if key not in distribution:
                distribution[key] = 0
            distribution[key] += node.estimated_memory_bytes

        return distribution

    def _collect_parameters(self) -> dict[str, tuple[int, ...]]:
        """Collect parameter shapes from the model."""
        shapes: dict[str, tuple[int, ...]] = {}
        for name, param in self._model.named_parameters():
            shapes[name] = tuple(param.shape)
        return shapes

    def _analyze_nodes(
        self,
        example_input: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> tuple[list[NodeInfo], dict[str, tuple[int, ...]]]:
        """Analyze FX graph nodes."""
        assert self._traced is not None

        nodes: list[NodeInfo] = []
        shapes: dict[str, tuple[int, ...]] = {}

        # Try to infer shapes if example input provided
        if example_input is not None:
            shapes = self._infer_shapes(example_input)

        for fx_node in self._traced.graph.nodes:
            if fx_node.op in ("placeholder", "output"):
                continue

            category = classify_node(fx_node, self._traced)
            module_name = get_node_module_name(fx_node)
            target_str = str(fx_node.target)

            # Get input shapes for this node
            input_shapes: list[tuple[int, ...]] = []
            for arg in fx_node.args:
                if hasattr(arg, "name") and arg.name in shapes:
                    input_shapes.append(shapes[arg.name])

            output_shape = shapes.get(fx_node.name, ())

            # Estimate resources
            flops, memory = estimate_node_resources(fx_node, shapes, dtype)

            node_info = NodeInfo(
                name=fx_node.name,
                category=category,
                module_name=module_name,
                target=target_str,
                estimated_flops=flops,
                estimated_memory_bytes=memory,
                input_shapes=tuple(input_shapes),
                output_shape=output_shape,
            )
            nodes.append(node_info)

        return nodes, shapes

    def _infer_shapes(
        self,
        example_input: torch.Tensor,
    ) -> dict[str, tuple[int, ...]]:
        """Infer tensor shapes by running the model with example input."""
        assert self._traced is not None

        shapes: dict[str, tuple[int, ...]] = {}

        # Use ShapeProp if available, otherwise run forward
        try:
            from torch.fx.passes.shape_prop import ShapeProp

            ShapeProp(self._traced).propagate(example_input)

            for node in self._traced.graph.nodes:
                if hasattr(node, "meta") and "tensor_meta" in node.meta:
                    meta = node.meta["tensor_meta"]
                    if hasattr(meta, "shape"):
                        shapes[node.name] = tuple(meta.shape)
        except Exception:
            # Fallback: just use input shape for placeholder
            for node in self._traced.graph.nodes:
                if node.op == "placeholder":
                    shapes[node.name] = tuple(example_input.shape)

        return shapes

    def _estimate_peak_memory(
        self,
        nodes: list[NodeInfo],
        shapes: dict[str, tuple[int, ...]],  # noqa: ARG002
        dtype: torch.dtype,
    ) -> int:
        """Estimate peak memory during forward pass."""
        # Simple heuristic: sum of all intermediate tensor sizes
        # More accurate would track live tensors
        total = 0
        for node in nodes:
            total += node.estimated_memory_bytes

        # Add parameter memory
        param_memory = sum(
            self._shape_numel(shape) * get_dtype_bytes(dtype)
            for shape in self._collect_parameters().values()
        )

        return total + param_memory

    def _get_module_execution_order(self) -> list[str]:
        """Get module names in execution order."""
        assert self._traced is not None

        modules = []
        seen: set[str] = set()

        for node in self._traced.graph.nodes:
            if node.op == "call_module":
                name = str(node.target)
                if name not in seen:
                    modules.append(name)
                    seen.add(name)

        return modules

    @staticmethod
    def _shape_numel(shape: tuple[int, ...]) -> int:
        """Calculate number of elements from shape."""
        if not shape:
            return 0
        result = 1
        for dim in shape:
            result *= dim
        return result

