"""Graphviz DOT visualization for analyzed FX graphs.

This module generates DOT graphs from AnalyzedGraph that show:
- Node dataflow and dependencies
- Node categories (Linear, Attention, Norm, etc.)
- FLOPs and memory estimates per node
- Pipeline stage boundaries (if StageMapping provided)
- Tensor parallel sharding annotations (if ShardingSpec provided)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from distensor.utils.visualization import (
    format_bytes,
    format_flops,
    format_shape,
    sanitize_dot_id,
)

if TYPE_CHECKING:
    from distensor.graph.analyzer import AnalyzedGraph
    from distensor.nn.sharding import ShardingSpec, StageMapping


# Color scheme for node categories
_CATEGORY_COLORS = {
    "linear": "#4A90D9",      # Blue
    "attention": "#E74C3C",   # Red
    "embedding": "#9B59B6",   # Purple
    "norm": "#2ECC71",        # Green
    "activation": "#F39C12",  # Orange
    "memory": "#95A5A6",      # Gray
    "other": "#BDC3C7",       # Light gray
}


def generate_graph_dot(
    analyzed: AnalyzedGraph,
    *,
    stage_mapping: StageMapping | None = None,
    tp_spec: ShardingSpec | None = None,
    show_shapes: bool = True,
    show_flops: bool = True,
    show_memory: bool = True,
    highlight_critical_path: bool = False,
) -> str:
    """Generate Graphviz DOT visualization of an analyzed FX graph.

    Args:
        analyzed: The analyzed graph from GraphAnalyzer.
        stage_mapping: Optional pipeline stage mapping to show stage boundaries.
        tp_spec: Optional tensor parallel spec to show sharding annotations.
        show_shapes: Whether to show input/output shapes on nodes.
        show_flops: Whether to show FLOPs estimates on nodes.
        show_memory: Whether to show memory estimates on nodes.
        highlight_critical_path: Whether to highlight the critical path in red.

    Returns:
        DOT format string.

    Example:
        Render in a Jupyter notebook using the ``graphviz`` Python package::

            from graphviz import Source
            from distensor.graph import GraphAnalyzer
            from distensor.graph.visualization import generate_graph_dot

            analyzer = GraphAnalyzer(model)
            analyzed = analyzer.analyze(example_input)
            dot = generate_graph_dot(analyzed, stage_mapping=mapping)
            Source(dot)  # Renders inline in notebook

        Requires Graphviz system binaries. Install with:
        - macOS: ``brew install graphviz``
        - Ubuntu: ``apt-get install graphviz``
        - Windows: ``choco install graphviz``
    """
    from distensor.nn.sharding import Shard

    lines: list[str] = [
        "digraph analyzed_graph {",
        "  rankdir=TB;",
        "  node [shape=box, fontsize=10, style=filled];",
        "  edge [fontsize=8];",
        f'  label="Analyzed Graph ({len(analyzed.nodes)} nodes, '
        f'{format_flops(analyzed.total_flops)}, '
        f'{analyzed.total_params:,} params)";',
        "  labelloc=t;",
        "",
    ]

    # Build module -> stage mapping
    module_to_stage: dict[str, int] = {}
    if stage_mapping is not None:
        for stage_id, modules in stage_mapping.stages.items():
            for mod in modules:
                module_to_stage[mod] = stage_id

    # Build module -> sharding info
    module_sharding: dict[str, str] = {}
    if tp_spec is not None:
        for param_name, spec in tp_spec.specs.items():
            # Extract module name from param name (e.g., "0.weight" -> "0")
            parts = param_name.rsplit(".", 1)
            module_name = parts[0] if len(parts) > 1 else param_name
            if isinstance(spec, Shard):
                shard_type = "row" if spec.dim == 1 else "col"
                module_sharding[module_name] = f"TP:{shard_type}(dim={spec.dim})"

    # Get critical path nodes if requested
    critical_path_names: set[str] = set()
    if highlight_critical_path:
        # Use a simple heuristic based on FLOPs for critical path
        sorted_nodes = sorted(analyzed.nodes, key=lambda n: n.estimated_flops, reverse=True)
        # Mark top 20% by FLOPs as "critical"
        critical_count = max(1, len(sorted_nodes) // 5)
        critical_path_names = {n.name for n in sorted_nodes[:critical_count]}

    # Group nodes by stage if stage_mapping provided
    stages_present: set[int] = set()
    node_stages: dict[str, int] = {}
    for node in analyzed.nodes:
        if node.module_name and node.module_name in module_to_stage:
            stage = module_to_stage[node.module_name]
            node_stages[node.name] = stage
            stages_present.add(stage)

    # Create subgraphs for stages
    if stage_mapping is not None and stages_present:
        for stage_id in sorted(stages_present):
            lines.append(f'  subgraph cluster_stage{stage_id} {{')
            lines.append(f'    label="PP Stage {stage_id}";')
            lines.append("    style=dashed;")
            lines.append(f"    color=gray{50 + stage_id * 10};")

            for node in analyzed.nodes:
                if node_stages.get(node.name) == stage_id:
                    nid = sanitize_dot_id(node.name)
                    label_parts, color = _build_node_label(
                        node,
                        module_sharding,
                        show_shapes,
                        show_flops,
                        show_memory,
                    )
                    border = 'color="red", penwidth=2' if node.name in critical_path_names else ""
                    label = "\\n".join(label_parts)
                    lines.append(
                        f'    "{nid}" [label="{label}", fillcolor="{color}"{", " + border if border else ""}];'
                    )

            lines.append("  }")
        lines.append("")

        # Nodes not in any stage
        for node in analyzed.nodes:
            if node.name not in node_stages:
                nid = sanitize_dot_id(node.name)
                label_parts, color = _build_node_label(
                    node,
                    module_sharding,
                    show_shapes,
                    show_flops,
                    show_memory,
                )
                border = 'color="red", penwidth=2' if node.name in critical_path_names else ""
                label = "\\n".join(label_parts)
                lines.append(
                    f'  "{nid}" [label="{label}", fillcolor="{color}"{", " + border if border else ""}];'
                )
    else:
        # No stage mapping - just output all nodes
        lines.append("  // Nodes")
        for node in analyzed.nodes:
            nid = sanitize_dot_id(node.name)
            label_parts, color = _build_node_label(
                node,
                module_sharding,
                show_shapes,
                show_flops,
                show_memory,
            )
            border = 'color="red", penwidth=2' if node.name in critical_path_names else ""
            label = "\\n".join(label_parts)
            lines.append(
                f'  "{nid}" [label="{label}", fillcolor="{color}"{", " + border if border else ""}];'
            )

    lines.append("")

    # Build edges from FX graph
    lines.append("  // Edges (dataflow)")
    node_names = {n.name for n in analyzed.nodes}

    for fx_node in analyzed.fx_graph.nodes:
        if fx_node.name not in node_names:
            continue

        dst_id = sanitize_dot_id(fx_node.name)

        # Add edges from args
        for arg in fx_node.args:
            if hasattr(arg, "name") and arg.name in node_names:
                src_id = sanitize_dot_id(arg.name)
                # Check if crossing stage boundary
                src_stage = node_stages.get(arg.name)
                dst_stage = node_stages.get(fx_node.name)
                if src_stage is not None and dst_stage is not None and src_stage != dst_stage:
                    lines.append(
                        f'  "{src_id}" -> "{dst_id}" [style=bold, color=blue, '
                        f'label="PP {src_stage}→{dst_stage}"];'
                    )
                else:
                    lines.append(f'  "{src_id}" -> "{dst_id}";')

        # Add edges from kwargs
        for kwarg in fx_node.kwargs.values():
            if hasattr(kwarg, "name") and kwarg.name in node_names:
                src_id = sanitize_dot_id(kwarg.name)
                lines.append(f'  "{src_id}" -> "{dst_id}" [style=dashed];')

    lines.append("")

    # Add legend
    lines.append("  // Legend")
    lines.append('  subgraph cluster_legend {')
    lines.append('    label="Legend";')
    lines.append("    style=solid;")
    lines.append("    color=black;")
    for cat, color in _CATEGORY_COLORS.items():
        lines.append(f'    "legend_{cat}" [label="{cat}", fillcolor="{color}"];')
    lines.append("  }")

    lines.append("}")
    return "\n".join(lines)


def _build_node_label(
    node,
    module_sharding: dict[str, str],
    show_shapes: bool,
    show_flops: bool,
    show_memory: bool,
) -> tuple[list[str], str]:
    """Build node label parts and color."""
    label_parts: list[str] = []

    # Node name and category
    display_name = node.module_name or node.name
    label_parts.append(f"{display_name}")
    label_parts.append(f"[{node.category.value}]")

    # Sharding annotation
    if node.module_name and node.module_name in module_sharding:
        label_parts.append(module_sharding[node.module_name])

    # Shape info
    if show_shapes and node.output_shape:
        label_parts.append(f"out: {format_shape(node.output_shape)}")

    # FLOPs
    if show_flops and node.estimated_flops > 0:
        label_parts.append(format_flops(node.estimated_flops))

    # Memory
    if show_memory and node.estimated_memory_bytes > 0:
        label_parts.append(format_bytes(node.estimated_memory_bytes))

    color = _CATEGORY_COLORS.get(node.category.value, _CATEGORY_COLORS["other"])

    return label_parts, color


def generate_graph_mermaid(
    analyzed: AnalyzedGraph,
    *,
    stage_mapping: StageMapping | None = None,
    show_flops: bool = True,
) -> str:
    """Generate Mermaid flowchart visualization of an analyzed FX graph.

    Args:
        analyzed: The analyzed graph from GraphAnalyzer.
        stage_mapping: Optional pipeline stage mapping to show stage boundaries.
        show_flops: Whether to show FLOPs estimates on nodes.

    Returns:
        Mermaid flowchart string (including ```mermaid fences).
    """
    lines: list[str] = [
        "```mermaid",
        "flowchart TB",
        f"  %% {len(analyzed.nodes)} nodes, {format_flops(analyzed.total_flops)}",
    ]

    # Build module -> stage mapping
    module_to_stage: dict[str, int] = {}
    if stage_mapping is not None:
        for stage_id, modules in stage_mapping.stages.items():
            for mod in modules:
                module_to_stage[mod] = stage_id

    # Group nodes by stage
    stages: dict[int, list] = {}
    unstaged: list = []

    for node in analyzed.nodes:
        if node.module_name and node.module_name in module_to_stage:
            stage = module_to_stage[node.module_name]
            if stage not in stages:
                stages[stage] = []
            stages[stage].append(node)
        else:
            unstaged.append(node)

    # Create subgraphs for stages
    for stage_id in sorted(stages.keys()):
        lines.append(f'  subgraph Stage{stage_id}["PP Stage {stage_id}"]')
        for node in stages[stage_id]:
            nid = sanitize_dot_id(node.name)
            display = node.module_name or node.name
            if show_flops and node.estimated_flops > 0:
                display += f"\\n{format_flops(node.estimated_flops)}"
            lines.append(f'    {nid}["{display}"]')
        lines.append("  end")

    # Unstaged nodes
    for node in unstaged:
        nid = sanitize_dot_id(node.name)
        display = node.module_name or node.name
        if show_flops and node.estimated_flops > 0:
            display += f"\\n{format_flops(node.estimated_flops)}"
        lines.append(f'  {nid}["{display}"]')

    # Edges
    node_names = {n.name for n in analyzed.nodes}
    for fx_node in analyzed.fx_graph.nodes:
        if fx_node.name not in node_names:
            continue

        dst_id = sanitize_dot_id(fx_node.name)
        for arg in fx_node.args:
            if hasattr(arg, "name") and arg.name in node_names:
                src_id = sanitize_dot_id(arg.name)
                lines.append(f"  {src_id} --> {dst_id}")

    lines.append("```")
    return "\n".join(lines)
