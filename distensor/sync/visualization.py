"""Visualization utilities for sync/topology communication patterns.

This module renders the *expected* communication pattern implied by a
`WorkerTopology` (DP/TP/PP grid):
  - pipeline parallel (PP) point-to-point flows (activations + gradients)
  - tensor parallel (TP) collectives per (dp_rank, pp_stage)
  - data parallel (DP) gradient AllReduce per (tp_rank, pp_stage)

It is designed to support preflight/dry-run inspection before a job assigns
workers or begins execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from distensor.nn.sharding import ShardingSpec, StageMapping
    from distensor.sync.groups import WorkerPosition, WorkerTopology
    from distensor.training.plan import PPBoundarySemantics


@dataclass(frozen=True)
class CommPatternVisualization:
    """Rendered communication pattern visualizations.

    Attributes:
        ascii: Compact text summary of groups and flows.
        mermaid: Mermaid `flowchart` text suitable for docs.
        dot: Graphviz DOT text suitable for rendering.
    """

    ascii: str
    mermaid: str
    dot: str


def _short_worker_id(worker_id: str, *, max_len: int = 10) -> str:
    if len(worker_id) <= max_len:
        return worker_id
    return worker_id[:max_len]


def _node_id(pos: WorkerPosition) -> str:
    # Mermaid/DOT identifiers should be stable and safe.
    return f"D{pos.dp_rank}_P{pos.pp_stage}_T{pos.tp_rank}"


def _node_label(
    topology: WorkerTopology,
    pos: WorkerPosition,
    *,
    show_neighbors: bool = True,
) -> str:
    """Create a node label for Mermaid/DOT output.

    Args:
        topology: Worker topology used to compute neighbors.
        pos: Worker position.
        show_neighbors: Whether to include DP/TP/PP left/right neighbor IDs.

    Returns:
        Label string with embedded newlines (escaped for Mermaid/DOT).
    """
    lines = [
        f"dp={pos.dp_rank} pp={pos.pp_stage} tp={pos.tp_rank}",
        _short_worker_id(pos.worker_id),
    ]

    if show_neighbors:
        dp_l, dp_r = topology.get_dp_neighbors(
            dp_rank=pos.dp_rank,
            tp_rank=pos.tp_rank,
            pp_stage=pos.pp_stage,
            wrap=True,
        )
        tp_l, tp_r = topology.get_tp_neighbors(
            dp_rank=pos.dp_rank,
            tp_rank=pos.tp_rank,
            pp_stage=pos.pp_stage,
            wrap=True,
        )
        pp_l, pp_r = topology.get_pp_neighbors(
            dp_rank=pos.dp_rank,
            tp_rank=pos.tp_rank,
            pp_stage=pos.pp_stage,
        )

        def fmt(p: WorkerPosition | None) -> str:
            return _short_worker_id(p.worker_id) if p is not None else "-"

        lines.append(f"DP: L={fmt(dp_l)} R={fmt(dp_r)}")
        lines.append(f"TP: L={fmt(tp_l)} R={fmt(tp_r)}")
        lines.append(f"PP: L={fmt(pp_l)} R={fmt(pp_r)}")

    return "\\n".join(lines)


def _explicit_ok(topology: WorkerTopology, *, max_workers_explicit: int) -> bool:
    return topology.num_workers <= max_workers_explicit


def visualize_comm_pattern(
    topology: WorkerTopology,
    *,
    stage_mapping: StageMapping | None = None,
    tp_spec: ShardingSpec | None = None,
    layer_name: str | None = None,
    pp_boundary_semantics: PPBoundarySemantics | None = None,
    max_workers_explicit: int = 64,
    show_neighbors: bool = True,
) -> CommPatternVisualization:
    """Generate comm-pattern previews for a topology.

    The visualization includes:
    - **PP flows**: activation forward edges and gradient backward edges between stages.
      Edge labels reflect whether PP boundary tensors are TP-sharded or replicated.
    - **TP collectives**: per-(dp, pp) tensor-parallel collective group.
    - **DP collectives**: per-(tp, pp) data-parallel collective group.
    - **Layer-aware TP sync** (optional): When `tp_spec` is provided, annotate which
      layers/modules trigger TP AllReduce / TP AllGather, optionally scoped by
      `stage_mapping` and/or filtered by `layer_name`.

    Args:
        topology: Worker topology describing the DP/TP/PP grid.
        stage_mapping: Optional pipeline stage mapping (module names per stage). When
            provided alongside `tp_spec`, the visualization will attribute TP sync
            points to concrete modules in each PP stage.
        tp_spec: Optional tensor-parallel sharding specification. Enables layer-aware
            TP sync annotations (AllReduce/AllGather).
        layer_name: Optional module/layer name filter. If provided, annotations are
            filtered to this layer (exact match) to reduce noise.
        pp_boundary_semantics: How activations are shaped at PP boundaries:
            TP_SHARDED (default when TP>1) or REPLICATED. Affects edge labels.
        max_workers_explicit: If total workers exceed this, render a summarized view
            (group-level) rather than per-worker edges.
        show_neighbors: Whether to include DP/TP/PP left/right neighbors in per-worker
            node labels (Mermaid and DOT). Has no effect in grouped view.

    Returns:
        CommPatternVisualization with ASCII, Mermaid, and DOT renderings.

    Example:
        Render DOT output in a Jupyter notebook::

            from graphviz import Source
            from distensor.sync.visualization import visualize_comm_pattern

            viz = visualize_comm_pattern(topology, stage_mapping=mapping)
            Source(viz.dot)  # Renders inline in notebook

        Requires Graphviz system binaries. Install with:
        - macOS: ``brew install graphviz``
        - Ubuntu: ``apt-get install graphviz``
        - Windows: ``choco install graphviz``

        The Mermaid output (``viz.mermaid``) can be rendered in GitHub, VS Code,
        or pasted into https://mermaid.live/ without additional dependencies.
    """
    import re

    from distensor.training.plan import PPBoundarySemantics

    cfg = topology.parallel_config
    dp, tp, pp = cfg.data_parallel, cfg.tensor_parallel, cfg.pipeline_parallel
    explicit = _explicit_ok(topology, max_workers_explicit=max_workers_explicit)

    # Determine PP boundary edge labels based on semantics.
    resolved_semantics = pp_boundary_semantics
    if resolved_semantics is None:
        # Default: TP_SHARDED when TP>1, REPLICATED otherwise.
        resolved_semantics = (
            PPBoundarySemantics.TP_SHARDED if tp > 1 else PPBoundarySemantics.REPLICATED
        )
    if resolved_semantics == PPBoundarySemantics.TP_SHARDED:
        fwd_label = "acts(tp_sharded)"
        bwd_label = "grads(tp_sharded)"
        semantics_note = "PP boundaries: TP-sharded"
    else:
        fwd_label = "acts(replicated)"
        bwd_label = "grads(replicated)"
        semantics_note = "PP boundaries: replicated"

    def _glob_to_regex(pattern: str) -> re.Pattern[str]:
        escaped = re.escape(pattern)
        escaped = escaped.replace(r"\*", "[^.]*")
        escaped = escaped.replace(r"\?", ".")
        return re.compile(f"^{escaped}$")

    def _format_layer_list(items: list[str], *, max_items: int = 4) -> str:
        if not items:
            return "none"
        if len(items) <= max_items:
            return ", ".join(items)
        return f"{', '.join(items[:max_items])} … (+{len(items) - max_items})"

    # Optional layer-aware TP sync annotations.
    stage_tp_allreduce: dict[int, list[str]] = {}
    stage_tp_allgather: dict[int, list[str]] = {}
    allreduce_patterns: list[str] = []
    allgather_patterns: list[str] = []
    if tp_spec is not None and tp > 1:
        from distensor.sync.tp_sync import detect_tp_allgather_points, detect_tp_sync_points

        allreduce_patterns = sorted({sp.layer_name for sp in detect_tp_sync_points(tp_spec)})
        allgather_patterns = sorted({ap.layer_name for ap in detect_tp_allgather_points(tp_spec)})

        if stage_mapping is not None:
            for stage_id in range(pp):
                modules = list(stage_mapping.stages.get(stage_id, ()))
                ar_mods: set[str] = set()
                ag_mods: set[str] = set()
                for mod in modules:
                    for pat in allreduce_patterns:
                        if _glob_to_regex(pat).match(mod):
                            ar_mods.add(mod)
                    for pat in allgather_patterns:
                        if _glob_to_regex(pat).match(mod):
                            ag_mods.add(mod)
                if layer_name is not None:
                    ar_mods = {m for m in ar_mods if m == layer_name}
                    ag_mods = {m for m in ag_mods if m == layer_name}
                stage_tp_allreduce[stage_id] = sorted(ar_mods)
                stage_tp_allgather[stage_id] = sorted(ag_mods)
        else:
            # No stage mapping: keep patterns (optionally filter).
            if layer_name is not None:
                allreduce_patterns = [p for p in allreduce_patterns if p == layer_name]
                allgather_patterns = [p for p in allgather_patterns if p == layer_name]

    # ---- ASCII summary ----
    ascii_lines: list[str] = [
        "Communication Pattern Preview",
        "═" * 34,
        f"Grid: DP={dp} TP={tp} PP={pp} workers={topology.num_workers}",
        "",
        "Collectives:",
        f"  TP groups: {dp * pp} groups, size={tp}",
        f"  DP groups: {tp * pp} groups, size={dp}",
        "",
        "Flows:",
        f"  PP forward: {dp * tp * max(pp - 1, 0)} links (activations)",
        f"  PP backward: {dp * tp * max(pp - 1, 0)} links (grads)",
        f"  {semantics_note}",
        "",
    ]

    if stage_mapping is not None:
        ascii_lines.append("Layer placement (StageMapping):")
        for stage_id in range(pp):
            mods = list(stage_mapping.stages.get(stage_id, ()))
            if layer_name is not None:
                mods = [m for m in mods if m == layer_name]
            ascii_lines.append(f"  pp={stage_id}: {_format_layer_list(mods, max_items=6)}")
        ascii_lines.append("")

    if tp_spec is not None and tp > 1:
        ascii_lines.append("TP sync points (layer-aware):")
        if stage_mapping is not None:
            for stage_id in range(pp):
                ascii_lines.append(f"  pp={stage_id}:")
                ascii_lines.append(
                    f"    AllReduce: {_format_layer_list(stage_tp_allreduce.get(stage_id, []))}"
                )
                ascii_lines.append(
                    f"    AllGather: {_format_layer_list(stage_tp_allgather.get(stage_id, []))}"
                )
        else:
            ascii_lines.append(f"  AllReduce: {_format_layer_list(allreduce_patterns)}")
            ascii_lines.append(f"  AllGather: {_format_layer_list(allgather_patterns)}")
        ascii_lines.append("")

    if explicit:
        ascii_lines.append("TP groups (AllReduce/AllGather-style):")
        for g in topology.get_all_tp_groups():
            members = ", ".join(_short_worker_id(w.worker_id) for w in g.workers)
            ascii_lines.append(f"  dp={g.dp_rank} pp={g.pp_stage}: [{members}]")
        ascii_lines.append("")

        ascii_lines.append("DP groups (gradient sync AllReduce):")
        for g in topology.get_all_dp_groups():
            members = ", ".join(_short_worker_id(w.worker_id) for w in g.workers)
            ascii_lines.append(f"  tp={g.tp_rank} pp={g.pp_stage}: [{members}]")
        ascii_lines.append("")

        if show_neighbors:
            ascii_lines.append("Neighbors (left/right):")
            for pos in topology.positions:
                dp_l, dp_r = topology.get_dp_neighbors(
                    dp_rank=pos.dp_rank,
                    tp_rank=pos.tp_rank,
                    pp_stage=pos.pp_stage,
                    wrap=True,
                )
                tp_l, tp_r = topology.get_tp_neighbors(
                    dp_rank=pos.dp_rank,
                    tp_rank=pos.tp_rank,
                    pp_stage=pos.pp_stage,
                    wrap=True,
                )
                pp_l, pp_r = topology.get_pp_neighbors(
                    dp_rank=pos.dp_rank,
                    tp_rank=pos.tp_rank,
                    pp_stage=pos.pp_stage,
                )
                ascii_lines.append(
                    "  "
                    f"{_short_worker_id(pos.worker_id)} "
                    f"(dp={pos.dp_rank} pp={pos.pp_stage} tp={pos.tp_rank}): "
                    f"DP[L={_short_worker_id(dp_l.worker_id) if dp_l else '-'} "
                    f"R={_short_worker_id(dp_r.worker_id) if dp_r else '-'}], "
                    f"TP[L={_short_worker_id(tp_l.worker_id) if tp_l else '-'} "
                    f"R={_short_worker_id(tp_r.worker_id) if tp_r else '-'}], "
                    f"PP[L={_short_worker_id(pp_l.worker_id) if pp_l else '-'} "
                    f"R={_short_worker_id(pp_r.worker_id) if pp_r else '-'}]"
                )
            ascii_lines.append("")

    ascii_lines.append("PP links:")
    for d in range(dp):
        for t in range(tp):
            for s in range(pp - 1):
                a = topology.get_worker_at(d, t, s)
                b = topology.get_worker_at(d, t, s + 1)
                if a is None or b is None:
                    continue
                if explicit:
                    ascii_lines.append(
                        f"  dp={d} tp={t}: {_short_worker_id(a.worker_id)} -> {_short_worker_id(b.worker_id)}"
                    )
                else:
                    ascii_lines.append(f"  dp={d} tp={t}: (pp{s}) -> (pp{s + 1})")
    ascii = "\n".join(ascii_lines)

    # ---- Mermaid ----
    mer_lines: list[str] = [
        "```mermaid",
        "flowchart LR",
        f'  %% DP={dp} TP={tp} PP={pp} workers={topology.num_workers}',
    ]

    if explicit:
        # Define nodes in nested subgraphs for readability.
        for d in range(dp):
            mer_lines.append(f'  subgraph DP{d}["DP {d}"]')
            for s in range(pp):
                mer_lines.append(f'    subgraph DP{d}_PP{s}["PP stage {s}"]')
                for t in range(tp):
                    pos = topology.get_worker_at(d, t, s)
                    if pos is None:
                        continue
                    mer_lines.append(
                        f'      {_node_id(pos)}["{_node_label(topology, pos, show_neighbors=show_neighbors)}"]'
                    )
                mer_lines.append("    end")
            mer_lines.append("  end")

        # PP forward/backward edges per (dp,tp).
        for d in range(dp):
            for t in range(tp):
                for s in range(pp - 1):
                    a = topology.get_worker_at(d, t, s)
                    b = topology.get_worker_at(d, t, s + 1)
                    if a is None or b is None:
                        continue
                    mer_lines.append(f"  {_node_id(a)} -->|{fwd_label}| {_node_id(b)}")
                    mer_lines.append(f"  {_node_id(b)} -.->|{bwd_label}| {_node_id(a)}")

        # TP collectives as group nodes.
        for g in topology.get_all_tp_groups():
            gid = f"TP_AR_DP{g.dp_rank}_PP{g.pp_stage}"
            label_lines = ["TP collective", f"(dp={g.dp_rank}, pp={g.pp_stage})"]
            if tp_spec is not None and tp > 1:
                if stage_mapping is not None:
                    ar_layers = stage_tp_allreduce.get(g.pp_stage, [])
                    ag_layers = stage_tp_allgather.get(g.pp_stage, [])
                else:
                    ar_layers = allreduce_patterns
                    ag_layers = allgather_patterns
                if ar_layers:
                    label_lines.append(f"AllReduce: {_format_layer_list(ar_layers)}")
                if ag_layers:
                    label_lines.append(f"AllGather: {_format_layer_list(ag_layers)}")
            label_text = "\\n".join(label_lines)
            mer_lines.append(f'  {gid}(["{label_text}"])')
            for w in g.workers:
                mer_lines.append(f"  {_node_id(w)} --- {gid}")

        # DP collectives as group nodes.
        for g in topology.get_all_dp_groups():
            gid = f"DP_AR_TP{g.tp_rank}_PP{g.pp_stage}"
            mer_lines.append(f'  {gid}(["DP grad AllReduce\\n(tp={g.tp_rank}, pp={g.pp_stage})"])')
            for w in g.workers:
                mer_lines.append(f"  {_node_id(w)} --- {gid}")
    else:
        # Summarized group-level view.
        mer_lines.append('  subgraph Grid["Grouped view (too many workers for explicit edges)"]')
        for d in range(dp):
            mer_lines.append(f'    subgraph G_DP{d}["DP {d}"]')
            for s in range(pp):
                mer_lines.append(f'      G_DP{d}_PP{s}(["PP stage {s} (TP group size={tp})"])')
            mer_lines.append("    end")
        mer_lines.append("  end")

        for d in range(dp):
            for s in range(pp - 1):
                mer_lines.append(f"  G_DP{d}_PP{s} -->|{fwd_label}| G_DP{d}_PP{s + 1}")
                mer_lines.append(f"  G_DP{d}_PP{s + 1} -.->|{bwd_label}| G_DP{d}_PP{s}")

        mer_lines.append(f'  TP_Collectives(["TP collectives: {dp * pp} groups, size={tp}"])')
        mer_lines.append(f'  DP_Collectives(["DP allreduce: {tp * pp} groups, size={dp}"])')

    mer_lines.append("```")
    mermaid = "\n".join(mer_lines)

    # ---- DOT ----
    dot_lines: list[str] = [
        "digraph comm_pattern {",
        "  rankdir=LR;",
        "  node [shape=box, fontsize=10];",
        f'  label="Comm Pattern (DP={dp} TP={tp} PP={pp}, workers={topology.num_workers})";',
        "  labelloc=t;",
    ]

    if explicit:
        # Nodes
        for pos in topology.positions:
            dot_lines.append(
                f'  "{_node_id(pos)}" [label="{_node_label(topology, pos, show_neighbors=show_neighbors)}"];'
            )

        # PP links
        for d in range(dp):
            for t in range(tp):
                for s in range(pp - 1):
                    a = topology.get_worker_at(d, t, s)
                    b = topology.get_worker_at(d, t, s + 1)
                    if a is None or b is None:
                        continue
                    dot_lines.append(f'  "{_node_id(a)}" -> "{_node_id(b)}" [label="{fwd_label}"];')
                    dot_lines.append(
                        f'  "{_node_id(b)}" -> "{_node_id(a)}" [style=dashed, label="{bwd_label}"];'
                    )

        # TP group collectives (hyperedges via group node)
        for g in topology.get_all_tp_groups():
            gid = f"TP_AR_DP{g.dp_rank}_PP{g.pp_stage}"
            dot_lines.append(
                f'  "{gid}" [shape=ellipse, label="TP collective\\n(dp={g.dp_rank}, pp={g.pp_stage})"];'
            )
            for w in g.workers:
                dot_lines.append(f'  "{_node_id(w)}" -> "{gid}" [dir=none, color=gray];')

        # DP group collectives (hyperedges via group node)
        for g in topology.get_all_dp_groups():
            gid = f"DP_AR_TP{g.tp_rank}_PP{g.pp_stage}"
            dot_lines.append(
                f'  "{gid}" [shape=ellipse, label="DP grad AllReduce\\n(tp={g.tp_rank}, pp={g.pp_stage})"];'
            )
            for w in g.workers:
                dot_lines.append(f'  "{_node_id(w)}" -> "{gid}" [dir=none, color=gray];')
    else:
        dot_lines.append(
            '  "Grouped" [shape=box, label="Grouped view (too many workers for explicit edges)"];'
        )

    dot_lines.append("}")
    dot = "\n".join(dot_lines)

    return CommPatternVisualization(ascii=ascii, mermaid=mermaid, dot=dot)

