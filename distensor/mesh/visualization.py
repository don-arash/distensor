"""Graphviz DOT visualization for mesh topology and comm patterns.

This module generates DOT graphs that combine:
- Network topology measurements (latency/bandwidth)
- Communication patterns from WorkerTopology (DP/TP/PP groups)
- Per-node burden estimates (collective counts + bytes where computable)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from distensor.nn.sharding import ShardingSpec, StageMapping
    from distensor.sync.groups import WorkerTopology
    from distensor.training.plan import PPBoundarySemantics


@dataclass(frozen=True)
class NodeBurden:
    """Per-node communication burden estimates.

    Attributes:
        pp_send_count: Number of PP activations/grads sent per step.
        pp_recv_count: Number of PP activations/grads received per step.
        pp_bytes: Estimated bytes for PP transfers (None if unknown).
        tp_allreduce_count: Number of TP AllReduce calls per step.
        tp_allgather_count: Number of TP AllGather calls per step.
        tp_bytes: Estimated bytes for TP collectives (None if unknown).
        dp_allreduce_count: Number of DP AllReduce calls per step (usually 1 or bucket count).
        dp_bytes: Estimated bytes for DP gradient sync (None if unknown).
    """

    pp_send_count: int = 0
    pp_recv_count: int = 0
    pp_bytes: int | None = None
    tp_allreduce_count: int = 0
    tp_allgather_count: int = 0
    tp_bytes: int | None = None
    dp_allreduce_count: int = 0
    dp_bytes: int | None = None

    def summary(self) -> str:
        """Format burden as a compact summary string."""
        parts = []
        if self.pp_send_count or self.pp_recv_count:
            pp_str = f"PP: {self.pp_send_count}↑ {self.pp_recv_count}↓"
            if self.pp_bytes is not None:
                pp_str += f" ({_format_bytes(self.pp_bytes)})"
            parts.append(pp_str)
        if self.tp_allreduce_count or self.tp_allgather_count:
            tp_str = f"TP: {self.tp_allreduce_count}AR {self.tp_allgather_count}AG"
            if self.tp_bytes is not None:
                tp_str += f" ({_format_bytes(self.tp_bytes)})"
            parts.append(tp_str)
        if self.dp_allreduce_count:
            dp_str = f"DP: {self.dp_allreduce_count}AR"
            if self.dp_bytes is not None:
                dp_str += f" ({_format_bytes(self.dp_bytes)})"
            parts.append(dp_str)
        return " | ".join(parts) if parts else "no comm"


@dataclass
class MeshTopologySnapshot:
    """Snapshot of measured mesh topology.

    Attributes:
        participant_ids: Ordered worker IDs (defines matrix indices).
        bandwidth_matrix: NxN bandwidth in Gbps (-1 = inf for self-loops).
        latency_matrix: NxN latency in ms.
        worker_info: Per-worker metadata (region, gpu_type, etc.).
    """

    participant_ids: list[str]
    bandwidth_matrix: list[list[float]]
    latency_matrix: list[list[float]]
    worker_info: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_proto(cls, proto: Any) -> MeshTopologySnapshot:
        """Create from MeshTopology proto message."""
        n = proto.matrix_size
        participant_ids = list(proto.participant_ids)

        # Unflatten row-major matrices
        bandwidth_matrix = []
        latency_matrix = []
        for i in range(n):
            bw_row = list(proto.bandwidth_matrix[i * n : (i + 1) * n])
            lat_row = list(proto.latency_matrix[i * n : (i + 1) * n])
            # Convert -1 back to inf
            bw_row = [float("inf") if v < 0 else v for v in bw_row]
            bandwidth_matrix.append(bw_row)
            latency_matrix.append(lat_row)

        worker_info = {}
        for wid, info in proto.worker_info.items():
            worker_info[wid] = {
                "region": info.region,
                "gpu_type": info.gpu_type,
                "p2p_endpoint": info.p2p_endpoint,
            }

        return cls(
            participant_ids=participant_ids,
            bandwidth_matrix=bandwidth_matrix,
            latency_matrix=latency_matrix,
            worker_info=worker_info,
        )

    def get_latency(self, src_id: str, dst_id: str) -> float | None:
        """Get latency in ms between two workers."""
        if src_id not in self.participant_ids or dst_id not in self.participant_ids:
            return None
        i = self.participant_ids.index(src_id)
        j = self.participant_ids.index(dst_id)
        return self.latency_matrix[i][j]

    def get_bandwidth(self, src_id: str, dst_id: str) -> float | None:
        """Get bandwidth in Gbps between two workers."""
        if src_id not in self.participant_ids or dst_id not in self.participant_ids:
            return None
        i = self.participant_ids.index(src_id)
        j = self.participant_ids.index(dst_id)
        return self.bandwidth_matrix[i][j]


def _format_bytes(b: int) -> str:
    """Format bytes as human-readable string."""
    if b < 1024:
        return f"{b}B"
    elif b < 1024 * 1024:
        return f"{b / 1024:.1f}KB"
    elif b < 1024 * 1024 * 1024:
        return f"{b / (1024 * 1024):.1f}MB"
    else:
        return f"{b / (1024 * 1024 * 1024):.2f}GB"


def _short_worker_id(worker_id: str, *, max_len: int = 8) -> str:
    """Shorten worker ID for display."""
    if len(worker_id) <= max_len:
        return worker_id
    return worker_id[:max_len]


def _node_id(dp_rank: int, tp_rank: int, pp_stage: int) -> str:
    """Generate DOT node ID from position."""
    return f"D{dp_rank}_P{pp_stage}_T{tp_rank}"


def compute_node_burdens(
    topology: WorkerTopology,
    *,
    stage_mapping: StageMapping | None = None,
    tp_spec: ShardingSpec | None = None,
    param_bytes: int | None = None,
    bucket_size_bytes: int = 25 * 1024 * 1024,
) -> dict[str, NodeBurden]:
    """Compute per-node communication burden estimates.

    Args:
        topology: Worker topology.
        stage_mapping: Optional stage mapping for layer info.
        tp_spec: Optional TP spec for layer-aware sync counts.
        param_bytes: Total model parameter bytes (for DP burden estimate).
        bucket_size_bytes: DP gradient bucket size (default 25MB).

    Returns:
        Dict mapping worker_id to NodeBurden.
    """
    from distensor.sync.tp_sync import detect_tp_allgather_points, detect_tp_sync_points

    cfg = topology.parallel_config
    dp, tp, pp = cfg.data_parallel, cfg.tensor_parallel, cfg.pipeline_parallel

    burdens: dict[str, NodeBurden] = {}

    # Count TP sync points per stage
    stage_allreduce_count: dict[int, int] = dict.fromkeys(range(pp), 0)
    stage_allgather_count: dict[int, int] = dict.fromkeys(range(pp), 0)

    if tp_spec is not None and tp > 1:
        import re

        ar_points = detect_tp_sync_points(tp_spec)
        ag_points = detect_tp_allgather_points(tp_spec)

        if stage_mapping is not None:
            # Map sync points to stages
            for stage_id in range(pp):
                modules = set(stage_mapping.stages.get(stage_id, ()))
                for sp in ar_points:
                    # Check if layer pattern matches any module in stage
                    pattern = re.escape(sp.layer_name).replace(r"\*", "[^.]*")
                    regex = re.compile(f"^{pattern}$")
                    if any(regex.match(m) for m in modules):
                        stage_allreduce_count[stage_id] += 1
                for ap in ag_points:
                    pattern = re.escape(ap.layer_name).replace(r"\*", "[^.]*")
                    regex = re.compile(f"^{pattern}$")
                    if any(regex.match(m) for m in modules):
                        stage_allgather_count[stage_id] += 1
        else:
            # Distribute evenly across stages (rough estimate)
            ar_per_stage = len(ar_points) // pp
            ag_per_stage = len(ag_points) // pp
            for s in range(pp):
                stage_allreduce_count[s] = ar_per_stage
                stage_allgather_count[s] = ag_per_stage

    # DP bucket count estimate
    dp_bucket_count = 1
    if param_bytes is not None and bucket_size_bytes > 0:
        dp_bucket_count = max(1, (param_bytes + bucket_size_bytes - 1) // bucket_size_bytes)

    # Compute burden for each worker
    for pos in topology.positions:
        # PP burden: send to next stage, recv from prev stage (forward)
        # and reverse in backward
        pp_send = 0
        pp_recv = 0
        if pos.pp_stage < pp - 1:
            pp_send += 1  # forward activation
            pp_recv += 1  # backward gradient
        if pos.pp_stage > 0:
            pp_recv += 1  # forward activation
            pp_send += 1  # backward gradient

        # TP burden: based on stage
        tp_ar = stage_allreduce_count.get(pos.pp_stage, 0)
        tp_ag = stage_allgather_count.get(pos.pp_stage, 0)

        # DP burden: gradient sync (only if DP > 1)
        dp_ar = dp_bucket_count if dp > 1 else 0

        # Compute DP bytes (parameter gradients)
        dp_bytes = None
        if param_bytes is not None and dp > 1:
            # Each worker syncs its share of parameters
            dp_bytes = param_bytes // pp  # rough: params split across PP stages

        burdens[pos.worker_id] = NodeBurden(
            pp_send_count=pp_send,
            pp_recv_count=pp_recv,
            tp_allreduce_count=tp_ar,
            tp_allgather_count=tp_ag,
            dp_allreduce_count=dp_ar,
            dp_bytes=dp_bytes,
        )

    return burdens


def generate_mesh_dot(
    topology: WorkerTopology,
    *,
    mesh_topology: MeshTopologySnapshot | None = None,
    stage_mapping: StageMapping | None = None,
    tp_spec: ShardingSpec | None = None,
    pp_boundary_semantics: PPBoundarySemantics | None = None,
    param_bytes: int | None = None,
    show_burden: bool = True,
) -> str:
    """Generate Graphviz DOT visualization combining mesh and comm pattern.

    Args:
        topology: Worker topology (DP/TP/PP grid).
        mesh_topology: Optional measured network topology (latency/bandwidth).
        stage_mapping: Optional stage mapping for layer annotations.
        tp_spec: Optional TP spec for layer-aware sync info.
        pp_boundary_semantics: PP boundary semantics (TP_SHARDED or REPLICATED).
        param_bytes: Total model parameter bytes (for burden estimation).
        show_burden: Whether to include burden estimates in node labels.

    Returns:
        DOT format string.

    Example:
        Render in a Jupyter notebook using the ``graphviz`` Python package::

            from graphviz import Source
            from distensor.mesh.visualization import generate_mesh_dot

            dot = generate_mesh_dot(topology, stage_mapping=mapping, tp_spec=spec)
            Source(dot)  # Renders inline in notebook

        Requires Graphviz system binaries. Install with:
        - macOS: ``brew install graphviz``
        - Ubuntu: ``apt-get install graphviz``
        - Windows: ``choco install graphviz``

        Alternatively, copy the DOT string to an online renderer like
        https://dreampuf.github.io/GraphvizOnline/
    """
    from distensor.training.plan import PPBoundarySemantics

    cfg = topology.parallel_config
    dp, tp, pp = cfg.data_parallel, cfg.tensor_parallel, cfg.pipeline_parallel

    # Resolve PP boundary semantics
    resolved_semantics = pp_boundary_semantics
    if resolved_semantics is None:
        resolved_semantics = (
            PPBoundarySemantics.TP_SHARDED if tp > 1 else PPBoundarySemantics.REPLICATED
        )
    if resolved_semantics == PPBoundarySemantics.TP_SHARDED:
        fwd_label = "acts(tp_sharded)"
        bwd_label = "grads(tp_sharded)"
    else:
        fwd_label = "acts(replicated)"
        bwd_label = "grads(replicated)"

    # Compute node burdens if requested
    burdens: dict[str, NodeBurden] = {}
    if show_burden:
        burdens = compute_node_burdens(
            topology,
            stage_mapping=stage_mapping,
            tp_spec=tp_spec,
            param_bytes=param_bytes,
        )

    lines: list[str] = [
        "digraph mesh_comm_pattern {",
        "  rankdir=LR;",
        "  node [shape=box, fontsize=10];",
        "  edge [fontsize=8];",
        f'  label="Mesh Comm Pattern (DP={dp} TP={tp} PP={pp}, workers={topology.num_workers})";',
        "  labelloc=t;",
        "",
    ]

    # Build position -> worker_id map
    pos_map: dict[tuple[int, int, int], str] = {}
    for pos in topology.positions:
        pos_map[(pos.dp_rank, pos.tp_rank, pos.pp_stage)] = pos.worker_id

    # Worker nodes with labels
    lines.append("  // Worker nodes")
    for pos in topology.positions:
        nid = _node_id(pos.dp_rank, pos.tp_rank, pos.pp_stage)
        wid_short = _short_worker_id(pos.worker_id)

        label_parts = [
            f"dp={pos.dp_rank} tp={pos.tp_rank} pp={pos.pp_stage}",
            wid_short,
        ]

        # Add region/gpu if mesh topology available
        if mesh_topology and pos.worker_id in mesh_topology.worker_info:
            info = mesh_topology.worker_info[pos.worker_id]
            label_parts.append(f"{info.get('region', '?')}/{info.get('gpu_type', '?')}")

        # Add burden summary if available
        if pos.worker_id in burdens:
            burden = burdens[pos.worker_id]
            burden_str = burden.summary()
            if burden_str != "no comm":
                label_parts.append(burden_str)

        label = "\\n".join(label_parts)
        lines.append(f'  "{nid}" [label="{label}"];')

    lines.append("")

    # PP edges with latency/bandwidth annotations
    lines.append("  // PP forward/backward edges")
    for d in range(dp):
        for t in range(tp):
            for s in range(pp - 1):
                src_wid = pos_map.get((d, t, s))
                dst_wid = pos_map.get((d, t, s + 1))
                if src_wid is None or dst_wid is None:
                    continue

                src_nid = _node_id(d, t, s)
                dst_nid = _node_id(d, t, s + 1)

                # Get measured latency/bandwidth if available
                edge_attrs = []
                if mesh_topology:
                    lat = mesh_topology.get_latency(src_wid, dst_wid)
                    bw = mesh_topology.get_bandwidth(src_wid, dst_wid)
                    if lat is not None and lat > 0:
                        edge_attrs.append(f"{lat:.1f}ms")
                    if bw is not None and bw > 0 and bw != float("inf"):
                        edge_attrs.append(f"{bw:.1f}Gbps")

                fwd_extra = f" [{', '.join(edge_attrs)}]" if edge_attrs else ""
                lines.append(f'  "{src_nid}" -> "{dst_nid}" [label="{fwd_label}{fwd_extra}"];')
                lines.append(
                    f'  "{dst_nid}" -> "{src_nid}" [style=dashed, label="{bwd_label}{fwd_extra}"];'
                )

    lines.append("")

    # TP collective group nodes
    if tp > 1:
        lines.append("  // TP collective groups")

        # Detect TP sync points for layer-aware annotations
        stage_allreduce: dict[int, list[tuple[str, int]]] = {}  # stage -> [(layer, dim)]
        stage_allgather: dict[int, list[tuple[str, int]]] = {}  # stage -> [(layer, dim)]

        if tp_spec is not None:
            import re

            from distensor.sync.tp_sync import (
                detect_tp_allgather_points,
                detect_tp_sync_points,
            )

            ar_points = detect_tp_sync_points(tp_spec)
            ag_points = detect_tp_allgather_points(tp_spec)

            if stage_mapping is not None:
                # Map sync points to stages based on layer names
                for stage_id in range(pp):
                    modules = set(stage_mapping.stages.get(stage_id, ()))
                    ar_list: list[tuple[str, int]] = []
                    ag_list: list[tuple[str, int]] = []

                    for sp in ar_points:
                        # Check if layer pattern matches any module in stage
                        pattern = re.escape(sp.layer_name).replace(r"\*", "[^.]*")
                        regex = re.compile(f"^{pattern}$")
                        if any(regex.match(m) for m in modules):
                            ar_list.append((sp.layer_name, sp.shard_dim))

                    for ap in ag_points:
                        pattern = re.escape(ap.layer_name).replace(r"\*", "[^.]*")
                        regex = re.compile(f"^{pattern}$")
                        if any(regex.match(m) for m in modules):
                            ag_list.append((ap.layer_name, ap.gather_dim))

                    stage_allreduce[stage_id] = ar_list
                    stage_allgather[stage_id] = ag_list
            else:
                # No stage mapping: assign all to stage 0 or distribute evenly
                stage_allreduce[0] = [(sp.layer_name, sp.shard_dim) for sp in ar_points]
                stage_allgather[0] = [(ap.layer_name, ap.gather_dim) for ap in ag_points]

        for g in topology.get_all_tp_groups():
            gid = f"TP_DP{g.dp_rank}_PP{g.pp_stage}"
            label_parts = ["TP collective", f"dp={g.dp_rank} pp={g.pp_stage}"]

            # Add AllReduce ops for this stage
            ar_ops = stage_allreduce.get(g.pp_stage, [])
            if ar_ops:
                for layer, dim in ar_ops[:3]:  # Limit to first 3 for readability
                    label_parts.append(f"AllReduce: {layer} (dim={dim})")
                if len(ar_ops) > 3:
                    label_parts.append(f"... +{len(ar_ops) - 3} more AllReduce")

            # Add AllGather ops for this stage
            ag_ops = stage_allgather.get(g.pp_stage, [])
            if ag_ops:
                for layer, dim in ag_ops[:3]:  # Limit to first 3 for readability
                    label_parts.append(f"AllGather: {layer} (dim={dim})")
                if len(ag_ops) > 3:
                    label_parts.append(f"... +{len(ag_ops) - 3} more AllGather")

            # Add within-group network stats if mesh topology available
            if mesh_topology and len(g.workers) > 1:
                lats = []
                bws = []
                for w1 in g.workers:
                    for w2 in g.workers:
                        if w1.worker_id != w2.worker_id:
                            lat = mesh_topology.get_latency(w1.worker_id, w2.worker_id)
                            bw = mesh_topology.get_bandwidth(w1.worker_id, w2.worker_id)
                            if lat is not None and lat > 0:
                                lats.append(lat)
                            if bw is not None and bw > 0 and bw != float("inf"):
                                bws.append(bw)
                if lats:
                    label_parts.append(f"avg lat: {sum(lats)/len(lats):.1f}ms")
                if bws:
                    label_parts.append(f"min bw: {min(bws):.1f}Gbps")

            label = "\\n".join(label_parts)
            lines.append(f'  "{gid}" [shape=ellipse, label="{label}"];')
            for w in g.workers:
                wnid = _node_id(w.dp_rank, w.tp_rank, w.pp_stage)
                lines.append(f'  "{wnid}" -> "{gid}" [dir=none, color=blue, style=dotted];')
        lines.append("")

    # DP collective group nodes
    if dp > 1:
        lines.append("  // DP collective groups")
        for g in topology.get_all_dp_groups():
            gid = f"DP_TP{g.tp_rank}_PP{g.pp_stage}"
            label_parts = ["DP grad AllReduce", f"tp={g.tp_rank} pp={g.pp_stage}"]

            # Add within-group network stats
            if mesh_topology and len(g.workers) > 1:
                lats = []
                bws = []
                for w1 in g.workers:
                    for w2 in g.workers:
                        if w1.worker_id != w2.worker_id:
                            lat = mesh_topology.get_latency(w1.worker_id, w2.worker_id)
                            bw = mesh_topology.get_bandwidth(w1.worker_id, w2.worker_id)
                            if lat is not None and lat > 0:
                                lats.append(lat)
                            if bw is not None and bw > 0 and bw != float("inf"):
                                bws.append(bw)
                if lats:
                    label_parts.append(f"avg lat: {sum(lats)/len(lats):.1f}ms")
                if bws:
                    label_parts.append(f"min bw: {min(bws):.1f}Gbps")

            label = "\\n".join(label_parts)
            lines.append(f'  "{gid}" [shape=ellipse, label="{label}"];')
            for w in g.workers:
                wnid = _node_id(w.dp_rank, w.tp_rank, w.pp_stage)
                lines.append(f'  "{wnid}" -> "{gid}" [dir=none, color=green, style=dotted];')
        lines.append("")

    lines.append("}")
    return "\n".join(lines)
