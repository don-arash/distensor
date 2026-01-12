from __future__ import annotations

from distensor.core.config import ParallelConfig
from distensor.nn.sharding import Shard, ShardingSpec, StageMapping
from distensor.sync.groups import WorkerTopology
from distensor.sync.visualization import visualize_comm_pattern
from distensor.training.plan import PPBoundarySemantics


def test_visualize_comm_pattern_contains_pp_links_and_collectives() -> None:
    cfg = ParallelConfig(
        data_parallel=2, tensor_parallel=2, pipeline_parallel=2, sequence_parallel=1
    )
    worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
    topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

    viz = visualize_comm_pattern(topo, max_workers_explicit=64)

    # PP edges (now include semantics in labels)
    assert "acts(" in viz.mermaid
    assert "grads(" in viz.mermaid

    # TP collectives
    assert "TP collective" in viz.mermaid

    # DP collectives
    assert "DP grad AllReduce" in viz.mermaid


def test_visualize_comm_pattern_includes_layer_aware_tp_annotations() -> None:
    cfg = ParallelConfig(
        data_parallel=1, tensor_parallel=2, pipeline_parallel=2, sequence_parallel=1
    )
    worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
    topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

    # Stage 0 has a TP row-parallel layer (requires AllReduce), stage 1 has a standalone
    # column-parallel layer (requires AllGather).
    stage_mapping = StageMapping.from_dict(
        {
            0: ["layers.0.mlp.down_proj"],
            1: ["layers.1.mlp.up_proj"],
        }
    )
    tp_spec = ShardingSpec.from_dict(
        {
            "layers.0.mlp.down_proj.weight": Shard(dim=1),  # row-parallel -> AllReduce
            "layers.1.mlp.up_proj.weight": Shard(dim=0),  # column-parallel -> may AllGather
        }
    )

    viz = visualize_comm_pattern(topo, stage_mapping=stage_mapping, tp_spec=tp_spec)

    assert "AllReduce" in viz.mermaid
    assert "layers.0.mlp.down_proj" in viz.mermaid
    assert "AllGather" in viz.mermaid
    assert "layers.1.mlp.up_proj" in viz.mermaid


def test_visualize_comm_pattern_pp_boundary_semantics_tp_sharded() -> None:
    """Test that TP_SHARDED semantics produces correct edge labels."""
    cfg = ParallelConfig(
        data_parallel=1, tensor_parallel=2, pipeline_parallel=2, sequence_parallel=1
    )
    worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
    topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

    viz = visualize_comm_pattern(
        topo,
        pp_boundary_semantics=PPBoundarySemantics.TP_SHARDED,
    )

    # Check labels in ASCII
    assert "PP boundaries: TP-sharded" in viz.ascii

    # Check labels in Mermaid
    assert "acts(tp_sharded)" in viz.mermaid
    assert "grads(tp_sharded)" in viz.mermaid

    # Check labels in DOT
    assert "acts(tp_sharded)" in viz.dot
    assert "grads(tp_sharded)" in viz.dot


def test_visualize_comm_pattern_pp_boundary_semantics_replicated() -> None:
    """Test that REPLICATED semantics produces correct edge labels."""
    cfg = ParallelConfig(
        data_parallel=1, tensor_parallel=2, pipeline_parallel=2, sequence_parallel=1
    )
    worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
    topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

    viz = visualize_comm_pattern(
        topo,
        pp_boundary_semantics=PPBoundarySemantics.REPLICATED,
    )

    # Check labels in ASCII
    assert "PP boundaries: replicated" in viz.ascii

    # Check labels in Mermaid
    assert "acts(replicated)" in viz.mermaid
    assert "grads(replicated)" in viz.mermaid

    # Check labels in DOT
    assert "acts(replicated)" in viz.dot
    assert "grads(replicated)" in viz.dot


def test_visualize_comm_pattern_pp_boundary_semantics_default() -> None:
    """Test that default semantics is TP_SHARDED when TP>1, REPLICATED when TP=1."""
    # TP > 1 -> default is TP_SHARDED
    cfg_tp = ParallelConfig(
        data_parallel=1, tensor_parallel=2, pipeline_parallel=2, sequence_parallel=1
    )
    worker_ids_tp = [f"w{i}" for i in range(cfg_tp.total_workers)]
    topo_tp = WorkerTopology.from_worker_ids(worker_ids_tp, cfg_tp)

    viz_tp = visualize_comm_pattern(topo_tp)
    assert "acts(tp_sharded)" in viz_tp.mermaid

    # TP = 1 -> default is REPLICATED
    cfg_no_tp = ParallelConfig(
        data_parallel=2, tensor_parallel=1, pipeline_parallel=2, sequence_parallel=1
    )
    worker_ids_no_tp = [f"w{i}" for i in range(cfg_no_tp.total_workers)]
    topo_no_tp = WorkerTopology.from_worker_ids(worker_ids_no_tp, cfg_no_tp)

    viz_no_tp = visualize_comm_pattern(topo_no_tp)
    assert "acts(replicated)" in viz_no_tp.mermaid


def test_visualize_comm_pattern_dot_structure() -> None:
    """Test DOT output has correct structure (nodes, edges, directives)."""
    cfg = ParallelConfig(
        data_parallel=2, tensor_parallel=2, pipeline_parallel=2, sequence_parallel=1
    )
    worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
    topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

    viz = visualize_comm_pattern(topo)

    # Check DOT has required structural elements
    assert "digraph comm_pattern {" in viz.dot
    assert "rankdir=LR;" in viz.dot
    assert 'label="Comm Pattern' in viz.dot
    assert "}" in viz.dot

    # Check worker nodes are defined
    assert '"D0_P0_T0"' in viz.dot or "D0_P0_T0" in viz.dot

    # Check PP edges exist (forward and backward)
    assert "->" in viz.dot  # Forward edges
    assert "style=dashed" in viz.dot  # Backward edges

    # Check collective group nodes exist
    assert "TP collective" in viz.dot or "TP_AR" in viz.dot
    assert "DP grad AllReduce" in viz.dot or "DP_AR" in viz.dot


def test_visualize_comm_pattern_dot_explicit_workers() -> None:
    """Test DOT output includes explicit worker nodes when under threshold."""
    cfg = ParallelConfig(
        data_parallel=1, tensor_parallel=2, pipeline_parallel=2, sequence_parallel=1
    )
    worker_ids = [f"worker-{i}" for i in range(cfg.total_workers)]
    topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

    viz = visualize_comm_pattern(topo, max_workers_explicit=64)

    # Check all worker nodes appear (check once, pattern should appear for all workers)
    assert "worker-" in viz.dot


def test_visualize_comm_pattern_dot_grouped_view() -> None:
    """Test DOT output falls back to grouped view when too many workers."""
    cfg = ParallelConfig(
        data_parallel=2, tensor_parallel=2, pipeline_parallel=2, sequence_parallel=1
    )
    worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
    topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

    # Set max_workers very low to trigger grouped view
    viz = visualize_comm_pattern(topo, max_workers_explicit=2)

    # Should have grouped view indicator
    assert "Grouped" in viz.dot or "too many workers" in viz.dot
