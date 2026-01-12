"""Tests for mesh.visualization module."""

from __future__ import annotations

from absl.testing import absltest

from distensor.core.config import ParallelConfig
from distensor.mesh.visualization import (
    MeshTopologySnapshot,
    NodeBurden,
    compute_node_burdens,
    generate_mesh_dot,
)
from distensor.nn.sharding import Shard, ShardingSpec, StageMapping
from distensor.sync.groups import WorkerTopology
from distensor.training.plan import PPBoundarySemantics


class NodeBurdenTest(absltest.TestCase):
    def test_creation_defaults(self) -> None:
        burden = NodeBurden()
        self.assertEqual(burden.pp_send_count, 0)
        self.assertEqual(burden.pp_recv_count, 0)
        self.assertIsNone(burden.pp_bytes)
        self.assertEqual(burden.tp_allreduce_count, 0)
        self.assertEqual(burden.tp_allgather_count, 0)
        self.assertIsNone(burden.tp_bytes)
        self.assertEqual(burden.dp_allreduce_count, 0)
        self.assertIsNone(burden.dp_bytes)

    def test_creation_with_values(self) -> None:
        burden = NodeBurden(
            pp_send_count=2,
            pp_recv_count=2,
            pp_bytes=1024 * 1024,
            tp_allreduce_count=4,
            tp_allgather_count=2,
            tp_bytes=512 * 1024,
            dp_allreduce_count=1,
            dp_bytes=100 * 1024 * 1024,
        )
        self.assertEqual(burden.pp_send_count, 2)
        self.assertEqual(burden.pp_bytes, 1024 * 1024)
        self.assertEqual(burden.tp_allreduce_count, 4)
        self.assertEqual(burden.dp_allreduce_count, 1)

    def test_summary_no_comm(self) -> None:
        burden = NodeBurden()
        self.assertEqual(burden.summary(), "no comm")

    def test_summary_with_pp_only(self) -> None:
        burden = NodeBurden(pp_send_count=1, pp_recv_count=1)
        summary = burden.summary()
        self.assertIn("PP:", summary)
        self.assertIn("1↑", summary)
        self.assertIn("1↓", summary)

    def test_summary_with_pp_bytes(self) -> None:
        burden = NodeBurden(pp_send_count=1, pp_recv_count=1, pp_bytes=1024 * 1024)
        summary = burden.summary()
        self.assertIn("1.0MB", summary)

    def test_summary_with_tp_only(self) -> None:
        burden = NodeBurden(tp_allreduce_count=4, tp_allgather_count=2)
        summary = burden.summary()
        self.assertIn("TP:", summary)
        self.assertIn("4AR", summary)
        self.assertIn("2AG", summary)

    def test_summary_with_dp_only(self) -> None:
        burden = NodeBurden(dp_allreduce_count=3, dp_bytes=100 * 1024 * 1024)
        summary = burden.summary()
        self.assertIn("DP:", summary)
        self.assertIn("3AR", summary)
        self.assertIn("100.0MB", summary)

    def test_summary_all_components(self) -> None:
        burden = NodeBurden(
            pp_send_count=1,
            pp_recv_count=1,
            tp_allreduce_count=2,
            tp_allgather_count=1,
            dp_allreduce_count=1,
        )
        summary = burden.summary()
        self.assertIn("PP:", summary)
        self.assertIn("TP:", summary)
        self.assertIn("DP:", summary)
        self.assertIn("|", summary)  # Separator between components


class MeshTopologySnapshotTest(absltest.TestCase):
    def test_creation(self) -> None:
        snapshot = MeshTopologySnapshot(
            participant_ids=["w0", "w1"],
            bandwidth_matrix=[[float("inf"), 10.0], [10.0, float("inf")]],
            latency_matrix=[[0.0, 1.5], [1.5, 0.0]],
        )
        self.assertEqual(snapshot.participant_ids, ["w0", "w1"])
        self.assertEqual(len(snapshot.bandwidth_matrix), 2)
        self.assertEqual(len(snapshot.latency_matrix), 2)

    def test_get_latency(self) -> None:
        snapshot = MeshTopologySnapshot(
            participant_ids=["w0", "w1", "w2"],
            bandwidth_matrix=[
                [float("inf"), 10.0, 8.0],
                [10.0, float("inf"), 12.0],
                [8.0, 12.0, float("inf")],
            ],
            latency_matrix=[[0.0, 1.5, 2.0], [1.5, 0.0, 1.8], [2.0, 1.8, 0.0]],
        )
        self.assertEqual(snapshot.get_latency("w0", "w1"), 1.5)
        self.assertEqual(snapshot.get_latency("w1", "w2"), 1.8)
        self.assertEqual(snapshot.get_latency("w0", "w0"), 0.0)

    def test_get_latency_unknown_worker(self) -> None:
        snapshot = MeshTopologySnapshot(
            participant_ids=["w0", "w1"],
            bandwidth_matrix=[[float("inf"), 10.0], [10.0, float("inf")]],
            latency_matrix=[[0.0, 1.5], [1.5, 0.0]],
        )
        self.assertIsNone(snapshot.get_latency("w0", "w99"))
        self.assertIsNone(snapshot.get_latency("w99", "w0"))

    def test_get_bandwidth(self) -> None:
        snapshot = MeshTopologySnapshot(
            participant_ids=["w0", "w1"],
            bandwidth_matrix=[[float("inf"), 25.0], [25.0, float("inf")]],
            latency_matrix=[[0.0, 1.0], [1.0, 0.0]],
        )
        self.assertEqual(snapshot.get_bandwidth("w0", "w1"), 25.0)
        self.assertEqual(snapshot.get_bandwidth("w0", "w0"), float("inf"))

    def test_get_bandwidth_unknown_worker(self) -> None:
        snapshot = MeshTopologySnapshot(
            participant_ids=["w0", "w1"],
            bandwidth_matrix=[[float("inf"), 10.0], [10.0, float("inf")]],
            latency_matrix=[[0.0, 1.0], [1.0, 0.0]],
        )
        self.assertIsNone(snapshot.get_bandwidth("w0", "unknown"))

    def test_with_worker_info(self) -> None:
        snapshot = MeshTopologySnapshot(
            participant_ids=["w0", "w1"],
            bandwidth_matrix=[[float("inf"), 10.0], [10.0, float("inf")]],
            latency_matrix=[[0.0, 1.0], [1.0, 0.0]],
            worker_info={
                "w0": {"region": "us-east-1", "gpu_type": "A100"},
                "w1": {"region": "us-west-2", "gpu_type": "V100"},
            },
        )
        self.assertEqual(snapshot.worker_info["w0"]["region"], "us-east-1")
        self.assertEqual(snapshot.worker_info["w1"]["gpu_type"], "V100")


class ComputeNodeBurdensTest(absltest.TestCase):
    def test_single_worker_no_comm(self) -> None:
        cfg = ParallelConfig(
            data_parallel=1, tensor_parallel=1, pipeline_parallel=1, sequence_parallel=1
        )
        topo = WorkerTopology.from_worker_ids(["w0"], cfg)
        burdens = compute_node_burdens(topo)

        self.assertIn("w0", burdens)
        burden = burdens["w0"]
        # Single worker has no PP, no DP, no TP comm
        self.assertEqual(burden.pp_send_count, 0)
        self.assertEqual(burden.pp_recv_count, 0)
        self.assertEqual(burden.dp_allreduce_count, 0)
        self.assertEqual(burden.tp_allreduce_count, 0)

    def test_pp_only_topology(self) -> None:
        cfg = ParallelConfig(
            data_parallel=1, tensor_parallel=1, pipeline_parallel=3, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)
        burdens = compute_node_burdens(topo)

        # First stage (pp=0): sends fwd, recvs bwd
        first = burdens["w0"]
        self.assertEqual(first.pp_send_count, 1)  # fwd acts
        self.assertEqual(first.pp_recv_count, 1)  # bwd grads

        # Middle stage (pp=1): sends+recvs both directions
        middle = burdens["w1"]
        self.assertEqual(middle.pp_send_count, 2)  # fwd to next + bwd to prev
        self.assertEqual(middle.pp_recv_count, 2)  # fwd from prev + bwd from next

        # Last stage (pp=2): recvs fwd, sends bwd
        last = burdens["w2"]
        self.assertEqual(last.pp_send_count, 1)  # bwd grads
        self.assertEqual(last.pp_recv_count, 1)  # fwd acts

    def test_dp_only_topology(self) -> None:
        cfg = ParallelConfig(
            data_parallel=4, tensor_parallel=1, pipeline_parallel=1, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)
        burdens = compute_node_burdens(topo)

        for wid in worker_ids:
            burden = burdens[wid]
            # Each worker participates in DP gradient sync
            self.assertGreater(burden.dp_allreduce_count, 0)
            # No PP since only 1 stage
            self.assertEqual(burden.pp_send_count, 0)
            self.assertEqual(burden.pp_recv_count, 0)

    def test_tp_only_topology_with_spec(self) -> None:
        cfg = ParallelConfig(
            data_parallel=1, tensor_parallel=2, pipeline_parallel=1, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        # Create a TP spec with known sync points
        tp_spec = ShardingSpec.from_dict(
            {
                "layer.weight": Shard(dim=1),  # row-parallel -> AllReduce
            }
        )
        stage_mapping = StageMapping.from_dict({0: ["layer"]})

        burdens = compute_node_burdens(topo, stage_mapping=stage_mapping, tp_spec=tp_spec)

        for wid in worker_ids:
            burden = burdens[wid]
            # No DP since DP=1
            self.assertEqual(burden.dp_allreduce_count, 0)
            # No PP since PP=1
            self.assertEqual(burden.pp_send_count, 0)

    def test_dp_bytes_estimation(self) -> None:
        cfg = ParallelConfig(
            data_parallel=2, tensor_parallel=1, pipeline_parallel=2, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        param_bytes = 1_000_000_000  # 1GB
        burdens = compute_node_burdens(topo, param_bytes=param_bytes)

        for wid in worker_ids:
            burden = burdens[wid]
            # DP bytes should be set and split across PP stages
            self.assertIsNotNone(burden.dp_bytes)
            self.assertEqual(burden.dp_bytes, param_bytes // 2)  # Split across 2 PP stages


class GenerateMeshDotTest(absltest.TestCase):
    def test_basic_structure(self) -> None:
        cfg = ParallelConfig(
            data_parallel=2, tensor_parallel=2, pipeline_parallel=2, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        dot = generate_mesh_dot(topo)

        # Check basic DOT structure
        self.assertIn("digraph mesh_comm_pattern {", dot)
        self.assertIn("rankdir=LR;", dot)
        self.assertIn("}", dot)
        self.assertIn('label="Mesh Comm Pattern', dot)

    def test_worker_nodes_present(self) -> None:
        cfg = ParallelConfig(
            data_parallel=1, tensor_parallel=2, pipeline_parallel=2, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        dot = generate_mesh_dot(topo)

        # Check that all worker node IDs appear
        self.assertIn("D0_P0_T0", dot)
        self.assertIn("D0_P0_T1", dot)
        self.assertIn("D0_P1_T0", dot)
        self.assertIn("D0_P1_T1", dot)

    def test_pp_edges_present(self) -> None:
        cfg = ParallelConfig(
            data_parallel=1, tensor_parallel=1, pipeline_parallel=3, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        dot = generate_mesh_dot(topo)

        # Check PP forward edges
        self.assertIn("D0_P0_T0", dot)
        self.assertIn("D0_P1_T0", dot)
        self.assertIn("D0_P2_T0", dot)
        self.assertIn("->", dot)

        # Check backward edges (dashed)
        self.assertIn("style=dashed", dot)

    def test_tp_sharded_semantics(self) -> None:
        cfg = ParallelConfig(
            data_parallel=1, tensor_parallel=2, pipeline_parallel=2, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        dot = generate_mesh_dot(topo, pp_boundary_semantics=PPBoundarySemantics.TP_SHARDED)

        self.assertIn("acts(tp_sharded)", dot)
        self.assertIn("grads(tp_sharded)", dot)

    def test_replicated_semantics(self) -> None:
        cfg = ParallelConfig(
            data_parallel=1, tensor_parallel=2, pipeline_parallel=2, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        dot = generate_mesh_dot(topo, pp_boundary_semantics=PPBoundarySemantics.REPLICATED)

        self.assertIn("acts(replicated)", dot)
        self.assertIn("grads(replicated)", dot)

    def test_tp_collective_groups(self) -> None:
        cfg = ParallelConfig(
            data_parallel=1, tensor_parallel=2, pipeline_parallel=1, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        dot = generate_mesh_dot(topo)

        # Check TP collective group appears
        self.assertIn("TP collective", dot)
        self.assertIn("TP_DP0_PP0", dot)
        # Check edges to group (blue, dotted)
        self.assertIn("color=blue", dot)
        self.assertIn("style=dotted", dot)

    def test_dp_collective_groups(self) -> None:
        cfg = ParallelConfig(
            data_parallel=2, tensor_parallel=1, pipeline_parallel=1, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        dot = generate_mesh_dot(topo)

        # Check DP collective group appears
        self.assertIn("DP grad sync", dot)
        self.assertIn("DP_TP0_PP0", dot)
        # Check edges to group (green, dotted)
        self.assertIn("color=green", dot)

    def test_burden_in_labels(self) -> None:
        cfg = ParallelConfig(
            data_parallel=2, tensor_parallel=2, pipeline_parallel=2, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        dot = generate_mesh_dot(topo, show_burden=True)

        # Node labels should contain burden indicators
        self.assertIn("PP:", dot)  # PP burden for middle/edge nodes
        self.assertIn("DP:", dot)  # DP burden since DP > 1

    def test_no_burden_when_disabled(self) -> None:
        cfg = ParallelConfig(
            data_parallel=2, tensor_parallel=1, pipeline_parallel=2, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        dot = generate_mesh_dot(topo, show_burden=False)

        # Should still have nodes but without burden details in same format
        self.assertIn("D0_P0_T0", dot)
        # The detailed burden format shouldn't appear
        self.assertNotIn("↑", dot)
        self.assertNotIn("↓", dot)

    def test_with_mesh_topology_latency_bandwidth(self) -> None:
        cfg = ParallelConfig(
            data_parallel=1, tensor_parallel=1, pipeline_parallel=2, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        mesh = MeshTopologySnapshot(
            participant_ids=worker_ids,
            bandwidth_matrix=[[float("inf"), 25.0], [25.0, float("inf")]],
            latency_matrix=[[0.0, 1.5], [1.5, 0.0]],
        )

        dot = generate_mesh_dot(topo, mesh_topology=mesh)

        # Check edge annotations include latency and bandwidth
        self.assertIn("1.5ms", dot)
        self.assertIn("25.0Gbps", dot)

    def test_with_mesh_topology_worker_info(self) -> None:
        cfg = ParallelConfig(
            data_parallel=1, tensor_parallel=2, pipeline_parallel=1, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        mesh = MeshTopologySnapshot(
            participant_ids=worker_ids,
            bandwidth_matrix=[[float("inf"), 10.0], [10.0, float("inf")]],
            latency_matrix=[[0.0, 1.0], [1.0, 0.0]],
            worker_info={
                "w0": {"region": "us-east", "gpu_type": "A100", "p2p_endpoint": "host0:50051"},
                "w1": {"region": "us-west", "gpu_type": "V100", "p2p_endpoint": "host1:50051"},
            },
        )

        dot = generate_mesh_dot(topo, mesh_topology=mesh)

        # Check worker info appears in node labels
        self.assertIn("us-east", dot)
        self.assertIn("A100", dot)
        self.assertIn("us-west", dot)
        self.assertIn("V100", dot)


class GenerateMeshDotTPCollectiveTypesTest(absltest.TestCase):
    def test_tp_collective_shows_allreduce_with_dim(self) -> None:
        """Test that TP collective shows AllReduce ops with layer info."""
        cfg = ParallelConfig(
            data_parallel=1, tensor_parallel=2, pipeline_parallel=2, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        # Row-parallel layer (dim=1) triggers AllReduce
        tp_spec = ShardingSpec.from_dict(
            {
                "layer0.weight": Shard(dim=1),  # Row-parallel -> AllReduce
            }
        )
        stage_mapping = StageMapping.from_dict({0: ["layer0"], 1: ["layer1"]})

        dot = generate_mesh_dot(topo, stage_mapping=stage_mapping, tp_spec=tp_spec)

        # Check AllReduce appears with layer info
        self.assertIn("AllReduce", dot)
        self.assertIn("layer0", dot)
        self.assertIn("row-par", dot)  # row-parallel indicator

    def test_tp_collective_shows_allgather_with_dim(self) -> None:
        """Test that TP collective shows AllGather ops with dimensions."""
        cfg = ParallelConfig(
            data_parallel=1, tensor_parallel=2, pipeline_parallel=2, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        # Column-parallel layer (dim=0) triggers AllGather
        tp_spec = ShardingSpec.from_dict(
            {
                "layer1.weight": Shard(dim=0),  # Column-parallel -> AllGather
            }
        )
        stage_mapping = StageMapping.from_dict({0: ["layer0"], 1: ["layer1"]})

        dot = generate_mesh_dot(topo, stage_mapping=stage_mapping, tp_spec=tp_spec)

        # Check AllGather appears with layer and dimension
        self.assertIn("AllGather", dot)
        self.assertIn("layer1", dot)

    def test_tp_collective_shows_both_op_types(self) -> None:
        """Test that TP collective shows both AllReduce and AllGather when present."""
        cfg = ParallelConfig(
            data_parallel=1, tensor_parallel=2, pipeline_parallel=1, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        # Mixed: row-parallel and column-parallel layers in same stage
        tp_spec = ShardingSpec.from_dict(
            {
                "mlp.down.weight": Shard(dim=1),  # Row-parallel -> AllReduce
                "mlp.up.weight": Shard(dim=0),  # Column-parallel -> AllGather
            }
        )
        stage_mapping = StageMapping.from_dict({0: ["mlp.down", "mlp.up"]})

        dot = generate_mesh_dot(topo, stage_mapping=stage_mapping, tp_spec=tp_spec)

        # Both should appear
        self.assertIn("AllReduce", dot)
        self.assertIn("AllGather", dot)
        self.assertIn("mlp.down", dot)
        self.assertIn("mlp.up", dot)

    def test_tp_collective_without_spec_shows_generic(self) -> None:
        """Test that TP collective shows generic label when no tp_spec provided."""
        cfg = ParallelConfig(
            data_parallel=1, tensor_parallel=2, pipeline_parallel=1, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        dot = generate_mesh_dot(topo)

        # Should have TP collective but no specific ops in the collective node itself
        self.assertIn("TP collective", dot)
        # Should NOT have layer-specific AllReduce/AllGather annotations (only legend)
        self.assertNotIn("AllReduce(SUM) after", dot)
        self.assertNotIn("AllGather after", dot)


class GenerateExecutionSequenceDotTest(absltest.TestCase):
    def test_basic_structure(self) -> None:
        """Test execution sequence DOT has correct structure."""
        from distensor.mesh.visualization import generate_execution_sequence_dot

        cfg = ParallelConfig(
            data_parallel=1, tensor_parallel=2, pipeline_parallel=2, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        dot = generate_execution_sequence_dot(topo)

        self.assertIn("digraph execution_sequence {", dot)
        self.assertIn("Execution Sequence", dot)
        self.assertIn("Forward Pass", dot)
        self.assertIn("Backward Pass", dot)

    def test_shows_pp_stages(self) -> None:
        """Test that PP stages are shown as subgraphs."""
        from distensor.mesh.visualization import generate_execution_sequence_dot

        cfg = ParallelConfig(
            data_parallel=1, tensor_parallel=1, pipeline_parallel=3, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        dot = generate_execution_sequence_dot(topo)

        self.assertIn("PP Stage 0", dot)
        self.assertIn("PP Stage 1", dot)
        self.assertIn("PP Stage 2", dot)

    def test_shows_tp_allreduce(self) -> None:
        """Test that TP AllReduce is shown inline."""
        from distensor.mesh.visualization import generate_execution_sequence_dot

        cfg = ParallelConfig(
            data_parallel=1, tensor_parallel=2, pipeline_parallel=1, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        tp_spec = ShardingSpec.from_dict(
            {
                "layer0.weight": Shard(dim=1),  # Row-parallel -> AllReduce
            }
        )
        stage_mapping = StageMapping.from_dict({0: ["layer0"]})

        dot = generate_execution_sequence_dot(topo, stage_mapping=stage_mapping, tp_spec=tp_spec)

        self.assertIn("TP AllReduce", dot)
        self.assertIn("sum", dot.lower())

    def test_shows_dp_sync_in_backward(self) -> None:
        """Test that DP sync is shown in backward pass."""
        from distensor.mesh.visualization import generate_execution_sequence_dot

        cfg = ParallelConfig(
            data_parallel=2, tensor_parallel=1, pipeline_parallel=1, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        dot = generate_execution_sequence_dot(topo)

        self.assertIn("DP AllReduce", dot)
        self.assertIn("sum gradients", dot)  # SUM then divide for average

    def test_shows_pp_transfers(self) -> None:
        """Test that PP transfers are shown between stages."""
        from distensor.mesh.visualization import generate_execution_sequence_dot

        cfg = ParallelConfig(
            data_parallel=1, tensor_parallel=2, pipeline_parallel=2, sequence_parallel=1
        )
        worker_ids = [f"w{i}" for i in range(cfg.total_workers)]
        topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

        dot = generate_execution_sequence_dot(topo)

        self.assertIn("Send to Stage", dot)
        self.assertIn("Recv from Stage", dot)
        self.assertIn("PP transfer", dot)

    def test_legend_present(self) -> None:
        """Test that legend is included."""
        from distensor.mesh.visualization import generate_execution_sequence_dot

        cfg = ParallelConfig(
            data_parallel=1, tensor_parallel=1, pipeline_parallel=1, sequence_parallel=1
        )
        topo = WorkerTopology.from_worker_ids(["w0"], cfg)

        dot = generate_execution_sequence_dot(topo)

        self.assertIn("Legend", dot)
        self.assertIn("AllReduce", dot)
        self.assertIn("AllGather", dot)


if __name__ == "__main__":
    absltest.main()
