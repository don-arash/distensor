"""Tests for TP synchronization."""

import torch
from absl.testing import absltest

from distensor.nn.sharding import Replicate, Shard, TensorParallelSpec
from distensor.sync.groups import TPGroup, WorkerPosition
from distensor.sync.tp_sync import (
    TPSyncExecutor,
    TPSyncPoint,
    count_sync_points_per_layer,
    detect_tp_sync_points,
)


class TestTPSyncPoint(absltest.TestCase):
    """Tests for TPSyncPoint."""

    def test_basic_creation(self):
        point = TPSyncPoint(
            param_name="layers.0.self_attn.o_proj.weight",
            layer_name="layers.0.self_attn.o_proj",
            shard_dim=1,
        )
        self.assertEqual(point.param_name, "layers.0.self_attn.o_proj.weight")
        self.assertEqual(point.layer_name, "layers.0.self_attn.o_proj")
        self.assertEqual(point.shard_dim, 1)

    def test_to_dict(self):
        point = TPSyncPoint(
            param_name="layers.0.self_attn.o_proj.weight",
            layer_name="layers.0.self_attn.o_proj",
            shard_dim=1,
        )
        d = point.to_dict()
        self.assertEqual(d["param_name"], "layers.0.self_attn.o_proj.weight")
        self.assertEqual(d["shard_dim"], 1)


class TestDetectTPSyncPoints(absltest.TestCase):
    """Tests for detect_tp_sync_points."""

    def test_row_parallel_detected(self):
        spec = TensorParallelSpec(
            {
                "layers.*.self_attn.o_proj.weight": Shard(dim=1),  # Row-parallel
            }
        )
        points = detect_tp_sync_points(spec)
        self.assertEqual(len(points), 1)
        self.assertEqual(points[0].shard_dim, 1)

    def test_column_parallel_not_detected(self):
        spec = TensorParallelSpec(
            {
                "layers.*.self_attn.q_proj.weight": Shard(dim=0),  # Column-parallel
            }
        )
        points = detect_tp_sync_points(spec)
        self.assertEqual(len(points), 0)

    def test_replicate_not_detected(self):
        spec = TensorParallelSpec(
            {
                "layers.*.input_layernorm.weight": Replicate(),
            }
        )
        points = detect_tp_sync_points(spec)
        self.assertEqual(len(points), 0)

    def test_transformer_pattern(self):
        # Typical transformer TP spec
        spec = TensorParallelSpec(
            {
                "layers.*.self_attn.q_proj.weight": Shard(dim=0),
                "layers.*.self_attn.k_proj.weight": Shard(dim=0),
                "layers.*.self_attn.v_proj.weight": Shard(dim=0),
                "layers.*.self_attn.o_proj.weight": Shard(dim=1),  # Sync point
                "layers.*.mlp.gate_proj.weight": Shard(dim=0),
                "layers.*.mlp.up_proj.weight": Shard(dim=0),
                "layers.*.mlp.down_proj.weight": Shard(dim=1),  # Sync point
                "layers.*.input_layernorm.weight": Replicate(),
            }
        )
        points = detect_tp_sync_points(spec)
        # Should detect o_proj and down_proj
        self.assertEqual(len(points), 2)
        layer_names = [p.layer_name for p in points]
        self.assertIn("layers.*.self_attn.o_proj", layer_names)
        self.assertIn("layers.*.mlp.down_proj", layer_names)


class TestCountSyncPointsPerLayer(absltest.TestCase):
    """Tests for count_sync_points_per_layer."""

    def test_standard_transformer(self):
        spec = TensorParallelSpec(
            {
                "layers.*.self_attn.o_proj.weight": Shard(dim=1),
                "layers.*.mlp.down_proj.weight": Shard(dim=1),
            }
        )
        counts = count_sync_points_per_layer(spec, num_layers=32)
        self.assertEqual(counts["attention"], 32)
        self.assertEqual(counts["mlp"], 32)
        self.assertEqual(counts["total"], 64)
        self.assertEqual(counts["patterns"], 2)


class TestTPSyncExecutor(absltest.TestCase):
    """Tests for TPSyncExecutor."""

    def test_single_worker_no_reduction(self):
        workers = (WorkerPosition(worker_id="w0", dp_rank=0, tp_rank=0, pp_stage=0),)
        group = TPGroup(dp_rank=0, pp_stage=0, workers=workers)
        executor = TPSyncExecutor(tp_group=group)

        tensor = torch.randn(10)
        result = executor.allreduce(tensor)
        torch.testing.assert_close(result, tensor)

    def test_multi_worker_allreduce_simulation(self):
        workers = tuple(
            WorkerPosition(worker_id=f"w{i}", dp_rank=0, tp_rank=i, pp_stage=0)
            for i in range(4)
        )
        group = TPGroup(dp_rank=0, pp_stage=0, workers=workers)
        executor = TPSyncExecutor(tp_group=group)

        # Simulate tensors from each TP rank
        all_tensors = [torch.ones(5) * (i + 1) for i in range(4)]
        result = executor.allreduce(torch.zeros(5), all_tensors=all_tensors)

        # Sum of 1+2+3+4 = 10
        expected = torch.ones(5) * 10
        torch.testing.assert_close(result, expected)

    def test_tp_degree(self):
        workers = tuple(
            WorkerPosition(worker_id=f"w{i}", dp_rank=0, tp_rank=i, pp_stage=0)
            for i in range(8)
        )
        group = TPGroup(dp_rank=0, pp_stage=0, workers=workers)
        executor = TPSyncExecutor(tp_group=group)
        self.assertEqual(executor.tp_degree, 8)

    def test_is_sync_point(self):
        workers = tuple(
            WorkerPosition(worker_id=f"w{i}", dp_rank=0, tp_rank=i, pp_stage=0)
            for i in range(2)
        )
        group = TPGroup(dp_rank=0, pp_stage=0, workers=workers)
        executor = TPSyncExecutor(tp_group=group)

        sync_points = [
            TPSyncPoint(
                param_name="layers.*.self_attn.o_proj.weight",
                layer_name="layers.*.self_attn.o_proj",
                shard_dim=1,
            )
        ]

        # Should match with wildcard
        self.assertTrue(
            executor.is_sync_point("layers.0.self_attn.o_proj", sync_points)
        )
        self.assertTrue(
            executor.is_sync_point("layers.5.self_attn.o_proj", sync_points)
        )
        # Should not match non-matching layers
        self.assertFalse(
            executor.is_sync_point("layers.0.self_attn.q_proj", sync_points)
        )


if __name__ == "__main__":
    absltest.main()

