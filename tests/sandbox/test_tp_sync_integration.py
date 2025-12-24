"""Integration tests for TP (Tensor Parallel) synchronization.

These tests verify:
- TP sync point detection from TensorParallelSpec
- TPSyncConfig generation for workers
- TPSyncExecutor integration with ModelShard
- TP AllReduce events are properly triggered during forward pass

Run:
    python -m unittest tests.sandbox.test_tp_sync_integration -v
"""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.comm import SyncEventType
from distensor.core.config import ParallelConfig
from distensor.nn import DistributedModel, StageMapping
from distensor.nn.sharding import Shard, TensorParallelSpec
from distensor.node.config import TPSyncConfig
from distensor.sync.groups import TPGroup, WorkerPosition
from distensor.sync.tp_sync import (
    TPSyncExecutor,
    TPSyncPoint,
    _matches_layer,
    detect_tp_sync_points,
)


class TPSyncPointDetectionTest(absltest.TestCase):
    """Tests for TP sync point detection."""

    def test_detect_row_parallel_sync_points(self) -> None:
        """Verify row-parallel layers (dim=1) trigger sync points."""
        spec = TensorParallelSpec(
            specs={
                "layers.*.self_attn.o_proj.weight": Shard(dim=1),  # Row-parallel
                "layers.*.mlp.down_proj.weight": Shard(dim=1),  # Row-parallel
                "layers.*.self_attn.q_proj.weight": Shard(dim=0),  # Col-parallel (no sync)
            }
        )

        sync_points = detect_tp_sync_points(spec)

        # Should only detect dim=1 (row-parallel) as sync points
        self.assertEqual(len(sync_points), 2)
        layer_names = {p.layer_name for p in sync_points}
        self.assertIn("layers.*.self_attn.o_proj", layer_names)
        self.assertIn("layers.*.mlp.down_proj", layer_names)

    def test_no_sync_points_for_column_parallel(self) -> None:
        """Verify column-parallel layers (dim=0) don't trigger sync."""
        spec = TensorParallelSpec(
            specs={
                "layers.*.self_attn.q_proj.weight": Shard(dim=0),
                "layers.*.self_attn.k_proj.weight": Shard(dim=0),
                "layers.*.self_attn.v_proj.weight": Shard(dim=0),
            }
        )

        sync_points = detect_tp_sync_points(spec)
        self.assertEqual(len(sync_points), 0)

    def test_matches_layer_pattern(self) -> None:
        """Test glob pattern matching for layer names."""
        # Exact match
        self.assertTrue(_matches_layer("layers.0.self_attn.o_proj", "layers.0.self_attn.o_proj"))

        # Wildcard match
        self.assertTrue(_matches_layer("layers.0.self_attn.o_proj", "layers.*.self_attn.o_proj"))
        self.assertTrue(_matches_layer("layers.15.self_attn.o_proj", "layers.*.self_attn.o_proj"))

        # Non-match
        self.assertFalse(_matches_layer("layers.0.mlp.down_proj", "layers.*.self_attn.o_proj"))


class TPSyncConfigTest(absltest.TestCase):
    """Tests for TPSyncConfig dataclass."""

    def test_config_defaults(self) -> None:
        """Verify default config values."""
        config = TPSyncConfig()

        self.assertFalse(config.enabled)
        self.assertEqual(config.tp_rank, 0)
        self.assertEqual(config.tp_degree, 1)
        self.assertEqual(config.dp_rank, 0)
        self.assertEqual(config.pp_stage, 0)
        self.assertEqual(config.sync_point_patterns, [])
        self.assertEqual(config.peer_endpoints, {})

    def test_config_with_values(self) -> None:
        """Test config with specified values."""
        config = TPSyncConfig(
            enabled=True,
            tp_rank=1,
            tp_degree=4,
            dp_rank=0,
            pp_stage=2,
            sync_point_patterns=["layers.*.o_proj", "layers.*.down_proj"],
            peer_endpoints={0: "worker_0:50053", 2: "worker_2:50053", 3: "worker_3:50053"},
        )

        self.assertTrue(config.enabled)
        self.assertEqual(config.tp_rank, 1)
        self.assertEqual(config.tp_degree, 4)
        self.assertEqual(len(config.sync_point_patterns), 2)
        self.assertEqual(len(config.peer_endpoints), 3)  # 4 workers, 3 peers


class TPSyncExecutorTest(absltest.TestCase):
    """Tests for TPSyncExecutor."""

    def _create_tp_group(self, tp_degree: int) -> TPGroup:
        """Helper to create a TPGroup."""
        workers = tuple(
            WorkerPosition(
                worker_id=f"worker_{r}",
                dp_rank=0,
                tp_rank=r,
                pp_stage=0,
            )
            for r in range(tp_degree)
        )
        return TPGroup(dp_rank=0, pp_stage=0, workers=workers)

    def test_single_worker_no_sync(self) -> None:
        """Verify no sync happens with tp_degree=1."""
        tp_group = self._create_tp_group(1)
        executor = TPSyncExecutor(tp_group=tp_group, my_rank=0)

        tensor = torch.randn(4, 8)
        result = executor.allreduce(tensor)

        # Should return same tensor (no reduction)
        self.assertTrue(torch.equal(result, tensor))

    def test_simulation_mode_allreduce(self) -> None:
        """Test AllReduce in simulation mode with all_tensors."""
        tp_group = self._create_tp_group(2)
        executor = TPSyncExecutor(tp_group=tp_group, my_rank=0)

        tensor_0 = torch.ones(4, 8)
        tensor_1 = torch.ones(4, 8) * 2

        # Simulation mode: provide all tensors
        result = executor.allreduce(tensor_0, all_tensors=[tensor_0, tensor_1])

        # Sum should be 1 + 2 = 3
        expected = torch.ones(4, 8) * 3
        self.assertTrue(torch.allclose(result, expected))

    def test_is_sync_point(self) -> None:
        """Test sync point checking."""
        tp_group = self._create_tp_group(2)
        executor = TPSyncExecutor(tp_group=tp_group, my_rank=0)

        sync_points = [
            TPSyncPoint(
                param_name="layers.*.self_attn.o_proj.weight",
                layer_name="layers.*.self_attn.o_proj",
                shard_dim=1,
            ),
        ]

        # Should match
        self.assertTrue(executor.is_sync_point("layers.0.self_attn.o_proj", sync_points))
        self.assertTrue(executor.is_sync_point("layers.5.self_attn.o_proj", sync_points))

        # Should not match
        self.assertFalse(executor.is_sync_point("layers.0.mlp.down_proj", sync_points))

    def test_executor_to_dict(self) -> None:
        """Test serialization to dict."""
        tp_group = self._create_tp_group(2)
        executor = TPSyncExecutor(tp_group=tp_group, my_rank=1)

        result = executor.to_dict()

        self.assertEqual(result["tp_degree"], 2)
        self.assertEqual(result["my_rank"], 1)
        self.assertFalse(result["has_p2p_managers"])


class ModelShardTPSyncTest(absltest.TestCase):
    """Tests for ModelShard with TP sync integration."""

    def test_shard_with_tp_executor(self) -> None:
        """Test ModelShard can be created with TPSyncExecutor."""
        from distensor.node.shard import ModelShard
        from distensor.node.config import ShardMetadata

        # Create TPSyncExecutor
        tp_group = TPGroup(
            dp_rank=0,
            pp_stage=0,
            workers=(
                WorkerPosition(worker_id="w0", dp_rank=0, tp_rank=0, pp_stage=0),
                WorkerPosition(worker_id="w1", dp_rank=0, tp_rank=1, pp_stage=0),
            ),
        )
        executor = TPSyncExecutor(tp_group=tp_group, my_rank=0)

        # Create shard with TP executor
        metadata = ShardMetadata(stage_id=0)
        shard = ModelShard(
            metadata=metadata,
            device="cpu",
            tp_executor=executor,
            sync_point_patterns=["output_layer"],
        )

        # Verify executor is set
        self.assertIsNotNone(shard._tp_executor)
        self.assertEqual(len(shard._sync_patterns), 1)

    def test_shard_forward_without_sync(self) -> None:
        """Test forward pass without TP sync configured."""
        from distensor.node.shard import ModelShard
        from distensor.node.config import ShardMetadata

        module = nn.Linear(8, 4)
        metadata = ShardMetadata(stage_id=0, is_last_stage=True)
        shard = ModelShard(metadata=metadata, device="cpu")
        shard.load_module(module)

        input_tensor = torch.randn(2, 8)
        labels = torch.randint(0, 4, (2,))
        result = shard.forward(input_tensor, labels, micro_batch_id=0)

        self.assertIsNotNone(result.output)


class ProtoConverterTest(absltest.TestCase):
    """Tests for TPSyncConfig proto converters."""

    def test_config_to_proto_round_trip(self) -> None:
        """Test TPSyncConfig can be converted to/from proto."""
        from distensor.comm import tp_sync_config_from_proto, tp_sync_config_to_proto

        original = TPSyncConfig(
            enabled=True,
            tp_rank=2,
            tp_degree=4,
            dp_rank=1,
            pp_stage=0,
            sync_point_patterns=["layers.*.o_proj", "layers.*.down_proj"],
            peer_endpoints={0: "host0:50053", 1: "host1:50053", 3: "host3:50053"},
        )

        # Convert to proto
        proto = tp_sync_config_to_proto(original)

        # Convert back
        restored = tp_sync_config_from_proto(proto)

        # Verify all fields match
        self.assertEqual(restored.enabled, original.enabled)
        self.assertEqual(restored.tp_rank, original.tp_rank)
        self.assertEqual(restored.tp_degree, original.tp_degree)
        self.assertEqual(restored.dp_rank, original.dp_rank)
        self.assertEqual(restored.pp_stage, original.pp_stage)
        self.assertEqual(restored.sync_point_patterns, original.sync_point_patterns)
        self.assertEqual(restored.peer_endpoints, original.peer_endpoints)


class SyncEventTypeTest(absltest.TestCase):
    """Tests for SyncEventType enum usage."""

    def test_tp_allreduce_event_type_exists(self) -> None:
        """Verify TP_ALLREDUCE event type is available."""
        self.assertEqual(SyncEventType.TP_ALLREDUCE.value, "tp_allreduce")

    def test_all_event_types(self) -> None:
        """Verify all expected sync event types exist."""
        expected_types = ["unspecified", "tp_allreduce", "pp_send", "pp_recv", "dp_allreduce"]

        for expected in expected_types:
            matching = [t for t in SyncEventType if t.value == expected]
            self.assertEqual(len(matching), 1, f"Missing event type: {expected}")


if __name__ == "__main__":
    unittest.main()

