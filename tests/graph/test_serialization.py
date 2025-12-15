"""Tests for graph.serialization module."""

from absl.testing import absltest

from distensor.graph.serialization import (
    partition_plan_from_proto,
    partition_plan_to_proto,
    stage_definition_from_proto,
    stage_definition_to_proto,
    stage_mapping_from_proto,
    stage_mapping_to_proto,
    tensor_parallel_spec_from_proto,
    tensor_parallel_spec_to_proto,
    tensor_shard_spec_from_proto,
    tensor_shard_spec_to_proto,
    worker_assignment_from_proto,
    worker_assignment_to_proto,
)
from distensor.graph.types import (
    GatherMode,
    PartitionPlan,
    ShardDimension,
    StageDefinition,
    StageMapping,
    TensorParallelSpec,
    TensorShardSpec,
    WorkerAssignment,
)


class StageDefinitionSerializationTest(absltest.TestCase):
    def test_roundtrip(self) -> None:
        original = StageDefinition(
            stage_id=0,
            layer_names=("layer1", "layer2"),
            start_layer=0,
            end_layer=2,
            estimated_compute_fraction=0.5,
        )

        proto = stage_definition_to_proto(original)
        restored = stage_definition_from_proto(proto)

        self.assertEqual(restored.stage_id, original.stage_id)
        self.assertEqual(restored.layer_names, original.layer_names)
        self.assertEqual(restored.start_layer, original.start_layer)
        self.assertEqual(restored.end_layer, original.end_layer)
        self.assertAlmostEqual(
            restored.estimated_compute_fraction,
            original.estimated_compute_fraction,
            places=5,
        )


class StageMappingSerializationTest(absltest.TestCase):
    def test_roundtrip(self) -> None:
        original = StageMapping(
            stages=(
                StageDefinition(stage_id=0, layer_names=("layer1",)),
                StageDefinition(stage_id=1, layer_names=("layer2", "layer3")),
            )
        )

        proto = stage_mapping_to_proto(original)
        restored = stage_mapping_from_proto(proto)

        self.assertEqual(len(restored.stages), len(original.stages))
        self.assertEqual(restored.stages[0].stage_id, 0)
        self.assertEqual(restored.stages[1].stage_id, 1)

    def test_empty_mapping(self) -> None:
        original = StageMapping(stages=())

        proto = stage_mapping_to_proto(original)
        restored = stage_mapping_from_proto(proto)

        self.assertEqual(len(restored.stages), 0)


class TensorShardSpecSerializationTest(absltest.TestCase):
    def test_roundtrip(self) -> None:
        original = TensorShardSpec(
            layer_name="attention.q_proj",
            param_name="weight",
            shard_dim=ShardDimension.COLUMN,
            num_shards=4,
            gather_mode=GatherMode.ALL_GATHER,
        )

        proto = tensor_shard_spec_to_proto(original)
        restored = tensor_shard_spec_from_proto(proto)

        self.assertEqual(restored.layer_name, original.layer_name)
        self.assertEqual(restored.param_name, original.param_name)
        self.assertEqual(restored.shard_dim, original.shard_dim)
        self.assertEqual(restored.num_shards, original.num_shards)
        self.assertEqual(restored.gather_mode, original.gather_mode)

    def test_all_shard_dimensions(self) -> None:
        for shard_dim in ShardDimension:
            original = TensorShardSpec(
                layer_name="test",
                param_name="weight",
                shard_dim=shard_dim,
                num_shards=2,
            )

            proto = tensor_shard_spec_to_proto(original)
            restored = tensor_shard_spec_from_proto(proto)

            self.assertEqual(restored.shard_dim, shard_dim)

    def test_all_gather_modes(self) -> None:
        for gather_mode in GatherMode:
            original = TensorShardSpec(
                layer_name="test",
                param_name="weight",
                shard_dim=ShardDimension.ROW,
                num_shards=2,
                gather_mode=gather_mode,
            )

            proto = tensor_shard_spec_to_proto(original)
            restored = tensor_shard_spec_from_proto(proto)

            self.assertEqual(restored.gather_mode, gather_mode)


class TensorParallelSpecSerializationTest(absltest.TestCase):
    def test_roundtrip(self) -> None:
        original = TensorParallelSpec(
            shard_specs=(
                TensorShardSpec(
                    layer_name="layer1",
                    param_name="weight",
                    shard_dim=ShardDimension.ROW,
                    num_shards=2,
                ),
                TensorShardSpec(
                    layer_name="layer2",
                    param_name="weight",
                    shard_dim=ShardDimension.COLUMN,
                    num_shards=4,
                ),
            )
        )

        proto = tensor_parallel_spec_to_proto(original)
        restored = tensor_parallel_spec_from_proto(proto)

        self.assertEqual(len(restored.shard_specs), len(original.shard_specs))


class WorkerAssignmentSerializationTest(absltest.TestCase):
    def test_roundtrip(self) -> None:
        original = WorkerAssignment(
            stage_id=0,
            worker_ids=("worker-1", "worker-2"),
            dp_rank=0,
            tp_rank=1,
        )

        proto = worker_assignment_to_proto(original)
        restored = worker_assignment_from_proto(proto)

        self.assertEqual(restored.stage_id, original.stage_id)
        self.assertEqual(restored.worker_ids, original.worker_ids)
        self.assertEqual(restored.dp_rank, original.dp_rank)
        self.assertEqual(restored.tp_rank, original.tp_rank)


class PartitionPlanSerializationTest(absltest.TestCase):
    def test_roundtrip(self) -> None:
        original = PartitionPlan(
            job_id="job-123",
            stages=(
                StageDefinition(stage_id=0, layer_names=("layer1",)),
                StageDefinition(stage_id=1, layer_names=("layer2",)),
            ),
            tensor_specs=(
                TensorShardSpec(
                    layer_name="layer1",
                    param_name="weight",
                    shard_dim=ShardDimension.ROW,
                    num_shards=2,
                ),
            ),
            worker_assignments=(
                WorkerAssignment(stage_id=0, worker_ids=("w1",)),
                WorkerAssignment(stage_id=1, worker_ids=("w2",)),
            ),
            graph_dot="digraph G { A -> B }",
            stage_compute={0: 0.5, 1: 0.5},
            stage_memory={0: 1000000, 1: 2000000},
        )

        proto = partition_plan_to_proto(original)
        restored = partition_plan_from_proto(proto)

        self.assertEqual(restored.job_id, original.job_id)
        self.assertEqual(len(restored.stages), len(original.stages))
        self.assertEqual(len(restored.tensor_specs), len(original.tensor_specs))
        self.assertEqual(len(restored.worker_assignments), len(original.worker_assignments))
        self.assertEqual(restored.graph_dot, original.graph_dot)
        self.assertEqual(restored.stage_compute, original.stage_compute)
        self.assertEqual(restored.stage_memory, original.stage_memory)

    def test_empty_plan(self) -> None:
        original = PartitionPlan()

        proto = partition_plan_to_proto(original)
        restored = partition_plan_from_proto(proto)

        self.assertEqual(restored.job_id, "")
        self.assertEqual(len(restored.stages), 0)


if __name__ == "__main__":
    absltest.main()

