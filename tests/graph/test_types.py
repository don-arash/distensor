"""Tests for graph.types module."""

import json

from absl.testing import absltest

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


class StageDefinitionTest(absltest.TestCase):
    def test_creation(self) -> None:
        stage = StageDefinition(
            stage_id=0,
            layer_names=("layer1", "layer2"),
            start_layer=0,
            end_layer=2,
            estimated_compute_fraction=0.5,
        )

        self.assertEqual(stage.stage_id, 0)
        self.assertEqual(stage.layer_names, ("layer1", "layer2"))
        self.assertEqual(stage.start_layer, 0)
        self.assertEqual(stage.end_layer, 2)
        self.assertAlmostEqual(stage.estimated_compute_fraction, 0.5)

    def test_to_dict(self) -> None:
        stage = StageDefinition(
            stage_id=1,
            layer_names=("fc1", "fc2"),
        )

        d = stage.to_dict()
        self.assertEqual(d["stage_id"], 1)
        self.assertEqual(d["layer_names"], ["fc1", "fc2"])

    def test_json_serializable(self) -> None:
        stage = StageDefinition(stage_id=0, layer_names=("layer1",))
        json_str = json.dumps(stage.to_dict())
        self.assertIsInstance(json_str, str)

    def test_frozen(self) -> None:
        stage = StageDefinition(stage_id=0)
        with self.assertRaises(AttributeError):
            stage.stage_id = 1  # type: ignore[misc]


class StageMappingTest(absltest.TestCase):
    def test_creation(self) -> None:
        mapping = StageMapping(
            stages=(
                StageDefinition(stage_id=0, layer_names=("layer1",)),
                StageDefinition(stage_id=1, layer_names=("layer2",)),
            )
        )

        self.assertEqual(mapping.num_stages, 2)

    def test_get_stage_for_module(self) -> None:
        mapping = StageMapping(
            stages=(
                StageDefinition(stage_id=0, layer_names=("layer1", "layer2")),
                StageDefinition(stage_id=1, layer_names=("layer3",)),
            )
        )

        self.assertEqual(mapping.get_stage_for_module("layer1"), 0)
        self.assertEqual(mapping.get_stage_for_module("layer3"), 1)
        self.assertIsNone(mapping.get_stage_for_module("nonexistent"))

    def test_to_dict(self) -> None:
        mapping = StageMapping(
            stages=(StageDefinition(stage_id=0, layer_names=("layer1",)),)
        )

        d = mapping.to_dict()
        self.assertEqual(len(d["stages"]), 1)

    def test_empty_mapping(self) -> None:
        mapping = StageMapping()
        self.assertEqual(mapping.num_stages, 0)


class TensorShardSpecTest(absltest.TestCase):
    def test_creation(self) -> None:
        spec = TensorShardSpec(
            layer_name="attention.q_proj",
            param_name="weight",
            shard_dim=ShardDimension.COLUMN,
            num_shards=4,
            gather_mode=GatherMode.ALL_GATHER,
        )

        self.assertEqual(spec.layer_name, "attention.q_proj")
        self.assertEqual(spec.shard_dim, ShardDimension.COLUMN)
        self.assertEqual(spec.num_shards, 4)

    def test_defaults(self) -> None:
        spec = TensorShardSpec(layer_name="test")

        self.assertEqual(spec.param_name, "weight")
        self.assertEqual(spec.shard_dim, ShardDimension.UNSPECIFIED)
        self.assertEqual(spec.num_shards, 1)
        self.assertEqual(spec.gather_mode, GatherMode.UNSPECIFIED)

    def test_to_dict(self) -> None:
        spec = TensorShardSpec(
            layer_name="test",
            shard_dim=ShardDimension.ROW,
            gather_mode=GatherMode.ALL_REDUCE,
        )

        d = spec.to_dict()
        self.assertEqual(d["shard_dim"], "row")
        self.assertEqual(d["gather_mode"], "all_reduce")


class TensorParallelSpecTest(absltest.TestCase):
    def test_creation(self) -> None:
        spec = TensorParallelSpec(
            shard_specs=(
                TensorShardSpec(layer_name="layer1"),
                TensorShardSpec(layer_name="layer2"),
            )
        )

        self.assertEqual(len(spec.shard_specs), 2)

    def test_to_dict(self) -> None:
        spec = TensorParallelSpec(
            shard_specs=(TensorShardSpec(layer_name="test"),)
        )

        d = spec.to_dict()
        self.assertEqual(len(d["shard_specs"]), 1)


class WorkerAssignmentTest(absltest.TestCase):
    def test_creation(self) -> None:
        assignment = WorkerAssignment(
            stage_id=0,
            worker_ids=("worker-1", "worker-2"),
            dp_rank=0,
            tp_rank=1,
        )

        self.assertEqual(assignment.stage_id, 0)
        self.assertEqual(len(assignment.worker_ids), 2)

    def test_defaults(self) -> None:
        assignment = WorkerAssignment(stage_id=0)

        self.assertEqual(assignment.worker_ids, ())
        self.assertEqual(assignment.dp_rank, 0)
        self.assertEqual(assignment.tp_rank, 0)

    def test_to_dict(self) -> None:
        assignment = WorkerAssignment(
            stage_id=1,
            worker_ids=("w1", "w2"),
        )

        d = assignment.to_dict()
        self.assertEqual(d["stage_id"], 1)
        self.assertEqual(d["worker_ids"], ["w1", "w2"])


class PartitionPlanTest(absltest.TestCase):
    def test_creation(self) -> None:
        plan = PartitionPlan(
            job_id="job-123",
            stages=(StageDefinition(stage_id=0, layer_names=("layer1",)),),
            tensor_specs=(TensorShardSpec(layer_name="layer1"),),
            worker_assignments=(WorkerAssignment(stage_id=0),),
        )

        self.assertEqual(plan.job_id, "job-123")
        self.assertEqual(plan.num_stages, 1)

    def test_defaults(self) -> None:
        plan = PartitionPlan()

        self.assertEqual(plan.job_id, "")
        self.assertEqual(plan.num_stages, 0)
        self.assertEqual(plan.graph_dot, "")

    def test_to_dict(self) -> None:
        plan = PartitionPlan(
            job_id="test-job",
            stage_compute={0: 0.5, 1: 0.5},
            stage_memory={0: 1000, 1: 2000},
        )

        d = plan.to_dict()
        self.assertEqual(d["job_id"], "test-job")
        self.assertEqual(d["stage_compute"]["0"], 0.5)
        self.assertEqual(d["stage_memory"]["1"], 2000)

    def test_json_serializable(self) -> None:
        plan = PartitionPlan(
            job_id="test",
            stages=(StageDefinition(stage_id=0),),
            stage_compute={0: 1.0},
            stage_memory={0: 1000},
        )

        json_str = json.dumps(plan.to_dict())
        self.assertIsInstance(json_str, str)


class EnumTest(absltest.TestCase):
    def test_shard_dimension_values(self) -> None:
        self.assertEqual(ShardDimension.UNSPECIFIED.value, "unspecified")
        self.assertEqual(ShardDimension.ROW.value, "row")
        self.assertEqual(ShardDimension.COLUMN.value, "column")
        self.assertEqual(ShardDimension.NONE.value, "none")

    def test_gather_mode_values(self) -> None:
        self.assertEqual(GatherMode.UNSPECIFIED.value, "unspecified")
        self.assertEqual(GatherMode.ALL_GATHER.value, "all_gather")
        self.assertEqual(GatherMode.REDUCE_SCATTER.value, "reduce_scatter")
        self.assertEqual(GatherMode.ALL_REDUCE.value, "all_reduce")


if __name__ == "__main__":
    absltest.main()

