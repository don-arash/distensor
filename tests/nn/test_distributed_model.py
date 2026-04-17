"""Tests for DistributedModel class."""

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.core.config import ParallelConfig
from distensor.core.exceptions import ConfigurationError, InvalidStateError, TraceabilityError
from distensor.nn import DistributedModel, LossResult, ShardingSpec, StageMapping
from distensor.nn.sharding import Replicate, Shard


class SimpleModel(nn.Module):
    """Simple test model."""

    def __init__(self) -> None:
        super().__init__()
        self.layer0 = nn.Linear(10, 20)
        self.layer1 = nn.Linear(20, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer0(x)
        x = torch.relu(x)
        return self.layer1(x)


class ThreeLayerModel(nn.Module):
    """Model with three layers for pipeline testing."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(100, 32)
        self.layer0 = nn.Linear(32, 32)
        self.layer1 = nn.Linear(32, 32)
        self.head = nn.Linear(32, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        x = self.layer0(x)
        x = torch.relu(x)
        x = self.layer1(x)
        x = torch.relu(x)
        return self.head(x)


class DistributedModelCreationTest(absltest.TestCase):
    """Tests for creating DistributedModel instances."""

    def test_create_basic(self) -> None:
        """Test basic creation with valid config."""
        model = SimpleModel()
        config = ParallelConfig(pipeline_parallel=2)
        mapping = StageMapping.from_dict(
            {
                0: ["layer0"],
                1: ["layer1"],
            }
        )
        dist_model = DistributedModel(model, config, mapping)
        self.assertEqual(dist_model.parallel_config, config)
        self.assertEqual(dist_model.stage_mapping, mapping)
        self.assertEqual(dist_model.partition_plan.num_stages, 2)

    def test_create_with_single_stage(self) -> None:
        """Test creation with single pipeline stage."""
        model = SimpleModel()
        config = ParallelConfig(pipeline_parallel=1)
        mapping = StageMapping.from_dict(
            {
                0: ["layer0", "layer1"],
            }
        )
        dist_model = DistributedModel(model, config, mapping)
        self.assertEqual(dist_model.partition_plan.num_stages, 1)

    def test_stage_count_mismatch_raises(self) -> None:
        """Test that stage count mismatch raises error."""
        model = SimpleModel()
        config = ParallelConfig(pipeline_parallel=4)
        mapping = StageMapping.from_dict(
            {
                0: ["layer0"],
                1: ["layer1"],
            }
        )
        with self.assertRaises(ConfigurationError) as cm:
            DistributedModel(model, config, mapping)
        self.assertIn("Stage count", str(cm.exception))

    def test_tp_without_spec_raises(self) -> None:
        """Test that TP > 1 without spec raises error."""
        model = SimpleModel()
        config = ParallelConfig(tensor_parallel=2, pipeline_parallel=2)
        mapping = StageMapping.from_dict(
            {
                0: ["layer0"],
                1: ["layer1"],
            }
        )
        with self.assertRaises(ConfigurationError) as cm:
            DistributedModel(model, config, mapping)
        self.assertIn("tensor_parallel_spec", str(cm.exception))

    def test_create_with_tp_spec(self) -> None:
        """Test creation with tensor parallel spec."""
        model = SimpleModel()
        config = ParallelConfig(tensor_parallel=2, pipeline_parallel=2)
        mapping = StageMapping.from_dict(
            {
                0: ["layer0"],
                1: ["layer1"],
            }
        )
        tp_spec = ShardingSpec(
            {
                "layer*.weight": Shard(dim=0),
                "layer*.bias": Replicate(),
            }
        )
        dist_model = DistributedModel(model, config, mapping, tp_spec)
        self.assertEqual(dist_model.tensor_parallel_spec, tp_spec)

    def test_meta_model_traceable_constructs_ok(self) -> None:
        """A traceable meta-device model passes validation at construction.

        torch.fx.symbolic_trace is a symbolic pass over forward() that does
        not execute the model; it works on meta because shape/dtype is all
        it needs. Meta models go through the same traceability check as
        materialized ones (ADR note: meta is precisely when tracing is
        most useful — validates structure without holding real weights).
        """
        with torch.device("meta"):
            model = SimpleModel()
        config = ParallelConfig(pipeline_parallel=2)
        mapping = StageMapping.from_dict({0: ["layer0"], 1: ["layer1"]})
        dist_model = DistributedModel(model, config, mapping)
        self.assertEqual(dist_model.partition_plan.num_stages, 2)

    def test_meta_model_untraceable_raises(self) -> None:
        """Meta models with FX-hostile control flow fail at construction.

        Previously the meta branch skipped trace_model entirely, so a
        structurally-broken meta model silently passed validation and
        only surfaced much later (on a worker, under load). Now it fails
        at __init__ like the non-meta path.
        """

        class UntraceableMetaModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layer0 = nn.Linear(10, 10)
                self.layer1 = nn.Linear(10, 10)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = self.layer0(x)
                # Data-dependent control flow: torch.fx cannot trace this.
                if x.sum() > 0:
                    return self.layer1(x)
                return -self.layer1(x)

        with torch.device("meta"):
            model = UntraceableMetaModel()
        config = ParallelConfig(pipeline_parallel=2)
        mapping = StageMapping.from_dict({0: ["layer0"], 1: ["layer1"]})
        with self.assertRaises(TraceabilityError):
            DistributedModel(model, config, mapping)


class DistributedModelPropertiesTest(absltest.TestCase):
    """Tests for DistributedModel properties."""

    def test_partition_plan(self) -> None:
        """Test partition_plan property."""
        model = SimpleModel()
        config = ParallelConfig(data_parallel=2, pipeline_parallel=2)
        mapping = StageMapping.from_dict(
            {
                0: ["layer0"],
                1: ["layer1"],
            }
        )
        dist_model = DistributedModel(model, config, mapping)
        plan = dist_model.partition_plan
        self.assertEqual(plan.num_stages, 2)
        self.assertEqual(plan.total_workers, 4)  # 2 DP * 2 PP
        self.assertEqual(plan.dp_replicas, 2)

    def test_parameters(self) -> None:
        """Test parameters() iterator."""
        model = SimpleModel()
        config = ParallelConfig(pipeline_parallel=2)
        mapping = StageMapping.from_dict(
            {
                0: ["layer0"],
                1: ["layer1"],
            }
        )
        dist_model = DistributedModel(model, config, mapping)
        params = list(dist_model.parameters())
        self.assertEqual(len(params), 4)  # 2 weights + 2 biases

    def test_named_parameters(self) -> None:
        """Test named_parameters() iterator."""
        model = SimpleModel()
        config = ParallelConfig(pipeline_parallel=2)
        mapping = StageMapping.from_dict(
            {
                0: ["layer0"],
                1: ["layer1"],
            }
        )
        dist_model = DistributedModel(model, config, mapping)
        named = dict(dist_model.named_parameters())
        self.assertIn("layer0.weight", named)
        self.assertIn("layer1.bias", named)


class DistributedModelExecutionTest(absltest.TestCase):
    """Tests for DistributedModel execution methods."""

    def test_forward_backward(self) -> None:
        """Test forward_backward execution."""
        model = SimpleModel()
        config = ParallelConfig(pipeline_parallel=2)
        mapping = StageMapping.from_dict(
            {
                0: ["layer0"],
                1: ["layer1"],
            }
        )
        dist_model = DistributedModel(model, config, mapping)

        batch = torch.randn(4, 10)
        labels = torch.randint(0, 10, (4,))
        result = dist_model.forward_backward(batch, labels)

        self.assertIsInstance(result, LossResult)
        self.assertEqual(result.step, 1)
        self.assertGreaterEqual(result.loss, 0)

    def test_forward_backward_no_labels(self) -> None:
        """Test forward_backward without labels."""
        model = SimpleModel()
        config = ParallelConfig(pipeline_parallel=2)
        mapping = StageMapping.from_dict(
            {
                0: ["layer0"],
                1: ["layer1"],
            }
        )
        dist_model = DistributedModel(model, config, mapping)

        batch = torch.randn(4, 10)
        result = dist_model.forward_backward(batch)

        self.assertEqual(result.loss, 0.0)

    def test_step_counter(self) -> None:
        """Test step counter increments."""
        model = SimpleModel()
        config = ParallelConfig(pipeline_parallel=2)
        mapping = StageMapping.from_dict(
            {
                0: ["layer0"],
                1: ["layer1"],
            }
        )
        dist_model = DistributedModel(model, config, mapping)

        batch = torch.randn(4, 10)
        r1 = dist_model.forward_backward(batch)
        r2 = dist_model.forward_backward(batch)
        r3 = dist_model.forward_backward(batch)

        self.assertEqual(r1.step, 1)
        self.assertEqual(r2.step, 2)
        self.assertEqual(r3.step, 3)

    def test_forward_backward_on_meta_raises(self) -> None:
        """Meta-device models cannot forward_backward and must fail loudly.

        Previously the meta path silently returned LossResult(loss=0.0, ...) so
        a user calling forward_backward on a meta model would see "training
        complete" with no progress and no error. Now it raises so the user
        materializes first (or loads real weights via workers).
        """
        with torch.device("meta"):
            model = SimpleModel()
        config = ParallelConfig(pipeline_parallel=2)
        mapping = StageMapping.from_dict({0: ["layer0"], 1: ["layer1"]})
        dist_model = DistributedModel(model, config, mapping)

        batch = torch.randn(4, 10)
        labels = torch.randint(0, 10, (4,))

        with self.assertRaises(InvalidStateError) as cm:
            dist_model.forward_backward(batch, labels)
        msg = str(cm.exception).lower()
        self.assertIn("meta", msg)
        self.assertIn("materialize", msg)


class DistributedModelStateManagementTest(absltest.TestCase):
    """Tests for state management methods."""

    def test_state_dict(self) -> None:
        """Test state_dict() method."""
        model = SimpleModel()
        config = ParallelConfig(pipeline_parallel=2)
        mapping = StageMapping.from_dict(
            {
                0: ["layer0"],
                1: ["layer1"],
            }
        )
        dist_model = DistributedModel(model, config, mapping)
        state = dist_model.state_dict()
        self.assertIn("layer0.weight", state)
        self.assertIn("layer1.bias", state)

    def test_load_state_dict(self) -> None:
        """Test load_state_dict() method."""
        model1 = SimpleModel()
        model2 = SimpleModel()
        config = ParallelConfig(pipeline_parallel=2)
        mapping = StageMapping.from_dict(
            {
                0: ["layer0"],
                1: ["layer1"],
            }
        )
        dist1 = DistributedModel(model1, config, mapping)
        dist2 = DistributedModel(model2, config, mapping)

        # Modify model1
        with torch.no_grad():
            model1.layer0.weight.fill_(1.0)

        # Load into model2
        dist2.load_state_dict(dist1.state_dict())

        self.assertTrue(torch.allclose(model2.layer0.weight, torch.ones_like(model2.layer0.weight)))

    def test_train_eval_mode(self) -> None:
        """Test train() and eval() mode switching."""
        model = SimpleModel()
        config = ParallelConfig(pipeline_parallel=2)
        mapping = StageMapping.from_dict(
            {
                0: ["layer0"],
                1: ["layer1"],
            }
        )
        dist_model = DistributedModel(model, config, mapping)

        dist_model.train()
        self.assertTrue(model.training)

        dist_model.eval()
        self.assertFalse(model.training)

        dist_model.train(True)
        self.assertTrue(model.training)

    def test_analyze(self) -> None:
        """Test analyze() method."""
        model = ThreeLayerModel()
        config = ParallelConfig(pipeline_parallel=2)
        mapping = StageMapping.from_dict(
            {
                0: ["embed", "layer0"],
                1: ["layer1", "head"],
            }
        )
        dist_model = DistributedModel(model, config, mapping)
        analysis = dist_model.analyze()
        self.assertGreater(analysis.balance_score, 0)
        self.assertIn(0, analysis.params_per_stage)


class DistributedModelReprTest(absltest.TestCase):
    """Tests for string representation."""

    def test_repr(self) -> None:
        """Test __repr__ method returns comm visualization."""
        model = SimpleModel()
        config = ParallelConfig(pipeline_parallel=2)
        mapping = StageMapping.from_dict(
            {
                0: ["layer0"],
                1: ["layer1"],
            }
        )
        dist_model = DistributedModel(model, config, mapping)
        repr_str = repr(dist_model)
        # __repr__ returns comm pattern visualization (ascii format)
        self.assertIn("Communication Pattern Preview", repr_str)
        self.assertIn("PP=2", repr_str)
        self.assertIn("layer0", repr_str)
        self.assertIn("layer1", repr_str)

    def test_str(self) -> None:
        """Test __str__ method returns standard repr."""
        model = SimpleModel()
        config = ParallelConfig(pipeline_parallel=2)
        mapping = StageMapping.from_dict(
            {
                0: ["layer0"],
                1: ["layer1"],
            }
        )
        dist_model = DistributedModel(model, config, mapping)
        str_repr = str(dist_model)
        self.assertIn("DistributedModel", str_repr)
        self.assertIn("SimpleModel", str_repr)
        self.assertIn("num_stages=2", str_repr)


if __name__ == "__main__":
    absltest.main()
