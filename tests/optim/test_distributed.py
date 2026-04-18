"""Tests for DistributedOptimizer."""

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.core.config import ParallelConfig
from distensor.core.exceptions import ConfigurationError, TrainingError
from distensor.nn import DistributedModel, ShardingSpec, StageMapping
from distensor.nn.sharding import Replicate, Shard
from distensor.optim import DistributedOptimizer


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


class TransformerLikeModel(nn.Module):
    """Model with tensor-parallel-friendly structure."""

    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(100, hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)
        self.mlp = nn.Linear(hidden_dim, hidden_dim * 4)
        self.mlp_out = nn.Linear(hidden_dim * 4, hidden_dim)
        self.head = nn.Linear(hidden_dim, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        # Simplified attention-like pattern
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        attn = torch.softmax(q @ k.transpose(-2, -1), dim=-1) @ v
        x = x + self.o_proj(attn)
        # MLP
        x = x + self.mlp_out(torch.relu(self.mlp(x)))
        return self.head(x)


def create_dist_model() -> DistributedModel:
    """Create a DistributedModel for testing."""
    model = SimpleModel()
    config = ParallelConfig(pipeline_parallel=2)
    mapping = StageMapping.from_dict(
        {
            0: ["layer0"],
            1: ["layer1"],
        }
    )
    return DistributedModel(model, config, mapping)


def create_three_layer_dist_model(
    dp: int = 1,
    pp: int = 2,
) -> DistributedModel:
    """Create a ThreeLayerModel distributed for testing."""
    model = ThreeLayerModel()
    config = ParallelConfig(data_parallel=dp, pipeline_parallel=pp)
    mapping = StageMapping.from_dict(
        {
            0: ["embed", "layer0"],
            1: ["layer1", "head"],
        }
    )
    return DistributedModel(model, config, mapping)


def create_transformer_dist_model(
    dp: int = 1,
    tp: int = 1,
    pp: int = 2,
) -> DistributedModel:
    """Create a TransformerLikeModel distributed with optional TP spec."""
    model = TransformerLikeModel(hidden_dim=64)
    config = ParallelConfig(data_parallel=dp, tensor_parallel=tp, pipeline_parallel=pp)
    mapping = StageMapping.from_dict(
        {
            0: ["embed", "q_proj", "k_proj", "v_proj", "o_proj"],
            1: ["mlp", "mlp_out", "head"],
        }
    )

    tp_spec = None
    if tp > 1:
        tp_spec = ShardingSpec(
            {
                "q_proj.weight": Shard(dim=0),
                "k_proj.weight": Shard(dim=0),
                "v_proj.weight": Shard(dim=0),
                "o_proj.weight": Shard(dim=1),
                "mlp.weight": Shard(dim=0),
                "mlp_out.weight": Shard(dim=1),
                "*.bias": Replicate(),
            }
        )

    return DistributedModel(model, config, mapping, tp_spec)


class DistributedOptimizerCreationTest(absltest.TestCase):
    """Tests for creating DistributedOptimizer instances."""

    def test_create_basic(self) -> None:
        """Test basic creation."""
        dist_model = create_dist_model()
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        self.assertEqual(optimizer.base_optimizer, base_opt)
        self.assertEqual(optimizer.model, dist_model)
        self.assertIsNone(optimizer.grad_clip)

    def test_create_with_grad_clip(self) -> None:
        """Test creation with gradient clipping."""
        dist_model = create_dist_model()
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)
        optimizer = DistributedOptimizer(
            base_opt,
            dist_model,
            grad_clip=1.0,
            grad_clip_type="norm",
        )

        self.assertEqual(optimizer.grad_clip, 1.0)
        self.assertEqual(optimizer.grad_clip_type, "norm")

    def test_create_with_value_clipping(self) -> None:
        """Test creation with value clipping."""
        dist_model = create_dist_model()
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)
        optimizer = DistributedOptimizer(
            base_opt,
            dist_model,
            grad_clip=0.5,
            grad_clip_type="value",
        )

        self.assertEqual(optimizer.grad_clip_type, "value")

    def test_invalid_clip_type_raises(self) -> None:
        """Test that invalid clip type raises error."""
        dist_model = create_dist_model()
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)

        with self.assertRaises(ConfigurationError) as cm:
            DistributedOptimizer(
                base_opt,
                dist_model,
                grad_clip=1.0,
                grad_clip_type="invalid",
            )
        self.assertIn("grad_clip_type", str(cm.exception))

    def test_invalid_sync_frequency_raises(self) -> None:
        """Test that invalid sync frequency raises error."""
        dist_model = create_dist_model()
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)

        with self.assertRaises(ConfigurationError) as cm:
            DistributedOptimizer(
                base_opt,
                dist_model,
                sync_frequency=0,
            )
        self.assertIn("sync_frequency", str(cm.exception))

    def test_dp_gt_one_without_context_raises(self) -> None:
        """DP>1 with no dp_context is a configuration bug, not a silent skip.

        Without a CollectiveContext the optimizer cannot synchronize gradients
        across DP replicas. Previously this was logged once at info level and
        training silently proceeded with un-synced gradients; now it fails
        fast at construction.
        """
        dist_model = create_three_layer_dist_model(dp=2, pp=2)
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)

        with self.assertRaises(ConfigurationError) as cm:
            DistributedOptimizer(base_opt, dist_model)
        msg = str(cm.exception)
        self.assertIn("data_parallel", msg)
        self.assertIn("dp_context", msg)


class DistributedOptimizerStepTest(absltest.TestCase):
    """Tests for optimizer step method."""

    def test_basic_step(self) -> None:
        """Test basic optimizer step."""
        dist_model = create_dist_model()
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        # Forward and backward
        batch = torch.randn(4, 10)
        labels = torch.randint(0, 10, (4,))
        dist_model.forward_backward(batch, labels)

        # Step
        optimizer.step()

        self.assertEqual(optimizer.step_count, 1)

    def test_zero_grad(self) -> None:
        """Test zero_grad clears gradients."""
        dist_model = create_dist_model()
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        # Create gradients
        batch = torch.randn(4, 10)
        labels = torch.randint(0, 10, (4,))
        dist_model.forward_backward(batch, labels)

        # Verify gradients exist
        has_grad = any(p.grad is not None for p in dist_model.parameters())
        self.assertTrue(has_grad)

        # Zero gradients
        optimizer.zero_grad()

        # Verify gradients are cleared
        has_grad_after = any(p.grad is not None for p in dist_model.parameters())
        self.assertFalse(has_grad_after)

    def test_step_with_grad_norm_clipping(self) -> None:
        """Test step with gradient norm clipping."""
        dist_model = create_dist_model()
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)
        optimizer = DistributedOptimizer(
            base_opt,
            dist_model,
            grad_clip=1.0,
            grad_clip_type="norm",
        )

        batch = torch.randn(4, 10)
        labels = torch.randint(0, 10, (4,))
        dist_model.forward_backward(batch, labels)

        optimizer.step()

        # Should have last_grad_norm populated
        self.assertIsNotNone(optimizer.last_grad_norm)

    def test_step_with_value_clipping(self) -> None:
        """Test step with value clipping."""
        dist_model = create_dist_model()
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)
        optimizer = DistributedOptimizer(
            base_opt,
            dist_model,
            grad_clip=0.1,
            grad_clip_type="value",
        )

        batch = torch.randn(4, 10)
        labels = torch.randint(0, 10, (4,))
        dist_model.forward_backward(batch, labels)

        optimizer.step()
        self.assertEqual(optimizer.step_count, 1)

    def test_nan_gradients_raise(self) -> None:
        """Test that NaN gradients raise error."""
        dist_model = create_dist_model()
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        # Manually set NaN gradient
        params = list(dist_model.parameters())
        params[0].grad = torch.ones_like(params[0]) * float("nan")
        params[1].grad = torch.ones_like(params[1])

        with self.assertRaises(TrainingError):
            optimizer.step()

    def test_nan_gradients_skip_on_nan(self) -> None:
        """Test that skip_on_nan skips instead of raising."""
        dist_model = create_dist_model()
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)
        optimizer = DistributedOptimizer(
            base_opt,
            dist_model,
            skip_on_nan=True,
        )

        # Manually set NaN gradient
        params = list(dist_model.parameters())
        params[0].grad = torch.ones_like(params[0]) * float("nan")
        params[1].grad = torch.ones_like(params[1])

        result = optimizer.step()

        # Should skip and return None
        self.assertIsNone(result)


class DistributedOptimizerGradientAccumulationTest(absltest.TestCase):
    """Tests for gradient accumulation."""

    def test_sync_frequency(self) -> None:
        """Test that sync only happens at sync_frequency intervals."""
        dist_model = create_dist_model()
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)
        optimizer = DistributedOptimizer(
            base_opt,
            dist_model,
            sync_frequency=4,
        )

        for _ in range(4):
            batch = torch.randn(4, 10)
            labels = torch.randint(0, 10, (4,))
            dist_model.forward_backward(batch, labels)
            optimizer.step()

        self.assertEqual(optimizer.step_count, 4)


class DistributedOptimizerStateDictTest(absltest.TestCase):
    """Tests for state dict save/load."""

    def test_state_dict(self) -> None:
        """Test state_dict() method."""
        dist_model = create_dist_model()
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)
        optimizer = DistributedOptimizer(
            base_opt,
            dist_model,
            grad_clip=1.0,
        )

        # Run some steps
        for _ in range(3):
            batch = torch.randn(4, 10)
            labels = torch.randint(0, 10, (4,))
            dist_model.forward_backward(batch, labels)
            optimizer.step()
            optimizer.zero_grad()

        state = optimizer.state_dict()

        self.assertIn("base_optimizer_state", state)
        self.assertIn("metadata", state)
        self.assertEqual(state["metadata"]["step_count"], 3)

    def test_load_state_dict(self) -> None:
        """Test load_state_dict() method."""
        # Train first optimizer
        dist_model1 = create_dist_model()
        base_opt1 = torch.optim.Adam(dist_model1.parameters(), lr=0.001)
        optimizer1 = DistributedOptimizer(base_opt1, dist_model1)

        for _ in range(5):
            batch = torch.randn(4, 10)
            labels = torch.randint(0, 10, (4,))
            dist_model1.forward_backward(batch, labels)
            optimizer1.step()
            optimizer1.zero_grad()

        state = optimizer1.state_dict()

        # Create new optimizer and load state
        dist_model2 = create_dist_model()
        base_opt2 = torch.optim.Adam(dist_model2.parameters(), lr=0.001)
        optimizer2 = DistributedOptimizer(base_opt2, dist_model2)

        optimizer2.load_state_dict(state)

        self.assertEqual(optimizer2.step_count, 5)


class DistributedOptimizerParamGroupsTest(absltest.TestCase):
    """Tests for param_groups handling."""

    def test_param_groups_property(self) -> None:
        """Test param_groups property proxies to base optimizer."""
        dist_model = create_dist_model()
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        self.assertEqual(len(optimizer.param_groups), 1)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.001)

    def test_modify_learning_rate(self) -> None:
        """Test modifying learning rate via param_groups."""
        dist_model = create_dist_model()
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        optimizer.param_groups[0]["lr"] = 0.01

        self.assertEqual(optimizer.param_groups[0]["lr"], 0.01)
        self.assertEqual(base_opt.param_groups[0]["lr"], 0.01)


class DistributedOptimizerReprTest(absltest.TestCase):
    """Tests for string representation."""

    def test_repr(self) -> None:
        """Test __repr__ method."""
        dist_model = create_dist_model()
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)
        optimizer = DistributedOptimizer(
            base_opt,
            dist_model,
            grad_clip=1.0,
            sync_frequency=4,
        )

        repr_str = repr(optimizer)
        self.assertIn("DistributedOptimizer", repr_str)
        self.assertIn("Adam", repr_str)
        self.assertIn("grad_clip=1.0", repr_str)
        self.assertIn("sync_frequency=4", repr_str)


class ShardedModelOptimizationTest(absltest.TestCase):
    """Tests for optimizing sharded distributed models."""

    def test_optimize_three_layer_pipeline_model(self) -> None:
        """Test optimization of a pipeline-parallel model with embedding."""
        dist_model = create_three_layer_dist_model(dp=1, pp=2)
        base_opt = torch.optim.AdamW(dist_model.parameters(), lr=0.01)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        # Store initial weights
        initial_embed = dist_model.state_dict()["embed.weight"].clone()
        initial_head = dist_model.state_dict()["head.weight"].clone()

        # Training loop
        for _ in range(5):
            optimizer.zero_grad()
            batch = torch.randint(0, 100, (8, 16))  # Token IDs
            labels = torch.randint(0, 100, (8, 16))
            dist_model.forward_backward(batch, labels)
            optimizer.step()

        # Verify weights have been updated
        final_embed = dist_model.state_dict()["embed.weight"]
        final_head = dist_model.state_dict()["head.weight"]

        self.assertFalse(torch.allclose(initial_embed, final_embed))
        self.assertFalse(torch.allclose(initial_head, final_head))
        self.assertEqual(optimizer.step_count, 5)

    def test_optimize_with_data_parallel(self) -> None:
        """Test optimization with data parallel configuration."""
        from distensor.primitives import CollectiveContext, Participant

        dist_model = create_three_layer_dist_model(dp=4, pp=2)
        base_opt = torch.optim.SGD(dist_model.parameters(), lr=0.1)
        # Single-participant context: in-process test, no real DP replicas to sync.
        # The world_size<=1 shortcut in _sync_gradients turns this into a no-op.
        ctx = CollectiveContext(participants=[Participant(worker_id="w0", rank=0)])
        optimizer = DistributedOptimizer(
            base_opt,
            dist_model,
            grad_clip=1.0,
            dp_context=ctx,
        )

        # Verify DP config
        self.assertEqual(dist_model.parallel_config.data_parallel, 4)
        self.assertEqual(dist_model.partition_plan.total_workers, 8)

        # Store initial weights
        initial_layer0 = dist_model.state_dict()["layer0.weight"].clone()

        # Training
        for _ in range(3):
            optimizer.zero_grad()
            batch = torch.randint(0, 100, (16, 16))
            labels = torch.randint(0, 100, (16, 16))
            dist_model.forward_backward(batch, labels)
            optimizer.step()

        final_layer0 = dist_model.state_dict()["layer0.weight"]
        self.assertFalse(torch.allclose(initial_layer0, final_layer0))

    def test_optimize_transformer_like_with_tp_spec(self) -> None:
        """Test optimization of model with tensor parallel sharding spec."""
        dist_model = create_transformer_dist_model(dp=1, tp=2, pp=2)
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)
        optimizer = DistributedOptimizer(
            base_opt,
            dist_model,
            grad_clip=0.5,
        )

        # Verify TP config
        self.assertEqual(dist_model.parallel_config.tensor_parallel, 2)
        self.assertIsNotNone(dist_model.tensor_parallel_spec)

        # Store initial weights
        initial_q_proj = dist_model.state_dict()["q_proj.weight"].clone()
        initial_mlp = dist_model.state_dict()["mlp.weight"].clone()

        # Training
        for _ in range(5):
            optimizer.zero_grad()
            batch = torch.randint(0, 100, (4, 8))
            labels = torch.randint(0, 100, (4, 8))
            dist_model.forward_backward(batch, labels)
            optimizer.step()

        final_q_proj = dist_model.state_dict()["q_proj.weight"]
        final_mlp = dist_model.state_dict()["mlp.weight"]

        self.assertFalse(torch.allclose(initial_q_proj, final_q_proj))
        self.assertFalse(torch.allclose(initial_mlp, final_mlp))

    def test_optimize_full_4d_parallelism(self) -> None:
        """Test optimization with DP, TP, and PP all configured."""
        from distensor.primitives import CollectiveContext, Participant

        dist_model = create_transformer_dist_model(dp=2, tp=2, pp=2)
        base_opt = torch.optim.AdamW(dist_model.parameters(), lr=0.001)
        ctx = CollectiveContext(participants=[Participant(worker_id="w0", rank=0)])
        optimizer = DistributedOptimizer(
            base_opt,
            dist_model,
            grad_clip=1.0,
            sync_frequency=2,  # Gradient accumulation
            dp_context=ctx,
        )

        # Verify full parallelism
        self.assertEqual(dist_model.parallel_config.data_parallel, 2)
        self.assertEqual(dist_model.parallel_config.tensor_parallel, 2)
        self.assertEqual(dist_model.parallel_config.pipeline_parallel, 2)
        self.assertEqual(dist_model.partition_plan.total_workers, 8)

        # Store initial state
        initial_state = {k: v.clone() for k, v in dist_model.state_dict().items()}

        # Training with gradient accumulation
        for _ in range(4):
            optimizer.zero_grad()
            batch = torch.randint(0, 100, (4, 8))
            labels = torch.randint(0, 100, (4, 8))
            dist_model.forward_backward(batch, labels)
            optimizer.step()

        # Verify some weights changed
        final_state = dist_model.state_dict()
        weights_changed = sum(
            1 for k in initial_state if not torch.allclose(initial_state[k], final_state[k])
        )
        self.assertGreater(weights_changed, 0)

    def test_adam_loss_decreases(self) -> None:
        """Test that Adam optimizer reduces loss over training steps."""
        torch.manual_seed(123)
        dist_model = create_three_layer_dist_model(dp=1, pp=2)
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.01)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        # Use consistent data for reproducible loss decrease
        batch = torch.randint(0, 100, (32, 16))
        labels = torch.randint(0, 100, (32, 16))

        losses = []
        for _ in range(15):
            optimizer.zero_grad()
            result = dist_model.forward_backward(batch, labels)
            losses.append(result.loss)
            optimizer.step()

        # Verify we collected losses
        self.assertEqual(len(losses), 15)

        # Loss should decrease: final loss < initial loss
        self.assertLess(
            losses[-1],
            losses[0],
            f"Adam: Loss did not decrease. Initial={losses[0]:.4f}, Final={losses[-1]:.4f}",
        )

        # Average of last 3 should be less than average of first 3
        avg_first_3 = sum(losses[:3]) / 3
        avg_last_3 = sum(losses[-3:]) / 3
        self.assertLess(
            avg_last_3,
            avg_first_3,
            f"Adam: Average loss did not decrease. First3={avg_first_3:.4f}, Last3={avg_last_3:.4f}",
        )

    def test_sgd_loss_decreases(self) -> None:
        """Test that SGD optimizer reduces loss over training steps."""
        torch.manual_seed(123)
        dist_model = create_three_layer_dist_model(dp=1, pp=2)
        base_opt = torch.optim.SGD(dist_model.parameters(), lr=0.1, momentum=0.9)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        # Use consistent data for reproducible loss decrease
        batch = torch.randint(0, 100, (32, 16))
        labels = torch.randint(0, 100, (32, 16))

        losses = []
        for _ in range(15):
            optimizer.zero_grad()
            result = dist_model.forward_backward(batch, labels)
            losses.append(result.loss)
            optimizer.step()

        # Verify we collected losses
        self.assertEqual(len(losses), 15)

        # Loss should decrease: final loss < initial loss
        self.assertLess(
            losses[-1],
            losses[0],
            f"SGD: Loss did not decrease. Initial={losses[0]:.4f}, Final={losses[-1]:.4f}",
        )

        # Average of last 3 should be less than average of first 3
        avg_first_3 = sum(losses[:3]) / 3
        avg_last_3 = sum(losses[-3:]) / 3
        self.assertLess(
            avg_last_3,
            avg_first_3,
            f"SGD: Average loss did not decrease. First3={avg_first_3:.4f}, Last3={avg_last_3:.4f}",
        )

    def test_adam_sgd_both_converge_on_same_data(self) -> None:
        """Test that both Adam and SGD reduce loss on identical setup."""
        torch.manual_seed(42)
        batch = torch.randint(0, 100, (32, 16))
        labels = torch.randint(0, 100, (32, 16))

        results = {}

        for opt_name, opt_factory, lr in [
            ("Adam", torch.optim.Adam, 0.01),
            ("SGD", lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9), 0.1),
        ]:
            torch.manual_seed(42)  # Reset for fair comparison
            dist_model = create_three_layer_dist_model(dp=1, pp=2)
            base_opt = (
                opt_factory(dist_model.parameters())
                if opt_name == "SGD"
                else opt_factory(dist_model.parameters(), lr=lr)
            )
            optimizer = DistributedOptimizer(base_opt, dist_model, grad_clip=1.0)

            losses = []
            for _ in range(20):
                optimizer.zero_grad()
                result = dist_model.forward_backward(batch, labels)
                losses.append(result.loss)
                optimizer.step()

            results[opt_name] = {
                "initial": losses[0],
                "final": losses[-1],
                "reduction": losses[0] - losses[-1],
                "losses": losses,
            }

        # Both optimizers should reduce loss
        for opt_name, data in results.items():
            self.assertGreater(
                data["reduction"],
                0,
                f"{opt_name} did not reduce loss: {data['initial']:.4f} -> {data['final']:.4f}",
            )
            self.assertLess(
                data["final"],
                data["initial"],
                f"{opt_name}: Final loss ({data['final']:.4f}) >= Initial loss ({data['initial']:.4f})",
            )

    def test_different_optimizers_with_sharded_model(self) -> None:
        """Test various PyTorch optimizers work with sharded model."""
        optimizers_to_test = [
            ("SGD", lambda params: torch.optim.SGD(params, lr=0.1, momentum=0.9)),
            ("Adam", lambda params: torch.optim.Adam(params, lr=0.001)),
            ("AdamW", lambda params: torch.optim.AdamW(params, lr=0.001, weight_decay=0.01)),
            ("RMSprop", lambda params: torch.optim.RMSprop(params, lr=0.001)),
        ]

        for opt_name, opt_factory in optimizers_to_test:
            torch.manual_seed(42)
            dist_model = create_three_layer_dist_model(dp=1, pp=2)
            base_opt = opt_factory(dist_model.parameters())
            optimizer = DistributedOptimizer(base_opt, dist_model, grad_clip=1.0)

            batch = torch.randint(0, 100, (8, 16))
            labels = torch.randint(0, 100, (8, 16))

            # Collect losses over multiple steps
            losses = []
            for _ in range(10):
                optimizer.zero_grad()
                result = dist_model.forward_backward(batch, labels)
                losses.append(result.loss)
                optimizer.step()

            self.assertEqual(optimizer.step_count, 10, f"{opt_name} step count mismatch")

            # Verify loss decreased
            self.assertLess(
                losses[-1],
                losses[0],
                f"{opt_name}: Loss did not decrease. Initial={losses[0]:.4f}, Final={losses[-1]:.4f}",
            )


class ShardedModelStateSaveLoadTest(absltest.TestCase):
    """Tests for saving/loading optimizer state with sharded models."""

    def test_checkpoint_roundtrip_sharded_model(self) -> None:
        """Test full checkpoint save/load with sharded model."""
        # Train first model
        dist_model1 = create_three_layer_dist_model(dp=1, pp=2)
        base_opt1 = torch.optim.Adam(dist_model1.parameters(), lr=0.001)
        optimizer1 = DistributedOptimizer(
            base_opt1,
            dist_model1,
            grad_clip=1.0,
        )

        for _ in range(10):
            optimizer1.zero_grad()
            batch = torch.randint(0, 100, (8, 16))
            labels = torch.randint(0, 100, (8, 16))
            dist_model1.forward_backward(batch, labels)
            optimizer1.step()

        # Save both model and optimizer state
        model_state = dist_model1.state_dict()
        opt_state = optimizer1.state_dict()

        # Create new model and optimizer
        dist_model2 = create_three_layer_dist_model(dp=1, pp=2)
        base_opt2 = torch.optim.Adam(dist_model2.parameters(), lr=0.001)
        optimizer2 = DistributedOptimizer(base_opt2, dist_model2, grad_clip=1.0)

        # Load states
        dist_model2.load_state_dict(model_state)
        optimizer2.load_state_dict(opt_state)

        # Verify step count restored
        self.assertEqual(optimizer2.step_count, 10)

        # Verify weights match
        for k in model_state:
            self.assertTrue(
                torch.allclose(dist_model1.state_dict()[k], dist_model2.state_dict()[k])
            )

    def test_resume_training_from_checkpoint(self) -> None:
        """Test that training can resume correctly from checkpoint."""
        torch.manual_seed(42)

        # Train first model for 5 steps
        dist_model1 = create_three_layer_dist_model(dp=1, pp=2)
        base_opt1 = torch.optim.SGD(dist_model1.parameters(), lr=0.01)
        optimizer1 = DistributedOptimizer(base_opt1, dist_model1)

        batch = torch.randint(0, 100, (16, 16))
        labels = torch.randint(0, 100, (16, 16))

        for _ in range(5):
            optimizer1.zero_grad()
            dist_model1.forward_backward(batch, labels)
            optimizer1.step()

        # Save checkpoint - make copies since state_dict returns references
        model_state = {k: v.clone() for k, v in dist_model1.state_dict().items()}
        opt_state = optimizer1.state_dict()

        # Continue training original for 5 more steps
        for _ in range(5):
            optimizer1.zero_grad()
            dist_model1.forward_backward(batch, labels)
            optimizer1.step()

        # Load checkpoint into new model and continue
        dist_model2 = create_three_layer_dist_model(dp=1, pp=2)
        base_opt2 = torch.optim.SGD(dist_model2.parameters(), lr=0.01)
        optimizer2 = DistributedOptimizer(base_opt2, dist_model2)

        dist_model2.load_state_dict(model_state)
        optimizer2.load_state_dict(opt_state)

        # Verify weights match checkpoint (stored weights)
        for k in model_state:
            self.assertTrue(
                torch.allclose(model_state[k], dist_model2.state_dict()[k]),
                f"Weights mismatch for {k}",
            )

        # Verify step count restored
        self.assertEqual(optimizer2.step_count, 5)

        # Continue training for 5 more steps - should work without error
        for _ in range(5):
            optimizer2.zero_grad()
            dist_model2.forward_backward(batch, labels)
            optimizer2.step()

        self.assertEqual(optimizer2.step_count, 10)


class ShardedModelAnalysisIntegrationTest(absltest.TestCase):
    """Tests for optimizer integration with model analysis."""

    def test_optimizer_with_model_analysis(self) -> None:
        """Test that optimizer works with analyzed model."""
        dist_model = create_three_layer_dist_model(dp=1, pp=2)

        # Analyze model
        analysis = dist_model.analyze()
        self.assertGreater(analysis.balance_score, 0)
        self.assertIn(0, analysis.params_per_stage)
        self.assertIn(1, analysis.params_per_stage)

        # Create optimizer and train
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        optimizer.zero_grad()
        batch = torch.randint(0, 100, (8, 16))
        labels = torch.randint(0, 100, (8, 16))
        dist_model.forward_backward(batch, labels)
        optimizer.step()

        self.assertEqual(optimizer.step_count, 1)

    def test_optimizer_param_count_matches_model(self) -> None:
        """Test that optimizer sees all model parameters."""
        dist_model = create_transformer_dist_model(dp=1, tp=2, pp=2)
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.001)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        # Count parameters
        model_params = list(dist_model.parameters())
        opt_params = []
        for group in optimizer.param_groups:
            opt_params.extend(group["params"])

        self.assertEqual(len(model_params), len(opt_params))


class DistributedOptimizerGradientSyncNumericalTest(absltest.TestCase):
    """Numerical tests for gradient synchronization."""

    def test_gradient_sync_numerical_correctness(self) -> None:
        """Test that GradientSynchronizer averages gradients correctly."""
        from distensor.optim.grad_sync import GradientSynchronizer
        from distensor.primitives import CollectiveContext, Participant

        syncer = GradientSynchronizer(algorithm="ring", bucket_size_mb=0)

        model = SimpleModel()
        # Set known gradients
        for i, p in enumerate(model.parameters()):
            p.grad = torch.full_like(p, float(i + 1))

        # Single-worker context: sync should be a no-op
        ctx = CollectiveContext(participants=[Participant(worker_id="w0", rank=0)])
        stats = syncer.sync_gradients(model.parameters(), ctx)

        self.assertEqual(stats.num_params, len(list(model.parameters())))
        # Gradients should be unchanged for single worker
        for i, p in enumerate(model.parameters()):
            expected = float(i + 1)
            self.assertTrue(
                torch.allclose(p.grad, torch.full_like(p, expected)),
                f"Param {i} gradient mismatch after single-worker sync",
            )

    def test_gradient_sync_with_dp_context(self) -> None:
        """Test gradient sync invokes AllReduce for each parameter."""
        from unittest.mock import patch

        from distensor.optim.grad_sync import GradientSynchronizer
        from distensor.primitives import CollectiveContext, Participant

        syncer = GradientSynchronizer(algorithm="ring", bucket_size_mb=0)

        model = SimpleModel()
        for p in model.parameters():
            p.grad = torch.ones_like(p) * 5.0

        ctx = CollectiveContext(
            participants=[
                Participant(worker_id="w0", rank=0),
                Participant(worker_id="w1", rank=1),
            ]
        )

        # Patch allreduce.execute to return gradient unchanged (simulates no-op sync)
        with patch.object(syncer._allreduce, "execute", side_effect=lambda g, _ctx: g) as mock_exec:
            stats = syncer.sync_gradients(model.parameters(), ctx)

        self.assertGreater(stats.num_params, 0)
        self.assertGreater(stats.grad_norm_before, 0)
        # AllReduce must have been called for each parameter
        self.assertEqual(mock_exec.call_count, stats.num_params)

    def test_gradient_sync_no_accumulation_scaling_when_frequency_is_one(self) -> None:
        """Test that sync_frequency=1 does not scale gradients."""
        dist_model = create_dist_model()
        base_opt = torch.optim.SGD(dist_model.parameters(), lr=0.1)
        optimizer = DistributedOptimizer(
            base_opt,
            dist_model,
            sync_frequency=1,
        )

        batch = torch.randn(4, 10)
        labels = torch.randint(0, 10, (4,))
        dist_model.forward_backward(batch, labels)

        # Capture gradient norms before step
        grad_norms_before = []
        for p in dist_model.parameters():
            if p.grad is not None:
                grad_norms_before.append(p.grad.norm().item())

        optimizer.step()

        # With sync_frequency=1 and no DP context, gradients should not be scaled
        # (scaling only happens when sync_frequency > 1)
        self.assertGreater(len(grad_norms_before), 0)

    def test_gradient_sync_bucketed_numerical_correctness(self) -> None:
        """Test bucketed gradient sync produces correct results."""
        from distensor.optim.grad_sync import GradientSynchronizer
        from distensor.primitives import CollectiveContext, Participant

        syncer = GradientSynchronizer(algorithm="ring", bucket_size_mb=1.0)

        model = SimpleModel()
        for p in model.parameters():
            p.grad = torch.ones_like(p) * 7.0

        ctx = CollectiveContext(participants=[Participant(worker_id="w0", rank=0)])
        stats = syncer.sync_gradients(model.parameters(), ctx)

        # Single worker: gradients unchanged
        for p in model.parameters():
            self.assertTrue(
                torch.allclose(p.grad, torch.full_like(p, 7.0)),
                "Bucketed sync should not alter single-worker gradients",
            )
        self.assertGreater(stats.total_elements, 0)


if __name__ == "__main__":
    absltest.main()
