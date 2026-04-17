"""Tests for ZeRO-3 parameter sharding."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from distensor.core.exceptions import ConfigurationError, InvalidStateError
from distensor.node.config import DPSyncConfig
from distensor.optim.zero3 import Zero3ShardHandle, create_zero3_handle


def _create_simple_model() -> nn.Module:
    """Create a simple test model."""
    return nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 2),
    )


class TestZero3ShardHandle:
    """Tests for Zero3ShardHandle."""

    def test_requires_dp_degree_greater_than_1(self) -> None:
        """ZeRO-3 should require dp_degree > 1."""
        model = _create_simple_model()
        with pytest.raises(ConfigurationError, match="dp_degree > 1"):
            Zero3ShardHandle(
                module=model,
                dp_rank=0,
                dp_degree=1,  # Invalid
            )

    def test_initialization_shards_parameters(self) -> None:
        """Initialization should partition parameters across DP ranks."""
        model = _create_simple_model()
        total_params = sum(p.numel() for p in model.parameters())

        handle = Zero3ShardHandle(
            module=model,
            dp_rank=0,
            dp_degree=2,
        )

        # Local shard should have ~half the params (with padding for alignment)
        assert handle.local_flat_params is not None
        expected_shard_size = (total_params + 2 - 1) // 2
        assert handle.local_flat_params.numel() == expected_shard_size

    def test_param_specs_cover_all_params(self) -> None:
        """Param specs should cover all model parameters."""
        model = _create_simple_model()
        param_names = {name for name, _ in model.named_parameters()}

        handle = Zero3ShardHandle(
            module=model,
            dp_rank=0,
            dp_degree=2,
        )

        spec_names = {spec.name for spec in handle.param_specs}
        assert spec_names == param_names

    def test_different_ranks_get_different_shards(self) -> None:
        """Different DP ranks should get different parameter shards."""
        model = _create_simple_model()

        # Create two handles for different ranks
        # Note: In practice they would share the same module initially,
        # but for testing we need separate models to compare
        handle0 = Zero3ShardHandle(
            module=model,
            dp_rank=0,
            dp_degree=2,
        )

        model2 = _create_simple_model()
        # Copy weights to match
        model2.load_state_dict(model.state_dict())

        handle1 = Zero3ShardHandle(
            module=model2,
            dp_rank=1,
            dp_degree=2,
        )

        # Shards should be different (different parts of the parameter buffer)
        assert handle0.local_flat_params is not None
        assert handle1.local_flat_params is not None
        # They could be partially equal by chance, but won't be identical
        # unless the model has very specific weight patterns
        assert not torch.equal(handle0.local_flat_params, handle1.local_flat_params)


class TestZero3OptimizerCreation:
    """Tests for ZeRO-3 optimizer creation."""

    def test_create_adam_optimizer(self) -> None:
        """Should create Adam optimizer for local shard."""
        model = _create_simple_model()
        handle = Zero3ShardHandle(
            module=model,
            dp_rank=0,
            dp_degree=2,
        )

        handle.create_optimizer(
            optimizer_type="adam",
            lr=1e-4,
            weight_decay=0.01,
        )

        assert handle.optimizer is not None
        assert isinstance(handle.optimizer, torch.optim.Adam)

    def test_create_adamw_optimizer(self) -> None:
        """Should create AdamW optimizer for local shard."""
        model = _create_simple_model()
        handle = Zero3ShardHandle(
            module=model,
            dp_rank=0,
            dp_degree=2,
        )

        handle.create_optimizer(
            optimizer_type="adamw",
            lr=1e-4,
            weight_decay=0.01,
        )

        assert handle.optimizer is not None
        assert isinstance(handle.optimizer, torch.optim.AdamW)

    def test_unsupported_optimizer_raises(self) -> None:
        """Unsupported optimizer should raise ConfigurationError."""
        model = _create_simple_model()
        handle = Zero3ShardHandle(
            module=model,
            dp_rank=0,
            dp_degree=2,
        )

        with pytest.raises(ConfigurationError, match="Adam"):
            handle.create_optimizer(
                optimizer_type="sgd",  # Not supported for ZeRO-3
                lr=1e-4,
            )


class TestZero3OptimizerStep:
    """Tests for ZeRO-3 optimizer step."""

    def test_optimizer_step_updates_shard(self) -> None:
        """Optimizer step should update local param shard."""
        model = _create_simple_model()
        handle = Zero3ShardHandle(
            module=model,
            dp_rank=0,
            dp_degree=2,
        )
        handle.create_optimizer(optimizer_type="adam", lr=0.1)

        # Set a gradient
        assert handle.local_flat_grads is not None
        handle.local_flat_grads.fill_(1.0)

        # Record initial params
        initial_params = handle.local_flat_params.clone()

        # Run optimizer step
        grad_norm = handle.optimizer_step()

        # Params should have changed
        assert handle.local_flat_params is not None
        assert not torch.equal(handle.local_flat_params, initial_params)
        assert grad_norm > 0

    def test_optimizer_step_without_create_optimizer_raises(self) -> None:
        """Calling optimizer_step before create_optimizer must fail loudly.

        Previously it silently returned 0.0; a user who forgot to call
        create_optimizer would see grad_norm=0 and step_count increment
        with no actual parameter update.
        """
        model = _create_simple_model()
        handle = Zero3ShardHandle(
            module=model,
            dp_rank=0,
            dp_degree=2,
        )
        # Deliberately skip handle.create_optimizer(...)

        with pytest.raises(InvalidStateError, match="create_optimizer"):
            handle.optimizer_step()


class TestCreateZero3Handle:
    """Tests for create_zero3_handle factory function."""

    def test_returns_none_for_non_zero3(self) -> None:
        """Should return None when optimizer_strategy != 'zero3'."""
        model = _create_simple_model()
        config = DPSyncConfig(
            dp_rank=0,
            dp_degree=2,
            optimizer_strategy="dp",  # Not zero3
        )

        handle = create_zero3_handle(model, config)
        assert handle is None

    def test_returns_none_for_dp_degree_1(self) -> None:
        """Should return None when dp_degree <= 1."""
        model = _create_simple_model()
        config = DPSyncConfig(
            dp_rank=0,
            dp_degree=1,
            optimizer_strategy="zero3",
        )

        handle = create_zero3_handle(model, config)
        assert handle is None

    def test_returns_handle_for_valid_config(self) -> None:
        """Should return handle for valid ZeRO-3 config."""
        model = _create_simple_model()
        config = DPSyncConfig(
            dp_rank=0,
            dp_degree=4,
            optimizer_strategy="zero3",
        )

        handle = create_zero3_handle(model, config)
        assert handle is not None
        assert isinstance(handle, Zero3ShardHandle)
        assert handle.dp_degree == 4


class TestZero3MaterializeRelease:
    """Tests for ZeRO-3 materialize/release cycle.

    Note: Full materialize tests would require P2P mocking, which is
    complex. These tests verify the state management aspects.
    """

    def test_release_resets_materialized_flag(self) -> None:
        """Release should reset the materialized state."""
        model = _create_simple_model()
        handle = Zero3ShardHandle(
            module=model,
            dp_rank=0,
            dp_degree=2,
        )

        # Manually set materialized flag to simulate post-materialize state
        handle._materialized = True

        # Release
        handle.release()

        assert not handle._materialized
        assert handle._full_flat_params is None
