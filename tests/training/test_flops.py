"""Tests for distensor.training.flops_per_step."""

from __future__ import annotations

from unittest.mock import patch

from torch import nn

from distensor.mesh.types import ModelProfile
from distensor.training.flops import flops_per_step


def test_flops_per_step_matches_formula():
    model = nn.Linear(4, 4)
    profile = ModelProfile(
        total_params=20,
        trainable_params=20,
        param_memory_bytes=80,
        estimated_activation_memory_bytes=0,
        estimated_flops_per_sample=100,
        layer_breakdown={},
        recommendations=[],
    )
    with patch("distensor.training.flops.profile_model", return_value=profile):
        result = flops_per_step(model, batch_size=8)

    # forward + backward ~= 3x
    assert result == 100 * 8 * 3


def test_flops_per_step_forward_only():
    model = nn.Linear(4, 4)
    profile = ModelProfile(
        total_params=20,
        trainable_params=20,
        param_memory_bytes=80,
        estimated_activation_memory_bytes=0,
        estimated_flops_per_sample=50,
        layer_breakdown={},
        recommendations=[],
    )
    with patch("distensor.training.flops.profile_model", return_value=profile):
        result = flops_per_step(model, batch_size=4, include_backward=False)
    assert result == 50 * 4
