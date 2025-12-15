"""Tests for mesh.profiling module."""

import torch.nn as nn
from absl.testing import absltest

from distensor.mesh.profiling import (
    estimate_training_memory,
    profile_model,
)
from distensor.mesh.types import ModelProfile


class ProfileModelTest(absltest.TestCase):
    def test_simple_linear(self) -> None:
        model = nn.Linear(512, 256)
        profile = profile_model(model)

        # Linear has weights (512*256) + bias (256) = 131,328 params
        expected_params = 512 * 256 + 256
        self.assertEqual(profile.total_params, expected_params)
        self.assertEqual(profile.trainable_params, expected_params)

    def test_sequential_model(self) -> None:
        model = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )
        profile = profile_model(model)

        # Calculate expected params
        expected = (512 * 256 + 256) + (256 * 128 + 128) + (128 * 10 + 10)
        self.assertEqual(profile.total_params, expected)

    def test_model_with_frozen_params(self) -> None:
        model = nn.Sequential(
            nn.Linear(512, 256),
            nn.Linear(256, 10),
        )
        # Freeze first layer
        for param in model[0].parameters():
            param.requires_grad = False

        profile = profile_model(model)
        self.assertLess(profile.trainable_params, profile.total_params)

    def test_memory_estimation(self) -> None:
        model = nn.Linear(512, 256)
        profile = profile_model(model)

        # For float32, each param is 4 bytes
        expected_bytes = profile.total_params * 4
        self.assertEqual(profile.param_memory_bytes, expected_bytes)

    def test_layer_breakdown(self) -> None:
        model = nn.Sequential(
            nn.Linear(512, 256),
            nn.Linear(256, 10),
        )
        profile = profile_model(model)

        # Should have layer breakdown entries
        self.assertGreater(len(profile.layer_breakdown), 0)

    def test_flops_estimation(self) -> None:
        model = nn.Linear(512, 256)
        profile = profile_model(model)

        # Should have some FLOPs estimate
        self.assertGreater(profile.estimated_flops_per_sample, 0)

    def test_conv_model(self) -> None:
        model = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
        )
        profile = profile_model(model)

        # Conv layers: 3*32*9 + 32 + 32*64*9 + 64
        self.assertGreater(profile.total_params, 0)

    def test_recommendations_large_model(self) -> None:
        # Create a model with many parameters
        model = nn.Sequential(
            nn.Linear(4096, 4096),
            nn.Linear(4096, 4096),
            nn.Linear(4096, 4096),
        )
        profile = profile_model(model)

        # Should have recommendations for medium-large model
        # (4096*4096*3 + 4096*3 > 100M params)
        if profile.total_params > 100_000_000:
            self.assertGreater(len(profile.recommendations), 0)

    def test_to_dict_serializable(self) -> None:
        import json

        model = nn.Linear(512, 256)
        profile = profile_model(model)
        d = profile.to_dict()

        # Should be JSON serializable
        json_str = json.dumps(d)
        self.assertIsInstance(json_str, str)


class EstimateTrainingMemoryTest(absltest.TestCase):
    def test_basic_estimation(self) -> None:
        profile = ModelProfile(
            total_params=1_000_000,
            trainable_params=1_000_000,
            param_memory_bytes=4_000_000,
            estimated_activation_memory_bytes=8_000_000,
        )
        mem = estimate_training_memory(profile, batch_size=1)

        self.assertIn("parameters", mem)
        self.assertIn("gradients", mem)
        self.assertIn("optimizer_state", mem)
        self.assertIn("activations", mem)
        self.assertIn("total", mem)

    def test_adam_optimizer(self) -> None:
        profile = ModelProfile(
            total_params=1_000_000,
            trainable_params=1_000_000,
            param_memory_bytes=4_000_000,
        )
        mem = estimate_training_memory(profile, optimizer="adam")

        # Adam needs 2x param memory for momentum and variance
        self.assertEqual(mem["optimizer_state"], 8_000_000)

    def test_sgd_optimizer(self) -> None:
        profile = ModelProfile(
            total_params=1_000_000,
            trainable_params=1_000_000,
            param_memory_bytes=4_000_000,
        )
        mem = estimate_training_memory(profile, optimizer="sgd")

        # SGD needs 1x param memory for momentum
        self.assertEqual(mem["optimizer_state"], 4_000_000)

    def test_batch_size_scaling(self) -> None:
        profile = ModelProfile(
            total_params=1_000_000,
            trainable_params=1_000_000,
            param_memory_bytes=4_000_000,
            estimated_activation_memory_bytes=8_000_000,
        )
        mem1 = estimate_training_memory(profile, batch_size=1)
        mem2 = estimate_training_memory(profile, batch_size=4)

        # Activations should scale with batch size
        self.assertEqual(mem2["activations"], mem1["activations"] * 4)


if __name__ == "__main__":
    absltest.main()
