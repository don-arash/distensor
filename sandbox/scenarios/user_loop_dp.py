"""User training loop example - Data Parallel.

Demonstrates how a user who has `pip install distensor` would integrate
disTensor into their own training workflow using Data Parallelism.

This scenario shows both API styles:
1. High-level API: Using ds.init() and Trainer.fit()
2. Explicit API: Manual train_step() loop for fine-grained control

Config: ParallelConfig(data_parallel=2, tensor_parallel=1, pipeline_parallel=1)
Workers: 2 (each with full model replica, gradients AllReduced)

Loss Configuration:
    disTensor supports flexible loss configuration via LossConfig:

        from distensor.training import LossConfig, register_loss

        # Default: CrossEntropyLoss
        result = trainer.train_step(batch, labels)

        # With label smoothing
        result = trainer.train_step(
            batch, labels,
            loss_config=LossConfig(label_smoothing=0.1)
        )

        # MSE for regression
        result = trainer.train_step(
            batch, labels,
            loss_config=LossConfig(loss_type="mse")
        )

        # Custom serializable loss (works across workers):
        @register_loss("focal")
        class FocalLoss(nn.Module):
            def __init__(self, gamma=2.0, **kwargs):
                super().__init__()
                self.gamma = gamma
            def forward(self, output, target):
                ...

        result = trainer.train_step(
            batch, labels,
            loss_config=LossConfig(loss_type="focal", custom_params={"gamma": 2.5})
        )

Usage:
    make sandbox-scenario SCENARIO=user_loop_dp
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import torch

import distensor as ds
from distensor.core.config import ParallelConfig
from distensor.data import DataLoader, SyntheticSource
from distensor.nn import DistributedModel
from distensor.optim import DistributedOptimizer
from distensor.training import LossConfig, Trainer
from sandbox.models import ToyTransformer, build_stage_mapping
from sandbox.orchestrator import run_preflight, write_sync_events_trace

logger = logging.getLogger(__name__)

# Default hub endpoint for sandbox Docker environment
DEFAULT_HUB_ENDPOINT = os.environ.get("DISTENSOR_HUB_ENDPOINT", "coordinator:50051")
DEFAULT_CHECKPOINT_DIR = os.environ.get("DISTENSOR_CHECKPOINT_DIR", "/checkpoints")


def run_high_level(hub_endpoint: str, checkpoint_dir: str) -> None:  # noqa: ARG001
    """Run DP training using the high-level API.

    This demonstrates the recommended pattern for most users:
    - Initialize disTensor with ds.init()
    - Create model/optimizer and wrap with Distributed* classes
    - Use Trainer.fit() for automatic training loop

    Args:
        hub_endpoint: Hub gRPC endpoint (e.g., "coordinator:50051").
        checkpoint_dir: Directory for checkpoint storage (unused in high-level demo).
    """
    logger.info("=== User DP Training Loop (High-Level API) ===")

    # -------------------------------------------------------------------------
    # Step 1: Initialize disTensor
    # In production, user would have obtained an API key from disTensor
    # For sandbox testing, we use a test key or disable auth
    # -------------------------------------------------------------------------
    if not ds.is_initialized():
        ds.init(mode="sandbox", api_key="dst_test_sandbox_key_for_testing")

    # -------------------------------------------------------------------------
    # Step 2: Define your model (any PyTorch model)
    # Here we use ToyTransformer but user would use their own model
    # -------------------------------------------------------------------------
    model = ToyTransformer(vocab_size=128, hidden_size=64, num_layers=2)
    logger.info(f"Created model with {sum(p.numel() for p in model.parameters()):,} parameters")

    # -------------------------------------------------------------------------
    # Step 3: Configure parallelism
    # User specifies how to distribute their model
    # -------------------------------------------------------------------------
    config = ParallelConfig(
        data_parallel=2,  # 2 workers with full model replicas
        tensor_parallel=1,
        pipeline_parallel=1,
    )

    # -------------------------------------------------------------------------
    # Step 4: Run pre-flight mesh analysis
    # -------------------------------------------------------------------------
    run_preflight(
        model=model,
        parallel_config=config,
        total_samples=128,
        global_batch_size=32,
        epochs=2,
    )

    # -------------------------------------------------------------------------
    # Step 5: Create stage mapping (required for DistributedModel)
    # For PP=1, all layers go to a single stage
    # -------------------------------------------------------------------------
    stage_mapping = build_stage_mapping(model, pp_degree=config.pipeline_parallel)

    # -------------------------------------------------------------------------
    # Step 6: Wrap model and optimizer for distributed training
    # -------------------------------------------------------------------------
    dist_model = DistributedModel(
        model=model,
        parallel_config=config,
        stage_mapping=stage_mapping,
    )

    base_optimizer = torch.optim.AdamW(dist_model.parameters(), lr=1e-3)
    dist_optimizer = DistributedOptimizer(
        base_optimizer=base_optimizer,
        model=dist_model,
        grad_clip=1.0,
    )

    # -------------------------------------------------------------------------
    # Step 7: Create data loader
    # User would use their own dataset; we use SyntheticSource for testing
    #
    # Note on Loss Function:
    # disTensor uses CrossEntropyLoss internally. Your labels should be:
    # - Shape: (batch_size, seq_len) for language models
    # - Values: integer class indices in range [0, vocab_size)
    # -------------------------------------------------------------------------
    source = SyntheticSource(
        total_samples=128,
        seq_len=16,
        vocab_size=128,  # Labels will be in range [0, 128)
        seed=42,
    )
    loader = DataLoader(
        source=source,
        global_batch_size=32,
        micro_batch_size=8,
        dp_degree=config.data_parallel,
        shuffle=False,
        prefetch_batches=0,
        num_workers=0,
    )

    # -------------------------------------------------------------------------
    # Step 8: Create trainer and run fit()
    # This is the simplest way to train - let Trainer handle the loop
    # -------------------------------------------------------------------------
    trainer = Trainer(
        model=dist_model,
        optimizer=dist_optimizer,
        hub_endpoint=hub_endpoint,
        micro_batch_size=8,
        gradient_accumulation_steps=1,
    )

    result = trainer.fit(loader, epochs=2)

    logger.info(
        f"High-level training complete: "
        f"final_loss={result.final_loss:.4f}, "
        f"steps={result.total_steps}, "
        f"elapsed={result.elapsed_seconds:.1f}s"
    )

    # Verify training ran
    assert result.total_steps > 0, "No training steps completed"
    assert result.final_loss < result.loss_history[0], "Loss did not decrease"


def run_explicit(hub_endpoint: str, checkpoint_dir: str) -> None:
    """Run DP training using the explicit train_step() API.

    This demonstrates the advanced pattern for users who need fine control:
    - Manual batch iteration with trainer.train_step()
    - Custom logging, checkpointing, and early stopping logic

    Args:
        hub_endpoint: Hub gRPC endpoint (e.g., "coordinator:50051").
        checkpoint_dir: Directory for checkpoint storage.
    """
    logger.info("=== User DP Training Loop (Explicit API) ===")

    # -------------------------------------------------------------------------
    # Step 1: Initialize disTensor (skip if already initialized)
    # -------------------------------------------------------------------------
    if not ds.is_initialized():
        ds.init(mode="sandbox", api_key="dst_test_sandbox_key_for_testing")

    # -------------------------------------------------------------------------
    # Step 2: User's own model and optimizer
    # -------------------------------------------------------------------------
    model = ToyTransformer(vocab_size=128, hidden_size=64, num_layers=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # -------------------------------------------------------------------------
    # Step 3: Wrap for distributed training
    # -------------------------------------------------------------------------
    config = ParallelConfig(data_parallel=2, tensor_parallel=1, pipeline_parallel=1)

    # -------------------------------------------------------------------------
    # Step 3b: Run pre-flight mesh analysis
    # -------------------------------------------------------------------------
    run_preflight(
        model=model,
        parallel_config=config,
        total_samples=128,
        global_batch_size=32,
        epochs=2,
    )

    stage_mapping = build_stage_mapping(model, pp_degree=1)
    dist_model = DistributedModel(model, config, stage_mapping)
    dist_optimizer = DistributedOptimizer(optimizer, dist_model, grad_clip=1.0)

    # -------------------------------------------------------------------------
    # Step 4: Create trainer with hub connection
    # -------------------------------------------------------------------------
    trainer = Trainer(
        model=dist_model,
        optimizer=dist_optimizer,
        hub_endpoint=hub_endpoint,
        micro_batch_size=8,
    )

    # -------------------------------------------------------------------------
    # Step 5: Create data source
    # -------------------------------------------------------------------------
    source = SyntheticSource(total_samples=128, seq_len=16, vocab_size=128, seed=42)
    loader = DataLoader(
        source=source,
        global_batch_size=32,
        micro_batch_size=8,
        dp_degree=config.data_parallel,
        shuffle=False,
        prefetch_batches=0,
        num_workers=0,
    )

    # -------------------------------------------------------------------------
    # Step 6: Manual training loop with train_step()
    # User has full control over logging, checkpointing, early stopping
    # -------------------------------------------------------------------------
    num_epochs = 2
    log_interval = 2
    checkpoint_interval = 10
    early_stop_loss = 0.01

    losses: list[float] = []

    for epoch in range(num_epochs):
        logger.info(f"Starting epoch {epoch + 1}/{num_epochs}")

        for batch in loader:
            # Extract inputs and labels from batch
            if isinstance(batch, dict):
                inputs = batch.get("input_ids", batch.get("inputs"))
                labels = batch.get("labels", batch.get("targets"))
            elif isinstance(batch, (tuple, list)):
                inputs, labels = batch[0], batch[1]
            else:
                raise ValueError(f"Unsupported batch format: {type(batch)}")

            # Execute one training step with configurable loss
            # Default is CrossEntropyLoss, but you can customize:
            #   LossConfig(loss_type="mse")  # for regression
            #   LossConfig(label_smoothing=0.1)  # with label smoothing
            #   LossConfig(class_weights=[1.0, 2.0])  # for imbalanced classes
            loss_config = LossConfig(label_smoothing=0.1)
            result = trainer.train_step(inputs, labels, loss_config=loss_config)
            losses.append(result.loss)

            # User controls logging
            if result.step % log_interval == 0:
                logger.info(
                    f"  Step {result.step}: "
                    f"loss={result.loss:.4f}, "
                    f"grad_norm={result.grad_norm:.4f}, "
                    f"forward={result.forward_ms:.1f}ms, "
                    f"backward={result.backward_ms:.1f}ms"
                )

            # User controls checkpointing
            if result.step % checkpoint_interval == 0:
                ckpt_path = f"{checkpoint_dir}/user_loop_dp/step_{result.step}"
                trainer.save_checkpoint(ckpt_path)
                logger.info(f"  Saved checkpoint to {ckpt_path}")

            # User controls early stopping
            if result.loss < early_stop_loss:
                logger.info(f"  Early stopping at step {result.step} (loss < {early_stop_loss})")
                break

        logger.info(
            f"Epoch {epoch + 1} complete, avg loss: {sum(losses[-len(loader) :]) / len(loader):.4f}"
        )

    logger.info(
        f"Explicit training complete: final_loss={losses[-1]:.4f}, total_steps={len(losses)}"
    )

    # Verify training ran
    assert len(losses) > 0, "No training steps completed"


def run(hub_endpoint: str, checkpoint_dir: str) -> None:
    """Run both high-level and explicit API demonstrations.

    Args:
        hub_endpoint: Hub gRPC endpoint.
        checkpoint_dir: Directory for checkpoint storage.
    """
    logger.info("=" * 60)
    logger.info("User Training Loop - Data Parallel (DP=2)")
    logger.info("=" * 60)

    # Reset session between demos to show independent initialization
    if ds.is_initialized():
        ds.reset()

    # Demo 1: High-level API
    run_high_level(hub_endpoint, checkpoint_dir)

    # Reset between demos
    ds.reset()

    # Demo 2: Explicit API
    run_explicit(hub_endpoint, checkpoint_dir)

    # Write sync events trace for observability
    write_sync_events_trace(
        hub_endpoint=hub_endpoint,
        checkpoint_dir=Path(checkpoint_dir),
        scenario_name="user_loop_dp",
    )

    # Clean up
    ds.reset()

    logger.info("=" * 60)
    logger.info("User DP scenario complete!")
    logger.info("=" * 60)
