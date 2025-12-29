"""User training loop example - Tensor Parallel.

Demonstrates how a user who has `pip install distensor` would integrate
disTensor into their own training workflow using Tensor Parallelism.

This scenario shows both API styles:
1. High-level API: Using ds.init() and Trainer.fit()
2. Explicit API: Manual train_step() loop with TensorParallelSpec

Config: ParallelConfig(data_parallel=1, tensor_parallel=2, pipeline_parallel=1)
Workers: 2 (each with half the model weights, sharded on output dimension)

Loss Configuration:
    disTensor supports flexible loss configuration via LossConfig:

        from distensor.training import LossConfig

        # Default: CrossEntropyLoss
        result = trainer.train_step(batch, labels)

        # With label smoothing (recommended for classification)
        result = trainer.train_step(
            batch, labels,
            loss_config=LossConfig(label_smoothing=0.1)
        )

Usage:
    make sandbox-scenario SCENARIO=user_loop_tp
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
from sandbox.models import ToyTransformer, build_stage_mapping, build_tp_spec
from sandbox.orchestrator import run_preflight, write_sync_events_trace

logger = logging.getLogger(__name__)

# Default hub endpoint for sandbox Docker environment
DEFAULT_HUB_ENDPOINT = os.environ.get("DISTENSOR_HUB_ENDPOINT", "coordinator:50051")
DEFAULT_CHECKPOINT_DIR = os.environ.get("DISTENSOR_CHECKPOINT_DIR", "/checkpoints")


def run_high_level(hub_endpoint: str, checkpoint_dir: str) -> None:  # noqa: ARG001
    """Run TP training using the high-level API.

    Demonstrates tensor parallelism where model weights are sharded
    across workers (column/row partitioning of linear layers).

    Args:
        hub_endpoint: Hub gRPC endpoint.
        checkpoint_dir: Directory for checkpoint storage (unused in high-level demo).
    """
    logger.info("=== User TP Training Loop (High-Level API) ===")

    # -------------------------------------------------------------------------
    # Step 1: Initialize disTensor
    # -------------------------------------------------------------------------
    if not ds.is_initialized():
        ds.init(mode="sandbox", api_key="dst_test_sandbox_key_for_testing")

    # -------------------------------------------------------------------------
    # Step 2: Create model
    # For TP, hidden_size should be divisible by tp_degree
    # -------------------------------------------------------------------------
    model = ToyTransformer(vocab_size=128, hidden_size=64, num_layers=2)
    logger.info(f"Created model with {sum(p.numel() for p in model.parameters()):,} parameters")

    # -------------------------------------------------------------------------
    # Step 3: Configure tensor parallelism
    # tp_degree=2 means each weight matrix is split across 2 workers
    # -------------------------------------------------------------------------
    config = ParallelConfig(
        data_parallel=1,
        tensor_parallel=2,  # 2 workers with sharded weights
        pipeline_parallel=1,
    )

    # -------------------------------------------------------------------------
    # Step 4: Run pre-flight mesh analysis
    # -------------------------------------------------------------------------
    run_preflight(
        model=model,
        parallel_config=config,
        total_samples=512,
        global_batch_size=32,
        epochs=5,
    )

    # -------------------------------------------------------------------------
    # Step 5: Build tensor parallel specification
    # This defines how each parameter is sharded (Shard or Replicate)
    # -------------------------------------------------------------------------
    stage_mapping = build_stage_mapping(model, pp_degree=config.pipeline_parallel)
    tp_spec = build_tp_spec(model, tp_degree=config.tensor_parallel)

    logger.info("TensorParallelSpec created:")
    for name, strategy in tp_spec.specs.items():
        logger.info(f"  {name}: {strategy}")

    # -------------------------------------------------------------------------
    # Step 6: Wrap model with DistributedModel
    # Pass the tp_spec to enable tensor sharding
    # -------------------------------------------------------------------------
    dist_model = DistributedModel(
        model=model,
        parallel_config=config,
        stage_mapping=stage_mapping,
        tensor_parallel_spec=tp_spec,
    )

    base_optimizer = torch.optim.AdamW(dist_model.parameters(), lr=1e-3)
    dist_optimizer = DistributedOptimizer(
        base_optimizer=base_optimizer,
        model=dist_model,
        grad_clip=1.0,
    )

    # -------------------------------------------------------------------------
    # Step 7: Create data loader
    # -------------------------------------------------------------------------
    source = SyntheticSource(
        total_samples=512,
        seq_len=16,
        vocab_size=128,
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
    # -------------------------------------------------------------------------
    trainer = Trainer(
        model=dist_model,
        optimizer=dist_optimizer,
        hub_endpoint=hub_endpoint,
        micro_batch_size=8,
        gradient_accumulation_steps=1,
    )

    result = trainer.fit(loader, epochs=5)

    logger.info(
        f"High-level TP training complete: "
        f"final_loss={result.final_loss:.4f}, "
        f"steps={result.total_steps}, "
        f"elapsed={result.elapsed_seconds:.1f}s"
    )

    assert result.total_steps > 0, "No training steps completed"


def run_explicit(hub_endpoint: str, checkpoint_dir: str) -> None:  # noqa: ARG001
    """Run TP training using the explicit train_step() API.

    Shows how to manually control tensor parallel training with:
    - Custom TensorParallelSpec configuration
    - Step-by-step training with detailed metrics

    Args:
        hub_endpoint: Hub gRPC endpoint.
        checkpoint_dir: Directory for checkpoint storage (unused in explicit demo).
    """
    logger.info("=== User TP Training Loop (Explicit API) ===")

    # -------------------------------------------------------------------------
    # Step 1: Initialize
    # -------------------------------------------------------------------------
    if not ds.is_initialized():
        ds.init(mode="sandbox", api_key="dst_test_sandbox_key_for_testing")

    # -------------------------------------------------------------------------
    # Step 2: Create model and optimizer
    # -------------------------------------------------------------------------
    model = ToyTransformer(vocab_size=128, hidden_size=64, num_layers=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # -------------------------------------------------------------------------
    # Step 3: Configure TP with explicit spec
    # User can customize which layers are sharded and how
    # -------------------------------------------------------------------------
    config = ParallelConfig(data_parallel=1, tensor_parallel=2, pipeline_parallel=1)

    # -------------------------------------------------------------------------
    # Step 3b: Run pre-flight mesh analysis
    # -------------------------------------------------------------------------
    run_preflight(
        model=model,
        parallel_config=config,
        total_samples=512,
        global_batch_size=32,
        epochs=5,
    )

    stage_mapping = build_stage_mapping(model, pp_degree=1)

    # Build TP spec - for ToyTransformer, this shards the output head
    tp_spec = build_tp_spec(model, tp_degree=2)

    dist_model = DistributedModel(
        model=model,
        parallel_config=config,
        stage_mapping=stage_mapping,
        tensor_parallel_spec=tp_spec,
    )
    dist_optimizer = DistributedOptimizer(optimizer, dist_model, grad_clip=1.0)

    # -------------------------------------------------------------------------
    # Step 4: Create trainer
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
    source = SyntheticSource(total_samples=512, seq_len=16, vocab_size=128, seed=42)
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
    # Step 6: Manual training loop
    # TP requires AllReduce after row-parallel layers (handled automatically)
    # -------------------------------------------------------------------------
    num_epochs = 5
    log_interval = 2
    losses: list[float] = []

    for epoch in range(num_epochs):
        logger.info(f"Starting epoch {epoch + 1}/{num_epochs}")

        for batch in loader:
            if isinstance(batch, dict):
                inputs = batch.get("input_ids", batch.get("inputs"))
                labels = batch.get("labels", batch.get("targets"))
            elif isinstance(batch, (tuple, list)):
                inputs, labels = batch[0], batch[1]
            else:
                raise ValueError(f"Unsupported batch format: {type(batch)}")

            # Use LossConfig for custom loss settings (label smoothing in this example)
            loss_config = LossConfig(label_smoothing=0.1)
            result = trainer.train_step(inputs, labels, loss_config=loss_config)
            losses.append(result.loss)

            if result.step % log_interval == 0:
                logger.info(
                    f"  Step {result.step}: "
                    f"loss={result.loss:.4f}, "
                    f"grad_norm={result.grad_norm:.4f}"
                )

        logger.info(f"Epoch {epoch + 1} complete")

    logger.info(
        f"Explicit TP training complete: final_loss={losses[-1]:.4f}, total_steps={len(losses)}"
    )

    assert len(losses) > 0, "No training steps completed"


def run(hub_endpoint: str, checkpoint_dir: str) -> None:
    """Run both high-level and explicit TP demonstrations.

    Args:
        hub_endpoint: Hub gRPC endpoint.
        checkpoint_dir: Directory for checkpoint storage.
    """
    logger.info("=" * 60)
    logger.info("User Training Loop - Tensor Parallel (TP=2)")
    logger.info("=" * 60)

    if ds.is_initialized():
        ds.reset()

    # Demo 1: High-level API
    run_high_level(hub_endpoint, checkpoint_dir)

    ds.reset()

    # Demo 2: Explicit API
    run_explicit(hub_endpoint, checkpoint_dir)

    # Write sync events trace for observability
    write_sync_events_trace(
        hub_endpoint=hub_endpoint,
        checkpoint_dir=Path(checkpoint_dir),
        scenario_name="user_loop_tp",
    )

    ds.reset()

    logger.info("=" * 60)
    logger.info("User TP scenario complete!")
    logger.info("=" * 60)
