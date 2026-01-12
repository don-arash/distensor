"""User training loop example - Full 3D Parallelism.

Demonstrates how a user who has `pip install distensor` would integrate
disTensor into their own training workflow using all three parallelism strategies.

This scenario shows both API styles with the most complex configuration:
1. High-level API: Using ds.init() and Trainer.run()
2. Explicit API: Manual train_step() with StageMapping and TensorParallelSpec

Config: ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)
Workers: 8 (2 DP replicas x 2 TP shards x 2 PP stages)

Loss Configuration:
    disTensor supports flexible loss configuration via LossConfig.
    For pipeline parallelism, loss is computed on the LAST stage only:

        from distensor.training import LossConfig

        # Default CrossEntropyLoss (computed on last PP stage)
        result = trainer.train_step(batch, labels)

        # With label smoothing
        result = trainer.train_step(
            batch, labels,
            loss_config=LossConfig(label_smoothing=0.1)
        )

Usage:
    make sandbox-scenario SCENARIO=user_loop_3d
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


def run_high_level(hub_endpoint: str, checkpoint_dir: str) -> None:
    """Run 3D parallel training using the high-level API.

    Combines all three parallelism strategies:
    - Data Parallel (DP=2): Gradient AllReduce across replicas
    - Tensor Parallel (TP=2): Weight sharding within each replica
    - Pipeline Parallel (PP=2): Model split into 2 stages

    Args:
        hub_endpoint: Hub gRPC endpoint.
        checkpoint_dir: Directory for checkpoint storage.
    """
    logger.info("=== User 3D Parallel Training Loop (High-Level API) ===")

    # -------------------------------------------------------------------------
    # Step 1: Initialize disTensor
    # -------------------------------------------------------------------------
    if not ds.is_initialized():
        ds.init(mode="sandbox", api_key="dst_test_sandbox_key_for_testing")

    # -------------------------------------------------------------------------
    # Step 2: Create model
    # For 3D parallelism with PP=2, we need at least 2 layers
    # hidden_size must be divisible by tp_degree
    # -------------------------------------------------------------------------
    model = ToyTransformer(vocab_size=128, hidden_size=64, num_layers=4)
    logger.info(f"Created model with {sum(p.numel() for p in model.parameters()):,} parameters")

    # -------------------------------------------------------------------------
    # Step 3: Configure 3D parallelism
    # Total workers = DP * TP * PP = 2 * 2 * 2 = 8
    # -------------------------------------------------------------------------
    config = ParallelConfig(
        data_parallel=2,  # 2 data-parallel replicas
        tensor_parallel=2,  # 2-way tensor sharding per replica
        pipeline_parallel=2,  # 2 pipeline stages
    )
    logger.info(
        f"3D Parallel Config: DP={config.data_parallel}, "
        f"TP={config.tensor_parallel}, PP={config.pipeline_parallel}, "
        f"total_workers={config.total_workers}"
    )

    # -------------------------------------------------------------------------
    # Step 4: Run pre-flight mesh analysis
    # -------------------------------------------------------------------------
    run_preflight(
        model=model,
        parallel_config=config,
        total_samples=256,
        global_batch_size=64,
        epochs=2,
    )

    # -------------------------------------------------------------------------
    # Step 5: Build stage mapping for pipeline parallelism
    # With PP=2, the model is split into 2 stages:
    #   Stage 0: embed, layers.0, layers.1
    #   Stage 1: layers.2, layers.3, head
    # -------------------------------------------------------------------------
    stage_mapping = build_stage_mapping(model, pp_degree=config.pipeline_parallel)
    logger.info("Pipeline Stage Mapping:")
    for stage_id, layers in stage_mapping.stages.items():
        logger.info(f"  Stage {stage_id}: {layers}")

    # -------------------------------------------------------------------------
    # Step 6: Build tensor parallel specification
    # Defines which weights are sharded across TP ranks
    # -------------------------------------------------------------------------
    tp_spec = build_tp_spec(model, tp_degree=config.tensor_parallel)
    logger.info("TensorParallelSpec:")
    for name, strategy in tp_spec.specs.items():
        logger.info(f"  {name}: {strategy}")

    # -------------------------------------------------------------------------
    # Step 7: Create DistributedModel with full 3D config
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
    # Step 8: Create data loader
    # With DP=2, batches are split across 2 data-parallel replicas
    # -------------------------------------------------------------------------
    source = SyntheticSource(
        total_samples=256,
        seq_len=16,
        vocab_size=128,
        seed=42,
    )
    loader = DataLoader(
        source=source,
        global_batch_size=64,  # Larger batch for 3D parallelism
        micro_batch_size=8,
        dp_degree=config.data_parallel,
        shuffle=False,
        prefetch_batches=0,
        num_workers=0,
    )

    # -------------------------------------------------------------------------
    # Step 9: Create trainer and run
    # -------------------------------------------------------------------------
    trainer = Trainer(
        model=dist_model,
        optimizer=dist_optimizer,
        hub_endpoint=hub_endpoint,
        micro_batch_size=8,
        gradient_accumulation_steps=1,
    )

    result = trainer.run(loader, epochs=2)

    logger.info(
        f"High-level 3D training complete: "
        f"final_loss={result.final_loss:.4f}, "
        f"steps={result.total_steps}, "
        f"elapsed={result.elapsed_seconds:.1f}s"
    )

    # Save checkpoint for verification
    ckpt_path = f"{checkpoint_dir}/user_loop_3d"
    trainer.save_checkpoint(ckpt_path)
    logger.info(f"Saved 3D checkpoint to {ckpt_path}")

    assert result.total_steps > 0, "No training steps completed"


def run_explicit(hub_endpoint: str, checkpoint_dir: str) -> None:  # noqa: ARG001
    """Run 3D parallel training using the explicit train_step() API.

    Shows the advanced pattern with full control over:
    - Stage mapping configuration
    - Tensor parallel specification
    - Step-by-step training with detailed metrics

    Args:
        hub_endpoint: Hub gRPC endpoint.
        checkpoint_dir: Directory for checkpoint storage (unused in explicit demo).
    """
    logger.info("=== User 3D Parallel Training Loop (Explicit API) ===")

    # -------------------------------------------------------------------------
    # Step 1: Initialize
    # -------------------------------------------------------------------------
    if not ds.is_initialized():
        ds.init(mode="sandbox", api_key="dst_test_sandbox_key_for_testing")

    # -------------------------------------------------------------------------
    # Step 2: Create model with enough layers for PP=2
    # -------------------------------------------------------------------------
    model = ToyTransformer(vocab_size=128, hidden_size=64, num_layers=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # -------------------------------------------------------------------------
    # Step 3: Full 3D configuration
    # -------------------------------------------------------------------------
    config = ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)

    # -------------------------------------------------------------------------
    # Step 3b: Run pre-flight mesh analysis
    # -------------------------------------------------------------------------
    run_preflight(
        model=model,
        parallel_config=config,
        total_samples=256,
        global_batch_size=64,
        epochs=2,
    )

    # Stage mapping for pipeline parallelism
    stage_mapping = build_stage_mapping(model, pp_degree=2)

    # TP spec for tensor sharding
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
    source = SyntheticSource(total_samples=256, seq_len=16, vocab_size=128, seed=42)
    loader = DataLoader(
        source=source,
        global_batch_size=64,
        micro_batch_size=8,
        dp_degree=config.data_parallel,
        shuffle=False,
        prefetch_batches=0,
        num_workers=0,
    )

    # -------------------------------------------------------------------------
    # Step 6: Manual training loop with detailed logging
    # 3D parallelism involves complex coordination:
    #   - PP: Forward/backward across stages
    #   - TP: AllReduce within each stage
    #   - DP: AllReduce across replicas
    # -------------------------------------------------------------------------
    num_epochs = 2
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

            # Configure loss with label smoothing for better generalization
            # Loss is computed on the LAST pipeline stage only
            loss_config = LossConfig(label_smoothing=0.1)
            result = trainer.train_step(inputs, labels, loss_config=loss_config)
            losses.append(result.loss)

            if result.step % log_interval == 0:
                logger.info(
                    f"  Step {result.step}: "
                    f"loss={result.loss:.4f}, "
                    f"grad_norm={result.grad_norm:.4f}, "
                    f"forward={result.forward_ms:.1f}ms, "
                    f"backward={result.backward_ms:.1f}ms"
                )

        logger.info(f"Epoch {epoch + 1} complete")

    logger.info(
        f"Explicit 3D training complete: final_loss={losses[-1]:.4f}, total_steps={len(losses)}"
    )

    assert len(losses) > 0, "No training steps completed"


def run(hub_endpoint: str, checkpoint_dir: str) -> None:
    """Run both high-level and explicit 3D demonstrations.

    Args:
        hub_endpoint: Hub gRPC endpoint.
        checkpoint_dir: Directory for checkpoint storage.
    """
    logger.info("=" * 60)
    logger.info("User Training Loop - Full 3D Parallelism (DP=2, TP=2, PP=2)")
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
        scenario_name="user_loop_3d",
    )

    ds.reset()

    logger.info("=" * 60)
    logger.info("User 3D scenario complete!")
    logger.info("=" * 60)
