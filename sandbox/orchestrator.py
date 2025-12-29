"""Lightweight orchestrator using production modules.

This orchestrator uses the real Trainer, DistributedModel, DataLoader, and
DistributedCheckpointer to run training scenarios in the Docker sandbox.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from distensor.checkpoint import DistributedCheckpointer, LocalStorage
from distensor.core.config import ParallelConfig
from distensor.data import DataLoader, SyntheticSource
from distensor.nn import DistributedModel
from distensor.optim import DistributedOptimizer
from distensor.training import Trainer, TrainingResult
from sandbox.models import ToyTransformer, build_stage_mapping, build_tp_spec

if TYPE_CHECKING:
    from distensor.checkpoint import CheckpointManifest

logger = logging.getLogger(__name__)


class SandboxOrchestrator:
    """Lightweight orchestrator for sandbox training scenarios.

    Uses production modules (Trainer, DistributedModel, etc.) to run
    distributed training against Docker worker containers.

    Args:
        hub_endpoint: Hub gRPC endpoint (e.g., "coordinator:50051").
        checkpoint_dir: Directory for checkpoint storage.

    Example:
        >>> orch = SandboxOrchestrator("coordinator:50051", "/checkpoints")
        >>> config = ParallelConfig(data_parallel=2, tensor_parallel=1, pipeline_parallel=1)
        >>> result = orch.run_training(config, epochs=2)
        >>> print(f"Final loss: {result.final_loss}")
    """

    def __init__(
        self,
        hub_endpoint: str,
        checkpoint_dir: str,
        *,
        vocab_size: int = 128,
        hidden_size: int = 64,
        num_layers: int = 2,
    ) -> None:
        self.hub_endpoint = hub_endpoint
        self.checkpoint_dir = Path(checkpoint_dir)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Ensure checkpoint directory exists
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def run_training(
        self,
        parallel_config: ParallelConfig,
        *,
        epochs: int = 1,
        global_batch_size: int = 32,
        micro_batch_size: int = 8,
        total_samples: int = 256,
        learning_rate: float = 1e-3,
        checkpoint_every: int = 0,
        scenario_name: str = "default",
    ) -> TrainingResult:
        """Run a training scenario with the given parallelism configuration.

        Args:
            parallel_config: DP/TP/PP configuration.
            epochs: Number of training epochs.
            global_batch_size: Total samples per optimization step.
            micro_batch_size: Samples per forward pass.
            total_samples: Total samples in synthetic dataset.
            learning_rate: Optimizer learning rate.
            checkpoint_every: Save checkpoint every N epochs (0 to disable).
            scenario_name: Name for checkpoint subdirectory.

        Returns:
            TrainingResult with loss history and metrics.
        """
        logger.info(
            f"Starting {scenario_name} scenario: "
            f"DP={parallel_config.data_parallel}, "
            f"TP={parallel_config.tensor_parallel}, "
            f"PP={parallel_config.pipeline_parallel}"
        )

        # 1. Build toy model
        model = ToyTransformer(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
        )

        # 2. Build stage mapping for pipeline parallelism
        stage_mapping = build_stage_mapping(model, parallel_config.pipeline_parallel)

        # 3. Build tensor parallel spec if needed
        tp_spec = None
        if parallel_config.tensor_parallel > 1:
            tp_spec = build_tp_spec(model, parallel_config.tensor_parallel)

        # 4. Create DistributedModel
        dist_model = DistributedModel(
            model=model,
            parallel_config=parallel_config,
            stage_mapping=stage_mapping,
            tensor_parallel_spec=tp_spec,
        )

        # 5. Create optimizer
        base_optimizer = torch.optim.AdamW(dist_model.parameters(), lr=learning_rate)
        optimizer = DistributedOptimizer(
            base_optimizer=base_optimizer,
            model=dist_model,
            grad_clip=1.0,
        )

        # 6. Create data loader with synthetic source
        source = SyntheticSource(
            total_samples=total_samples,
            seq_len=16,
            vocab_size=self.vocab_size,
            seed=42,
        )
        loader = DataLoader(
            source=source,
            global_batch_size=global_batch_size,
            micro_batch_size=micro_batch_size,
            dp_degree=parallel_config.data_parallel,
            shuffle=False,
            prefetch_batches=0,
            num_workers=0,
        )

        # 7. Create trainer
        trainer = Trainer(
            model=dist_model,
            optimizer=optimizer,
            hub_endpoint=self.hub_endpoint,
            micro_batch_size=micro_batch_size,
            gradient_accumulation_steps=1,
        )

        # 8. Run training
        result = trainer.fit(loader, epochs=epochs)

        logger.info(
            f"Training complete: final_loss={result.final_loss:.4f}, "
            f"steps={result.total_steps}, elapsed={result.elapsed_seconds:.1f}s"
        )

        # 9. Save checkpoint if requested
        if checkpoint_every > 0:
            ckpt_path = self.checkpoint_dir / scenario_name
            manifest = self._save_checkpoint(trainer, ckpt_path)
            num_shards = len(manifest.shard_files) if manifest.shard_files else 0
            logger.info(f"Saved checkpoint to {ckpt_path}: {num_shards} shards")

        return result

    def _save_checkpoint(
        self,
        trainer: Trainer,
        checkpoint_path: Path,
    ) -> CheckpointManifest:
        """Save a distributed checkpoint.

        Args:
            trainer: Trainer instance with model and optimizer.
            checkpoint_path: Directory for checkpoint files.

        Returns:
            CheckpointManifest describing saved checkpoint.
        """
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        # Use DistributedCheckpointer for proper shard handling
        storage = LocalStorage(str(checkpoint_path))
        checkpointer = DistributedCheckpointer(storage)

        result = checkpointer.save_local(
            model=trainer._model,
            optimizer=trainer._optimizer,
            checkpoint_dir=".",
            step=trainer.current_step,
        )

        if not result.success:
            logger.error(f"Checkpoint save failed: {result.failed_shards}")

        return result.manifest

    def verify_checkpoint(self, scenario_name: str) -> bool:
        """Verify a checkpoint can be loaded.

        Args:
            scenario_name: Name of checkpoint subdirectory.

        Returns:
            True if checkpoint loads successfully.
        """
        ckpt_path = self.checkpoint_dir / scenario_name
        if not ckpt_path.exists():
            logger.error(f"Checkpoint not found: {ckpt_path}")
            return False

        try:
            from distensor.checkpoint import load_checkpoint

            # Create a fresh model to load into
            model = ToyTransformer(
                vocab_size=self.vocab_size,
                hidden_size=self.hidden_size,
                num_layers=self.num_layers,
            )
            config = ParallelConfig(data_parallel=1, tensor_parallel=1, pipeline_parallel=1)
            stage_mapping = build_stage_mapping(model, 1)
            dist_model = DistributedModel(model, config, stage_mapping)

            base_opt = torch.optim.AdamW(dist_model.parameters(), lr=1e-3)
            optimizer = DistributedOptimizer(base_opt, model=dist_model)

            load_checkpoint(
                model=dist_model,
                optimizer=optimizer,
                path=str(ckpt_path),
            )
            logger.info(f"Checkpoint verification passed: {ckpt_path}")
            return True

        except Exception as e:
            logger.error(f"Checkpoint verification failed: {e}")
            return False

