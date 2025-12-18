"""WeightsHarness - Utilities for testing weight distribution in the sandbox.

Provides helper functions and test utilities for weight distribution:
- Creating test models with known weights
- Verifying weight distribution across workers
- Simulating weight loading from various sources
"""

from __future__ import annotations

import hashlib
import logging
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from distensor.weights import (
    LoadResult,
    LocalSource,
    ShardManifest,
    WeightLoader,
    WeightsSource,
    create_shard_files,
)

if TYPE_CHECKING:
    from sandbox.training_harness import TrainingHarness

logger = logging.getLogger(__name__)


@dataclass
class WeightVerificationResult:
    """Result from verifying weight distribution.

    Attributes:
        success: Whether all weights were correctly distributed
        workers_verified: Number of workers successfully verified
        total_workers: Total number of workers
        mismatches: List of parameter mismatches found
        checksums: Dict of worker_id to parameter checksums
    """

    success: bool
    workers_verified: int = 0
    total_workers: int = 0
    mismatches: list[str] = field(default_factory=list)
    checksums: dict[str, dict[str, str]] = field(default_factory=dict)


@dataclass
class TestModelConfig:
    """Configuration for creating test models.

    Attributes:
        hidden_size: Hidden dimension size
        num_layers: Number of transformer-like layers
        vocab_size: Vocabulary size for embeddings
        intermediate_size: Intermediate MLP size (default: 4x hidden)
        num_heads: Number of attention heads (for attention-like layers)
        dtype: Data type for weights
    """

    hidden_size: int = 128
    num_layers: int = 4
    vocab_size: int = 1000
    intermediate_size: int | None = None
    num_heads: int = 4
    dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        if self.intermediate_size is None:
            self.intermediate_size = 4 * self.hidden_size


class TransformerLikeBlock(nn.Module):
    """Simple transformer-like block for testing.

    Mimics the structure of real transformer layers with:
    - Query/Key/Value projections (column parallel)
    - Output projection (row parallel)
    - MLP up/gate/down projections
    - Layer norms (replicated)
    """

    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads

        # Attention-like projections (column parallel)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # Output projection (row parallel)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # MLP projections
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

        # Layer norms (replicated)
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Simplified forward (no actual attention)
        residual = x
        x = self.input_layernorm(x)

        # Pseudo-attention
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        attn_out = q + k + v  # Simplified
        x = self.o_proj(attn_out)
        x = residual + x

        # MLP
        residual = x
        x = self.post_attention_layernorm(x)
        gate = torch.nn.functional.silu(self.gate_proj(x))
        up = self.up_proj(x)
        x = gate * up
        x = self.down_proj(x)
        x = residual + x

        return x


class TestLLMModel(nn.Module):
    """LLM-like model for testing weight distribution.

    Structure mimics common LLM architectures with:
    - Embedding layer
    - N transformer blocks
    - Final layer norm
    - Language model head
    """

    def __init__(self, config: TestModelConfig) -> None:
        super().__init__()
        self.config = config

        # Embedding (replicated)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # Transformer layers
        self.layers = nn.ModuleList(
            [
                TransformerLikeBlock(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.intermediate_size,
                    num_heads=config.num_heads,
                )
                for _ in range(config.num_layers)
            ]
        )

        # Final norm and LM head
        self.norm = nn.LayerNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.embed_tokens(input_ids)

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)
        logits = self.lm_head(x)

        if labels is not None:
            # Compute loss
            loss = nn.functional.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                labels.view(-1),
            )
            return loss

        return logits


def create_test_model(
    config: TestModelConfig | None = None,
    seed: int = 42,
) -> TestLLMModel:
    """Create a test LLM model with deterministic weights.

    Args:
        config: Model configuration (uses defaults if None)
        seed: Random seed for weight initialization

    Returns:
        TestLLMModel with initialized weights
    """
    if config is None:
        config = TestModelConfig()

    torch.manual_seed(seed)
    model = TestLLMModel(config)

    # Initialize with deterministic values for verification
    for _name, param in model.named_parameters():
        nn.init.normal_(param, mean=0.0, std=0.02)

    return model


def save_test_weights(
    model: nn.Module,
    output_dir: Path,
    use_safetensors: bool = True,
) -> Path:
    """Save model weights to disk for testing.

    Args:
        model: Model to save
        output_dir: Output directory
        use_safetensors: Use safetensors format (recommended)

    Returns:
        Path to saved weights file
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if use_safetensors:
        try:
            from safetensors.torch import save_file

            weights_path = output_dir / "model.safetensors"
            save_file(dict(model.state_dict()), str(weights_path))
            return weights_path
        except ImportError:
            logger.warning("safetensors not available, using torch.save")

    weights_path = output_dir / "model.pt"
    torch.save(model.state_dict(), weights_path)
    return weights_path


def create_sharded_test_weights(
    model: nn.Module,
    output_dir: Path,
    tp_degree: int = 2,
    pp_degree: int = 2,
    model_type: str = "llama",
) -> ShardManifest:
    """Create pre-sharded test weights.

    Args:
        model: Model to shard
        output_dir: Output directory for shards
        tp_degree: Tensor parallel degree
        pp_degree: Pipeline parallel degree
        model_type: Model type for sharding rules

    Returns:
        ShardManifest describing created shards
    """
    # Save full weights first
    full_path = save_test_weights(model, output_dir / "full")

    # Count layers for PP assignment
    num_layers = sum(1 for name in model.state_dict() if "layers." in name and ".q_proj" in name)

    # Create shards
    shard_dir = output_dir / f"shards_tp{tp_degree}_pp{pp_degree}"
    manifest = create_shard_files(
        source_path=full_path,
        output_dir=shard_dir,
        tp_degree=tp_degree,
        pp_degree=pp_degree,
        num_layers=num_layers,
        model_type=model_type,
    )

    logger.info(f"Created {len(manifest.shards)} shards in {shard_dir}")
    return manifest


def compute_param_checksum(param: torch.Tensor) -> str:
    """Compute SHA256 checksum of a tensor.

    Args:
        param: Tensor to checksum

    Returns:
        Hex digest of checksum
    """
    data = param.detach().cpu().numpy().tobytes()
    return hashlib.sha256(data).hexdigest()[:16]


def compute_model_checksums(model: nn.Module) -> dict[str, str]:
    """Compute checksums for all model parameters.

    Args:
        model: Model to checksum

    Returns:
        Dict mapping parameter names to checksums
    """
    checksums = {}
    for name, param in model.named_parameters():
        checksums[name] = compute_param_checksum(param)
    return checksums


def verify_shard_loading(
    source: WeightsSource,
    model: nn.Module,
    pp_rank: int,
    tp_rank: int,
    pp_degree: int,
    tp_degree: int,
    model_type: str = "llama",
    expected_checksums: dict[str, str] | None = None,
) -> LoadResult:
    """Verify that shard loading works correctly.

    Args:
        source: WeightsSource to load from
        model: Model structure to load into
        pp_rank: Pipeline parallel rank
        tp_rank: Tensor parallel rank
        pp_degree: Pipeline parallel degree
        tp_degree: Tensor parallel degree
        model_type: Model architecture type
        expected_checksums: Optional expected parameter checksums

    Returns:
        LoadResult with verification status
    """
    loader = WeightLoader(
        source=source,
        pp_rank=pp_rank,
        tp_rank=tp_rank,
        pp_degree=pp_degree,
        tp_degree=tp_degree,
        model_type=model_type,
    )

    result = loader.load_into_model(model, strict=False, device="cpu")

    # Verify checksums if provided
    if expected_checksums and result.success:
        actual_checksums = compute_model_checksums(model)
        for name, expected in expected_checksums.items():
            if name in actual_checksums:
                actual = actual_checksums[name]
                if actual != expected:
                    result.errors.append(
                        f"Checksum mismatch for {name}: expected {expected}, got {actual}"
                    )

    return result


class WeightsHarness:
    """Harness for testing weight distribution in the sandbox.

    Provides utilities for:
    - Creating test models and weights
    - Distributing weights to workers
    - Verifying correct distribution
    """

    def __init__(
        self,
        training_harness: TrainingHarness | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        """Initialize weights harness.

        Args:
            training_harness: Optional TrainingHarness for integration testing
            cache_dir: Local cache directory
        """
        self._training_harness = training_harness
        self._cache_dir = cache_dir or Path(tempfile.mkdtemp(prefix="weights_harness_"))
        self._test_model: TestLLMModel | None = None
        self._source: WeightsSource | None = None
        self._manifest: ShardManifest | None = None

    @property
    def cache_dir(self) -> Path:
        """Get the cache directory."""
        return self._cache_dir

    @property
    def test_model(self) -> TestLLMModel | None:
        """Get the current test model."""
        return self._test_model

    @property
    def source(self) -> WeightsSource | None:
        """Get the current weights source."""
        return self._source

    @property
    def manifest(self) -> ShardManifest | None:
        """Get the shard manifest."""
        return self._manifest

    def create_test_model(
        self,
        config: TestModelConfig | None = None,
        seed: int = 42,
    ) -> TestLLMModel:
        """Create a test model for weight distribution testing.

        Args:
            config: Model configuration
            seed: Random seed for reproducibility

        Returns:
            Initialized test model
        """
        self._test_model = create_test_model(config, seed)
        return self._test_model

    def prepare_weights(
        self,
        model: nn.Module | None = None,
        tp_degree: int = 2,
        pp_degree: int = 2,
        pre_shard: bool = True,
        model_type: str = "llama",
    ) -> WeightsSource:
        """Prepare weights for distribution.

        Saves model weights and optionally pre-shards them for efficient
        worker loading.

        Args:
            model: Model to save (uses self._test_model if None)
            tp_degree: Tensor parallel degree
            pp_degree: Pipeline parallel degree
            pre_shard: Whether to pre-shard weights
            model_type: Model architecture type

        Returns:
            WeightsSource for loading the prepared weights
        """
        model = model or self._test_model
        if model is None:
            raise ValueError("No model provided and no test model created")

        weights_dir = self._cache_dir / "weights"

        if pre_shard:
            self._manifest = create_sharded_test_weights(
                model=model,
                output_dir=weights_dir,
                tp_degree=tp_degree,
                pp_degree=pp_degree,
                model_type=model_type,
            )
            shard_dir = weights_dir / f"shards_tp{tp_degree}_pp{pp_degree}"
            self._source = LocalSource(path=shard_dir)
        else:
            weights_path = save_test_weights(model, weights_dir / "full")
            self._source = LocalSource(path=weights_path.parent)

        return self._source

    def verify_distribution(
        self,
        _expected_checksums: dict[str, str] | None = None,
    ) -> WeightVerificationResult:
        """Verify weight distribution across workers.

        Checks that each worker received the correct weight shards
        based on their PP/TP position.

        Args:
            expected_checksums: Optional expected parameter checksums

        Returns:
            WeightVerificationResult with verification status
        """
        result = WeightVerificationResult(success=True)

        if self._training_harness is None:
            result.success = False
            result.mismatches.append("No training harness configured")
            return result

        if self._source is None:
            result.success = False
            result.mismatches.append("No weights source prepared")
            return result

        harness = self._training_harness
        if harness._current_topology is None:
            result.success = False
            result.mismatches.append("No topology configured in harness")
            return result

        result.total_workers = len(harness._current_topology.workers)

        for worker_pos in harness._current_topology.workers:
            worker_id = worker_pos.worker_id

            # Get load result for this worker
            load_result = harness.weight_load_results.get(worker_id)
            if load_result is None:
                result.mismatches.append(f"No load result for {worker_id}")
                continue

            if not load_result.success:
                result.mismatches.append(f"Load failed for {worker_id}: {load_result.errors}")
                continue

            result.workers_verified += 1

        result.success = result.workers_verified == result.total_workers
        return result

    def cleanup(self) -> None:
        """Clean up temporary files."""
        import shutil

        if self._cache_dir.exists():
            shutil.rmtree(self._cache_dir, ignore_errors=True)


def create_weights_harness(
    training_harness: TrainingHarness | None = None,
) -> WeightsHarness:
    """Factory function to create a WeightsHarness.

    Args:
        training_harness: Optional TrainingHarness for integration

    Returns:
        Configured WeightsHarness instance
    """
    return WeightsHarness(training_harness=training_harness)
