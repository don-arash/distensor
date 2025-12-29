"""Toy model definitions for sandbox scenarios.

Provides simple models and helper functions for building stage mappings
and tensor parallel specifications.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from distensor.nn.sharding import Replicate, Shard, StageMapping, TensorParallelSpec


class ToyTransformer(nn.Module):
    """Simple transformer-like model for testing distributed training.

    A minimal model with embedding, linear layers, and output head that
    exercises the key operations in distributed training.

    Layers alternate between column-parallel (with bias) and row-parallel
    (without bias) to exercise both AllGather and AllReduce TP sync:
    - Even layers (0, 2, ...): column-parallel, has bias → AllGather after
    - Odd layers (1, 3, ...): row-parallel, no bias → AllReduce after

    Args:
        vocab_size: Vocabulary size for embedding.
        hidden_size: Hidden dimension size.
        num_layers: Number of linear layers (should be even for balanced TP).

    Example:
        >>> model = ToyTransformer(vocab_size=128, hidden_size=64, num_layers=4)
        >>> x = torch.randint(0, 128, (4, 16))  # batch=4, seq_len=16
        >>> logits = model(x)  # (4, 16, 128)
    """

    def __init__(
        self,
        vocab_size: int = 128,
        hidden_size: int = 64,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.embed = nn.Embedding(vocab_size, hidden_size)
        # Alternating column-parallel (bias=True) and row-parallel (bias=False)
        layers = []
        for i in range(num_layers):
            # Even layers: column-parallel (with bias) → AllGather
            # Odd layers: row-parallel (no bias) → AllReduce
            has_bias = (i % 2 == 0)
            layers.append(nn.Linear(hidden_size, hidden_size, bias=has_bias))
        self.layers = nn.ModuleList(layers)
        # Head: row-parallel (no bias) → AllReduce ensures replicated output for loss
        self.head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input token IDs of shape (batch, seq_len).

        Returns:
            Logits of shape (batch, seq_len, vocab_size).
        """
        x = self.embed(x)
        for layer in self.layers:
            x = F.relu(layer(x))
        return self.head(x)


def build_stage_mapping(model: nn.Module, pp_degree: int) -> StageMapping:
    """Build a stage mapping that partitions model into pipeline stages.

    Distributes model layers across pipeline stages as evenly as possible.
    For ToyTransformer, puts embed in first stage and head in last stage.

    Args:
        model: PyTorch model to partition.
        pp_degree: Number of pipeline stages.

    Returns:
        StageMapping for the model.

    Example:
        >>> model = ToyTransformer(num_layers=4)
        >>> mapping = build_stage_mapping(model, pp_degree=2)
        >>> # Stage 0: embed, layers.0, layers.1
        >>> # Stage 1: layers.2, layers.3, head
    """
    # For ToyTransformer, always use the specialized builder
    if isinstance(model, ToyTransformer):
        return _build_toy_transformer_stages(model, pp_degree)

    if pp_degree == 1:
        # All modules in single stage - use top-level children
        children = [name for name, _ in model.named_children()]
        return StageMapping.from_dict({0: children})

    # Generic fallback: split children evenly
    children = list(model.named_children())
    num_children = len(children)
    per_stage = max(1, num_children // pp_degree)

    stages: dict[int, list[str]] = {}
    for stage_id in range(pp_degree):
        start = stage_id * per_stage
        if stage_id == pp_degree - 1:
            # Last stage gets remainder
            stage_children = [name for name, _ in children[start:]]
        else:
            stage_children = [name for name, _ in children[start : start + per_stage]]
        stages[stage_id] = stage_children

    return StageMapping.from_dict(stages)


def _build_toy_transformer_stages(model: ToyTransformer, pp_degree: int) -> StageMapping:
    """Build stage mapping specifically for ToyTransformer.

    Args:
        model: ToyTransformer instance.
        pp_degree: Number of pipeline stages.

    Returns:
        StageMapping with embed in first stage, head in last.
    """
    num_layers = model.num_layers

    if pp_degree == 1:
        # All modules in single stage (include 'layers' container)
        all_modules = ["embed", "layers"] + [f"layers.{i}" for i in range(num_layers)] + ["head"]
        return StageMapping.from_dict({0: all_modules})

    if pp_degree == 2:
        # Stage 0: embed + layers container + first half of layers
        # Stage 1: second half of layers + head
        mid = num_layers // 2
        stage0 = ["embed", "layers"] + [f"layers.{i}" for i in range(mid)]
        stage1 = [f"layers.{i}" for i in range(mid, num_layers)] + ["head"]
        return StageMapping.from_dict({0: stage0, 1: stage1})

    # General case: distribute layers across middle stages
    # Stage 0 always has embed + layers container, last stage always has head
    layers_per_stage = num_layers // pp_degree
    remainder = num_layers % pp_degree

    stages: dict[int, list[str]] = {}
    layer_idx = 0

    for stage_id in range(pp_degree):
        stage_modules: list[str] = []

        # First stage gets embed and layers container
        if stage_id == 0:
            stage_modules.extend(["embed", "layers"])

        # Distribute layers
        n_layers = layers_per_stage + (1 if stage_id < remainder else 0)
        for _ in range(n_layers):
            if layer_idx < num_layers:
                stage_modules.append(f"layers.{layer_idx}")
                layer_idx += 1

        # Last stage gets head
        if stage_id == pp_degree - 1:
            stage_modules.append("head")

        stages[stage_id] = stage_modules

    return StageMapping.from_dict(stages)


def build_tp_spec(model: nn.Module, tp_degree: int) -> TensorParallelSpec:
    """Build tensor parallel specification for a model.

    For ToyTransformer, uses alternating column-parallel and row-parallel sharding:
    - Even layers: column-parallel (Shard dim=0) → AllGather after layer
    - Odd layers: row-parallel (Shard dim=1) → AllReduce after layer
    - Head: row-parallel → AllReduce ensures replicated output for loss

    Args:
        model: PyTorch model.
        tp_degree: Tensor parallel degree.

    Returns:
        TensorParallelSpec for the model.

    Example:
        >>> model = ToyTransformer()
        >>> spec = build_tp_spec(model, tp_degree=2)
    """
    if tp_degree == 1:
        # No sharding needed
        return TensorParallelSpec.from_dict({})

    # For ToyTransformer, use alternating column-parallel and row-parallel
    # This exercises both AllGather (after column-parallel) and AllReduce (after row-parallel)
    if isinstance(model, ToyTransformer):
        specs: dict[str, Shard | Replicate] = {}
        for i in range(model.num_layers):
            if i % 2 == 0:
                # Column-parallel: shard on output dimension (dim=0)
                # Weight: [out_features, in_features] -> [out_features/tp, in_features]
                # Output: [batch, seq, out_features] -> [batch, seq, out_features/tp]
                # Requires AllGather to reconstruct full output
                specs[f"layers.{i}.weight"] = Shard(dim=0)
                specs[f"layers.{i}.bias"] = Shard(dim=0)
            else:
                # Row-parallel: shard on input dimension (dim=1)
                # Weight: [out_features, in_features] -> [out_features, in_features/tp]
                # Each rank computes partial sum; AllReduce to get full output
                # Note: row-parallel layers have no bias (see ToyTransformer.__init__)
                specs[f"layers.{i}.weight"] = Shard(dim=1)
        # Head: column-parallel (takes replicated input from previous AllReduce)
        # AllGather at end produces replicated logits for identical loss across TP ranks
        specs["head.weight"] = Shard(dim=0)
        return TensorParallelSpec.from_dict(specs)

    # Generic fallback: find large linear layers to shard
    specs: dict[str, Shard | Replicate] = {}
    for name, param in model.named_parameters():
        if "weight" in name and param.dim() == 2:
            # Shard on output dimension if divisible by tp_degree
            if param.shape[0] % tp_degree == 0:
                specs[name] = Shard(dim=0)
            else:
                specs[name] = Replicate()
        elif "bias" in name:
            specs[name] = Replicate()

    return TensorParallelSpec.from_dict(specs)


class ToyStage0(nn.Module):
    """First pipeline stage for toy LM (embedding + projection).

    Used for explicit 2-stage pipeline testing.
    """

    def __init__(self, vocab_size: int = 128, hidden_size: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass through embedding and projection."""
        x = self.embed(input_ids)
        x = self.proj(x)
        return F.relu(x)


class ToyStage1(nn.Module):
    """Second pipeline stage for toy LM (output head).

    Used for explicit 2-stage pipeline testing.
    """

    def __init__(self, hidden_size: int = 64, vocab_size: int = 128) -> None:
        super().__init__()
        self.out = nn.Linear(hidden_size, vocab_size)

    def forward(self, activations: torch.Tensor) -> torch.Tensor:
        """Forward pass through output layer."""
        return self.out(activations)
