"""Distributed optimizer module for gradient sync and state management.

This module provides the DistributedOptimizer wrapper that coordinates
gradient synchronization across data-parallel replicas and manages
optimizer state for checkpointing.

Example:
    Basic usage with DistributedModel:

    >>> import torch
    >>> import torch.nn as nn
    >>> from distensor.nn import DistributedModel, StageMapping
    >>> from distensor.core.config import ParallelConfig
    >>> from distensor.optim import DistributedOptimizer
    >>>
    >>> # Setup model
    >>> model = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 10))
    >>> config = ParallelConfig(data_parallel=4, pipeline_parallel=2)
    >>> mapping = StageMapping.from_dict({0: ["0", "1"], 1: ["2"]})
    >>> dist_model = DistributedModel(model, config, mapping)
    >>>
    >>> # Setup optimizer
    >>> base_opt = torch.optim.AdamW(dist_model.parameters(), lr=1e-4)
    >>> optimizer = DistributedOptimizer(
    ...     base_optimizer=base_opt,
    ...     model=dist_model,
    ...     grad_clip=1.0,
    ... )
    >>>
    >>> # Training loop
    >>> for batch, labels in dataloader:
    ...     optimizer.zero_grad()
    ...     result = dist_model.forward_backward(batch, labels)
    ...     optimizer.step()
    ...     print(f"Loss: {result.loss:.4f}")

    With LR scheduler:

    >>> from distensor.optim import create_warmup_cosine_lr
    >>> scheduler = create_warmup_cosine_lr(
    ...     optimizer,
    ...     warmup_steps=1000,
    ...     total_steps=10000,
    ... )
    >>> # Call scheduler.step() after each optimizer step
"""

from distensor.optim.clipping import (
    ClipType,
    check_grad_health,
    clip_grad_norm,
    clip_grad_value,
    compute_global_grad_norm,
    compute_grad_norm,
)
from distensor.optim.distributed import DistributedOptimizer
from distensor.optim.grad_sync import (
    GradientBucket,
    GradientSynchronizer,
    SyncStats,
    create_dp_context,
)
from distensor.optim.schedulers import (
    DistributedLRScheduler,
    create_cosine_annealing_lr,
    create_linear_warmup_lr,
    create_one_cycle_lr,
    create_step_lr,
    create_warmup_cosine_lr,
)
from distensor.optim.state_dict import (
    DistributedOptimizerState,
    OptimizerStateMetadata,
    build_param_id_mapping,
    estimate_optimizer_state_size,
    extract_state_dict,
    restore_state_dict,
)
from distensor.optim.zero3 import (
    ParamShardSpec,
    Zero3ShardHandle,
    create_zero3_handle,
)

__all__ = [
    "ClipType",
    "DistributedLRScheduler",
    "DistributedOptimizer",
    "DistributedOptimizerState",
    "GradientBucket",
    "GradientSynchronizer",
    "OptimizerStateMetadata",
    "ParamShardSpec",
    "SyncStats",
    "Zero3ShardHandle",
    "build_param_id_mapping",
    "check_grad_health",
    "clip_grad_norm",
    "clip_grad_value",
    "compute_global_grad_norm",
    "compute_grad_norm",
    "create_cosine_annealing_lr",
    "create_dp_context",
    "create_linear_warmup_lr",
    "create_one_cycle_lr",
    "create_step_lr",
    "create_warmup_cosine_lr",
    "create_zero3_handle",
    "estimate_optimizer_state_size",
    "extract_state_dict",
    "restore_state_dict",
]
