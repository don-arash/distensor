"""Training orchestration module for distributed training.

This module provides the high-level training API that orchestrates
distributed training across worker nodes:

- **Trainer**: Main orchestration class for distributed training
- **PipelineScheduler**: Executes pipeline parallel schedules
- **LabelDistributor**: Streams labels to last-stage workers
- **TrainingCallback**: Hook interface for training events

Example:
    Basic usage with Trainer:

    >>> import distensor as ds
    >>> from distensor.training import Trainer
    >>>
    >>> ds.init(mode="local_workers")
    >>>
    >>> # Configure model
    >>> model = YourModel()
    >>> config = ds.ParallelConfig(data_parallel=4, pipeline_parallel=2)
    >>> mapping = ds.StageMapping.from_dict({0: [...], 1: [...]})
    >>> dist_model = ds.nn.DistributedModel(model, config, mapping)
    >>>
    >>> # Create optimizer
    >>> optimizer = ds.optim.DistributedOptimizer(
    ...     torch.optim.AdamW(dist_model.parameters()),
    ...     model=dist_model,
    ... )
    >>>
    >>> # Train with high-level API
    >>> trainer = Trainer(
    ...     model=dist_model,
    ...     optimizer=optimizer,
    ...     hub_endpoint="localhost:50051",
    ... )
    >>> result = trainer.run(loader, epochs=10)

    Low-level step-by-step training:

    >>> for batch in loader:
    ...     step_result = trainer.train_step(batch["input_ids"], batch["labels"])
    ...     print(f"Loss: {step_result.loss:.4f}")

    Using the default loss config:

    >>> from distensor.training import DEFAULT_LOSS_CONFIG
    >>> DEFAULT_LOSS_CONFIG.loss_type
    'cross_entropy'
"""

from distensor.training.cloud_progress import CloudProgressCallback
from distensor.training.compiler import compile_execution_plan, topology_from_assignment
from distensor.training.flops import flops_per_step
from distensor.training.hooks import (
    EarlyStoppingCallback,
    LoggingCallback,
    TrainingCallback,
)
from distensor.training.label_dist import LabelDistributor
from distensor.training.loss import (
    DEFAULT_LOSS_CONFIG,
    LossConfig,
    compute_loss,
    create_loss_fn,
    get_registered_losses,
    is_loss_registered,
    register_loss,
    register_loss_fn,
)
from distensor.training.plan import (
    AlgorithmSelection,
    ExecutionPlan,
    PlanInvariants,
    PPBoundarySemantics,
)
from distensor.training.scheduler import MicroBatchResult, PipelineScheduler, ScheduleType
from distensor.training.shard_loader import (
    ShardLoader,
    ShardLoadResult,
    ShardMetadata,
    extract_optimizer_config,
)
from distensor.training.trainer import StepResult, Trainer, TrainingResult

__all__ = [
    "DEFAULT_LOSS_CONFIG",
    "AlgorithmSelection",
    "CloudProgressCallback",
    "EarlyStoppingCallback",
    "ExecutionPlan",
    "LabelDistributor",
    "LoggingCallback",
    "LossConfig",
    "MicroBatchResult",
    "PPBoundarySemantics",
    "PipelineScheduler",
    "PlanInvariants",
    "ScheduleType",
    "ShardLoadResult",
    "ShardLoader",
    "ShardMetadata",
    "StepResult",
    "Trainer",
    "TrainingCallback",
    "TrainingResult",
    "compile_execution_plan",
    "compute_loss",
    "create_loss_fn",
    "extract_optimizer_config",
    "flops_per_step",
    "get_registered_losses",
    "is_loss_registered",
    "register_loss",
    "register_loss_fn",
    "topology_from_assignment",
]
