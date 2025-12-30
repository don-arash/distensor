"""Algorithm registries for distributed training.

This package provides pluggable algorithm implementations that compile into
the ExecutionPlan. Each algorithm family has its own registry:

- **pipeline**: Pipeline schedule algorithms (GPipe, 1F1B, Interleaved)
- **optimizer**: Optimizer/state distribution strategies (DP, ZeRO-1/2/3)
- **comm**: Communication algorithms (ring, tree, etc.)

The compiler selects algorithms from these registries based on ParallelConfig
and records the selections in the ExecutionPlan.

Example:
    >>> from distensor.training.algorithms import get_pipeline_compiler
    >>> compiler = get_pipeline_compiler("1f1b")
    >>> ops = compiler.compile(topology, num_microbatches=4)
"""

from distensor.training.algorithms.comm import (
    CommAlgorithm,
    get_comm_algorithm,
    list_comm_algorithms,
    register_comm_algorithm,
)
from distensor.training.algorithms.optimizer import (
    OptimizerStrategy,
    get_optimizer_strategy,
    list_optimizer_strategies,
    register_optimizer_strategy,
)
from distensor.training.algorithms.pipeline import (
    PipelineScheduleCompiler,
    get_pipeline_compiler,
    list_pipeline_schedules,
    register_pipeline_schedule,
)

__all__ = [
    "CommAlgorithm",
    "OptimizerStrategy",
    "PipelineScheduleCompiler",
    "get_comm_algorithm",
    "get_optimizer_strategy",
    "get_pipeline_compiler",
    "list_comm_algorithms",
    "list_optimizer_strategies",
    "list_pipeline_schedules",
    "register_comm_algorithm",
    "register_optimizer_strategy",
    "register_pipeline_schedule",
]
