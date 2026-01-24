"""Pipeline schedule algorithm registry.

Provides pluggable pipeline schedule algorithms that compile into op sequences.
Currently supports:
- gpipe: All forwards, then all backwards
- 1f1b: Interleaved one-forward-one-backward
- interleaved: Interleaved 1F1B with multiple chunks

This is Phase 0: registries only, no runtime behavior change.
The existing PipelineScheduler continues to execute schedules;
future phases will move scheduling logic into these compilers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from distensor.sync.groups import WorkerTopology


@dataclass
class PipelineOp:
    """Base class for pipeline operations.

    Future phases will define concrete op types:
    - ForwardOp
    - BackwardOp
    - SendActivationOp
    - RecvActivationOp
    - BarrierOp

    Example:
        >>> from distensor.training.algorithms.pipeline import PipelineOp
        >>> op = PipelineOp(op_type="forward", dp_rank=0, pp_stage=0, micro_batch_id=0)
        >>> op.op_type
        'forward'
    """

    op_type: str
    dp_rank: int
    pp_stage: int
    micro_batch_id: int


class PipelineScheduleCompiler(ABC):
    """Interface for pipeline schedule compilers.

    Compilers translate topology and microbatch count into a sequence of
    pipeline operations that the runtime executes.

    Example:
        >>> from distensor.training.algorithms.pipeline import PipelineScheduleCompiler
        >>> isinstance(PipelineScheduleCompiler, type)
        True
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical name of this schedule algorithm.

        Example:
            >>> from distensor.training.algorithms.pipeline import GPipeCompiler
            >>> GPipeCompiler().name
            'gpipe'
        """

    @abstractmethod
    def compile(
        self,
        topology: WorkerTopology,
        num_microbatches: int,
        dp_rank: int = 0,
    ) -> list[PipelineOp]:
        """Compile pipeline operations for a single DP replica.

        Args:
            topology: Worker topology.
            num_microbatches: Number of microbatches.
            dp_rank: Data parallel rank to compile for.

        Returns:
            Ordered list of pipeline operations.

        Example:
            >>> from distensor.core.config import ParallelConfig
            >>> from distensor.sync.groups import WorkerPosition, WorkerTopology
            >>> from distensor.training.algorithms.pipeline import GPipeCompiler
            >>> topology = WorkerTopology(
            ...     parallel_config=ParallelConfig(data_parallel=1, tensor_parallel=1, pipeline_parallel=1),
            ...     positions=(WorkerPosition(worker_id="w1", dp_rank=0, tp_rank=0, pp_stage=0),),
            ... )
            >>> ops = GPipeCompiler().compile(topology, num_microbatches=2, dp_rank=0)
            >>> len(ops) > 0
            True
        """


class GPipeCompiler(PipelineScheduleCompiler):
    """GPipe schedule: all forwards, then all backwards.

    Example:
        >>> from distensor.training.algorithms.pipeline import GPipeCompiler
        >>> GPipeCompiler().name
        'gpipe'
    """

    @property
    def name(self) -> str:
        return "gpipe"

    def compile(
        self,
        topology: WorkerTopology,
        num_microbatches: int,
        dp_rank: int = 0,
    ) -> list[PipelineOp]:
        """Compile GPipe schedule.

        GPipe processes all microbatches through forward passes first,
        then all backward passes in reverse order.

        Example:
            >>> from distensor.core.config import ParallelConfig
            >>> from distensor.sync.groups import WorkerPosition, WorkerTopology
            >>> from distensor.training.algorithms.pipeline import GPipeCompiler
            >>> topology = WorkerTopology(
            ...     parallel_config=ParallelConfig(data_parallel=1, tensor_parallel=1, pipeline_parallel=1),
            ...     positions=(WorkerPosition(worker_id="w1", dp_rank=0, tp_rank=0, pp_stage=0),),
            ... )
            >>> ops = GPipeCompiler().compile(topology, num_microbatches=1)
            >>> ops[0].op_type
            'forward'
        """
        pp_degree = topology.parallel_config.pipeline_parallel
        ops: list[PipelineOp] = []

        # All forwards: microbatch 0 through all stages, then microbatch 1, etc.
        for mb in range(num_microbatches):
            for stage in range(pp_degree):
                ops.append(
                    PipelineOp(
                        op_type="forward",
                        dp_rank=dp_rank,
                        pp_stage=stage,
                        micro_batch_id=mb,
                    )
                )

        # All backwards: last stage to first, last microbatch to first
        for mb in reversed(range(num_microbatches)):
            for stage in reversed(range(pp_degree)):
                ops.append(
                    PipelineOp(
                        op_type="backward",
                        dp_rank=dp_rank,
                        pp_stage=stage,
                        micro_batch_id=mb,
                    )
                )

        return ops


class OneFOneBCompiler(PipelineScheduleCompiler):
    """1F1B schedule: interleaved forward/backward.

    Example:
        >>> from distensor.training.algorithms.pipeline import OneFOneBCompiler
        >>> OneFOneBCompiler().name
        '1f1b'
    """

    @property
    def name(self) -> str:
        return "1f1b"

    def compile(
        self,
        topology: WorkerTopology,
        num_microbatches: int,
        dp_rank: int = 0,
    ) -> list[PipelineOp]:
        """Compile 1F1B schedule.

        1F1B alternates forward and backward passes to reduce memory footprint.
        This is a simplified version; full 1F1B requires more complex scheduling.

        Example:
            >>> from distensor.core.config import ParallelConfig
            >>> from distensor.sync.groups import WorkerPosition, WorkerTopology
            >>> from distensor.training.algorithms.pipeline import OneFOneBCompiler
            >>> topology = WorkerTopology(
            ...     parallel_config=ParallelConfig(data_parallel=1, tensor_parallel=1, pipeline_parallel=1),
            ...     positions=(WorkerPosition(worker_id="w1", dp_rank=0, tp_rank=0, pp_stage=0),),
            ... )
            >>> ops = OneFOneBCompiler().compile(topology, num_microbatches=1)
            >>> ops[-1].op_type
            'backward'
        """
        pp_degree = topology.parallel_config.pipeline_parallel
        ops: list[PipelineOp] = []

        # Warmup: fill pipeline with forwards
        warmup = min(pp_degree, num_microbatches)
        for mb in range(warmup):
            for stage in range(pp_degree):
                ops.append(
                    PipelineOp(
                        op_type="forward",
                        dp_rank=dp_rank,
                        pp_stage=stage,
                        micro_batch_id=mb,
                    )
                )

        # Steady state: 1F1B
        for mb in range(warmup, num_microbatches):
            # One forward
            for stage in range(pp_degree):
                ops.append(
                    PipelineOp(
                        op_type="forward",
                        dp_rank=dp_rank,
                        pp_stage=stage,
                        micro_batch_id=mb,
                    )
                )
            # One backward (for the oldest in-flight microbatch)
            backward_mb = mb - warmup
            for stage in reversed(range(pp_degree)):
                ops.append(
                    PipelineOp(
                        op_type="backward",
                        dp_rank=dp_rank,
                        pp_stage=stage,
                        micro_batch_id=backward_mb,
                    )
                )

        # Cooldown: drain backwards
        for mb in range(max(0, num_microbatches - warmup), num_microbatches):
            for stage in reversed(range(pp_degree)):
                ops.append(
                    PipelineOp(
                        op_type="backward",
                        dp_rank=dp_rank,
                        pp_stage=stage,
                        micro_batch_id=mb,
                    )
                )

        return ops


class InterleavedCompiler(PipelineScheduleCompiler):
    """Interleaved 1F1B with virtual stages (chunked).

    Example:
        >>> from distensor.training.algorithms.pipeline import InterleavedCompiler
        >>> InterleavedCompiler().name
        'interleaved'
    """

    @property
    def name(self) -> str:
        return "interleaved"

    def compile(
        self,
        topology: WorkerTopology,
        num_microbatches: int,
        dp_rank: int = 0,
    ) -> list[PipelineOp]:
        """Compile interleaved schedule.

        Interleaved schedules assign multiple virtual stages per worker
        to reduce pipeline bubble. This is a placeholder for future implementation.

        Example:
            >>> from distensor.core.config import ParallelConfig
            >>> from distensor.sync.groups import WorkerPosition, WorkerTopology
            >>> from distensor.training.algorithms.pipeline import InterleavedCompiler
            >>> topology = WorkerTopology(
            ...     parallel_config=ParallelConfig(data_parallel=1, tensor_parallel=1, pipeline_parallel=1),
            ...     positions=(WorkerPosition(worker_id="w1", dp_rank=0, tp_rank=0, pp_stage=0),),
            ... )
            >>> ops = InterleavedCompiler().compile(topology, num_microbatches=1)
            >>> len(ops) > 0
            True
        """
        # For now, fall back to 1F1B
        return OneFOneBCompiler().compile(topology, num_microbatches, dp_rank)


# Registry
_PIPELINE_REGISTRY: dict[str, PipelineScheduleCompiler] = {
    "gpipe": GPipeCompiler(),
    "1f1b": OneFOneBCompiler(),
    "interleaved": InterleavedCompiler(),
}


def register_pipeline_schedule(name: str, compiler: PipelineScheduleCompiler) -> None:
    """Register a pipeline schedule compiler.

    Args:
        name: Schedule name (e.g., "gpipe", "1f1b").
        compiler: Compiler instance.

    Example:
        >>> from distensor.training.algorithms.pipeline import GPipeCompiler, register_pipeline_schedule
        >>> register_pipeline_schedule("gpipe_custom", GPipeCompiler())
    """
    _PIPELINE_REGISTRY[name] = compiler


def get_pipeline_compiler(name: str) -> PipelineScheduleCompiler:
    """Get a pipeline schedule compiler by name.

    Args:
        name: Schedule name.

    Returns:
        Compiler instance.

    Raises:
        KeyError: If schedule not registered.

    Example:
        >>> from distensor.training.algorithms.pipeline import get_pipeline_compiler
        >>> get_pipeline_compiler("gpipe").name
        'gpipe'
    """
    if name not in _PIPELINE_REGISTRY:
        available = ", ".join(sorted(_PIPELINE_REGISTRY.keys()))
        raise KeyError(f"Unknown pipeline schedule {name!r}. Available: {available}")
    return _PIPELINE_REGISTRY[name]


def list_pipeline_schedules() -> list[str]:
    """List available pipeline schedule names.

    Example:
        >>> from distensor.training.algorithms.pipeline import list_pipeline_schedules
        >>> "1f1b" in list_pipeline_schedules()
        True
    """
    return sorted(_PIPELINE_REGISTRY.keys())
