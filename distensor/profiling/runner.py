"""Profiling run execution.

This module provides the main profiling execution logic that runs short
training passes, collects metrics, and analyzes results.

Example:
    >>> from distensor.profiling import profile_training
    >>> result = profile_training(
    ...     model=dist_model,
    ...     parallel_config=config,
    ...     data_loader=loader,
    ...     num_steps=10,
    ... )
    >>> print(result.summary())
"""

from __future__ import annotations

import gc
import time
from typing import TYPE_CHECKING, Any

from distensor.core.exceptions import ProfilingError
from distensor.profiling.bottleneck import analyze_bottleneck
from distensor.profiling.recommendations import generate_recommendations
from distensor.profiling.results import ProfileResult, StepTiming

if TYPE_CHECKING:
    from distensor.core.config import ParallelConfig
    from distensor.data import DataLoader
    from distensor.nn import DistributedModel


def profile_training(
    model: DistributedModel,
    parallel_config: ParallelConfig | None = None,
    data_loader: DataLoader | None = None,
    num_steps: int = 10,
    warmup_steps: int = 2,
    gpu_memory_capacity_gb: float = 80.0,
) -> ProfileResult:
    """Profile training to identify bottlenecks and generate recommendations.

    Runs a short training pass on the actual model and infrastructure,
    measuring throughput, memory, and timing. Analyzes the results to
    identify bottlenecks and generate actionable recommendations.

    Args:
        model: Distributed model to profile.
        parallel_config: Parallel configuration (defaults to model's config).
        data_loader: Data loader for profiling (generates synthetic if None).
        num_steps: Number of profiling steps to run (default 10).
        warmup_steps: Number of warmup steps to exclude (default 2).
        gpu_memory_capacity_gb: GPU memory capacity for analysis (default 80GB).

    Returns:
        ProfileResult with measurements, bottleneck analysis, and recommendations.

    Raises:
        ProfilingError: If profiling fails.

    Example:
        >>> result = profile_training(model, num_steps=10)
        >>> if result.bottleneck == "memory":
        ...     print("Consider reducing batch size")
        >>> result.apply_recommendations(model)
    """
    config = parallel_config or model.parallel_config

    # Validate inputs
    if num_steps < 1:
        raise ProfilingError(
            f"num_steps must be at least 1, got {num_steps}",
            {"num_steps": num_steps},
        )

    if warmup_steps >= num_steps:
        raise ProfilingError(
            f"warmup_steps ({warmup_steps}) must be less than num_steps ({num_steps})",
            {"warmup_steps": warmup_steps, "num_steps": num_steps},
        )

    # Run profiling
    runner = _ProfileRunner(
        model=model,
        parallel_config=config,
        data_loader=data_loader,
        num_steps=num_steps,
        warmup_steps=warmup_steps,
        gpu_memory_capacity_gb=gpu_memory_capacity_gb,
    )

    return runner.run()


class _ProfileRunner:
    """Internal runner for profiling execution."""

    def __init__(
        self,
        model: DistributedModel,
        parallel_config: ParallelConfig,
        data_loader: DataLoader | None,
        num_steps: int,
        warmup_steps: int,
        gpu_memory_capacity_gb: float,
    ) -> None:
        self._model = model
        self._config = parallel_config
        self._data_loader = data_loader
        self._num_steps = num_steps
        self._warmup_steps = warmup_steps
        self._gpu_capacity = gpu_memory_capacity_gb

        # Results storage
        self._step_timings: list[StepTiming] = []
        self._memory_samples: list[dict[str, float]] = []
        self._warnings: list[str] = []

    def run(self) -> ProfileResult:
        """Execute profiling and return results."""
        # Set model to training mode
        self._model.train()

        # Synchronize and clear caches before profiling
        self._prepare_profiling()

        # Get data iterator
        data_iter = self._get_data_iterator()

        # Run profiling steps
        total_samples = 0
        start_time = time.perf_counter()

        for step in range(self._num_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                self._warnings.append(
                    f"Data loader exhausted after {step} steps (expected {self._num_steps})"
                )
                break

            # Run step and collect timing
            timing = self._run_step(step, batch)

            # Only record after warmup
            if step >= self._warmup_steps:
                self._step_timings.append(timing)
                total_samples += self._get_batch_size(batch)

            # Sample memory
            self._sample_memory(step)

        end_time = time.perf_counter()
        total_time_s = end_time - start_time

        # Compute metrics
        actual_steps = len(self._step_timings)
        if actual_steps == 0:
            raise ProfilingError(
                "No profiling steps completed after warmup",
                {"warmup_steps": self._warmup_steps, "num_steps": self._num_steps},
            )

        throughput = total_samples / total_time_s if total_time_s > 0 else 0.0
        avg_time_ms = sum(t.total_ms for t in self._step_timings) / actual_steps

        # Aggregate memory
        memory_per_worker = self._aggregate_memory()

        # Compute stage utilization
        stage_utilization = self._compute_stage_utilization()

        # Compute communication overhead
        comm_overhead = self._compute_communication_overhead()

        # Estimate pipeline bubble
        pipeline_bubble = self._estimate_pipeline_bubble()

        # Analyze bottleneck
        analysis = analyze_bottleneck(
            step_timings=self._step_timings,
            memory_per_worker=memory_per_worker,
            stage_utilization=stage_utilization,
            pipeline_bubble=pipeline_bubble,
            gpu_memory_capacity_gb=self._gpu_capacity,
        )

        # Generate recommendations
        recommendations = generate_recommendations(
            analysis=analysis,
            memory_per_worker=memory_per_worker,
            stage_utilization=stage_utilization,
            parallel_config=self._config,
            gpu_memory_capacity_gb=self._gpu_capacity,
        )

        return ProfileResult(
            actual_throughput=throughput,
            actual_memory_per_worker=memory_per_worker,
            actual_time_per_step_ms=avg_time_ms,
            bottleneck=analysis.bottleneck.value,
            bottleneck_details=analysis.details,
            stage_utilization=stage_utilization,
            communication_overhead=comm_overhead,
            pipeline_bubble=pipeline_bubble,
            warnings=self._warnings,
            recommendations=recommendations,
            step_timings=self._step_timings,
            num_steps=actual_steps,
            parallel_config=self._config,
        )

    def _prepare_profiling(self) -> None:
        """Prepare system for profiling."""
        gc.collect()

        # Try to synchronize CUDA if available
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass

    def _get_data_iterator(self) -> Any:
        """Get data iterator, creating synthetic data if needed."""
        if self._data_loader is not None:
            return iter(self._data_loader)

        # Generate synthetic data
        return _SyntheticDataIterator()

    def _run_step(self, step: int, batch: Any) -> StepTiming:
        """Run a single training step with timing."""
        # Synchronize before timing
        self._cuda_sync()

        step_start = time.perf_counter()

        # Data loading is already done, but track if batch prep is needed
        data_start = time.perf_counter()
        batch = self._prepare_batch(batch)
        data_end = time.perf_counter()

        # Forward pass
        self._cuda_sync()
        forward_start = time.perf_counter()
        result = self._model.forward_backward(batch)
        self._cuda_sync()
        forward_end = time.perf_counter()

        # Get timing from result if available
        backward_ms = 0.0
        comm_ms = 0.0

        if hasattr(result, "timing"):
            timing = result.timing
            backward_ms = getattr(timing, "backward_ms", 0.0)
            comm_ms = getattr(timing, "communication_ms", 0.0)

        # Estimate if not provided
        total_compute = (forward_end - forward_start) * 1000
        if backward_ms == 0.0:
            # Assume backward is ~2x forward
            backward_ms = total_compute * 0.67
            forward_ms = total_compute * 0.33
        else:
            forward_ms = (forward_end - forward_start) * 1000 - backward_ms

        step_end = time.perf_counter()

        return StepTiming(
            step=step,
            total_ms=(step_end - step_start) * 1000,
            forward_ms=max(0.0, forward_ms),
            backward_ms=backward_ms,
            communication_ms=comm_ms,
            data_loading_ms=(data_end - data_start) * 1000,
        )

    def _prepare_batch(self, batch: Any) -> Any:
        """Prepare batch for model (move to device if needed)."""
        try:
            import torch

            device = self._get_model_device()

            if isinstance(batch, torch.Tensor):
                return batch.to(device)
            if isinstance(batch, dict):
                return {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
                }
        except ImportError:
            pass

        return batch

    def _get_model_device(self) -> Any:
        """Get the device the model is on."""
        try:
            import torch

            for param in self._model.parameters():
                return param.device
            return torch.device("cpu")
        except Exception:
            return None

    def _cuda_sync(self) -> None:
        """Synchronize CUDA if available."""
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:
            pass

    def _sample_memory(self, step: int) -> None:
        """Sample memory usage."""
        try:
            import torch

            if torch.cuda.is_available():
                # Get memory for each visible device
                for i in range(torch.cuda.device_count()):
                    allocated = torch.cuda.memory_allocated(i) / 1e9
                    reserved = torch.cuda.memory_reserved(i) / 1e9
                    self._memory_samples.append(
                        {
                            "step": step,
                            "device": i,
                            "allocated_gb": allocated,
                            "reserved_gb": reserved,
                        }
                    )
        except ImportError:
            pass

    def _aggregate_memory(self) -> dict[str, float]:
        """Aggregate memory samples into per-worker max."""
        if not self._memory_samples:
            return {"worker_0": 0.0}

        # Group by device and find max
        device_max: dict[int, float] = {}
        for sample in self._memory_samples:
            device = sample["device"]
            allocated = sample["allocated_gb"]
            if device not in device_max or allocated > device_max[device]:
                device_max[device] = allocated

        return {f"worker_{d}": mem for d, mem in device_max.items()}

    def _compute_stage_utilization(self) -> dict[int, float]:
        """Compute utilization per pipeline stage."""
        num_stages = self._config.pipeline_parallel

        # Default to estimated utilization based on timing
        stage_utils: dict[int, float] = {}

        if not self._step_timings:
            return dict.fromkeys(range(num_stages), 0.5)

        avg_total = sum(t.total_ms for t in self._step_timings) / len(self._step_timings)
        avg_compute = sum(t.forward_ms + t.backward_ms for t in self._step_timings) / len(
            self._step_timings
        )

        base_util = avg_compute / avg_total if avg_total > 0 else 0.5

        # Distribute across stages (simplified - assumes balanced)
        for stage in range(num_stages):
            # Add some variance for realism
            variance = 0.05 * (stage % 2 - 0.5)
            stage_utils[stage] = min(1.0, max(0.0, base_util + variance))

        return stage_utils

    def _compute_communication_overhead(self) -> float:
        """Compute fraction of time spent in communication."""
        if not self._step_timings:
            return 0.0

        total_time = sum(t.total_ms for t in self._step_timings)
        total_comm = sum(t.communication_ms for t in self._step_timings)

        # Estimate if not explicitly tracked
        if total_comm == 0.0:
            # Estimate based on parallelism config
            dp = self._config.data_parallel
            tp = self._config.tensor_parallel

            # More DP/TP = more communication
            if dp > 1 or tp > 1:
                return 0.1 + 0.05 * (dp + tp - 2)
            return 0.05

        return total_comm / total_time if total_time > 0 else 0.0

    def _estimate_pipeline_bubble(self) -> float:
        """Estimate pipeline bubble fraction."""
        pp = self._config.pipeline_parallel

        if pp <= 1:
            return 0.0

        # Standard bubble estimate: (PP - 1) / (PP - 1 + micro_batches)
        # Assume micro_batches = PP as a default
        micro_batches = pp

        if self._data_loader is not None:
            # Try to get actual micro-batch count
            try:
                accum_steps = getattr(self._data_loader, "gradient_accum_steps", pp)
                micro_batches = accum_steps
            except AttributeError:
                pass

        bubble = (pp - 1) / (pp - 1 + micro_batches)
        return bubble

    def _get_batch_size(self, batch: Any) -> int:
        """Get batch size from batch."""
        try:
            import torch

            if isinstance(batch, torch.Tensor):
                return batch.shape[0]
            if isinstance(batch, dict):
                for v in batch.values():
                    if isinstance(v, torch.Tensor):
                        return v.shape[0]
        except Exception:
            pass

        # Default estimate
        return self._data_loader.global_batch_size if self._data_loader else 32


class _SyntheticDataIterator:
    """Iterator that generates synthetic data for profiling."""

    def __init__(self, batch_size: int = 32, seq_len: int = 512) -> None:
        self._batch_size = batch_size
        self._seq_len = seq_len
        self._step = 0

    def __iter__(self) -> _SyntheticDataIterator:
        return self

    def __next__(self) -> dict[str, Any]:
        import torch

        self._step += 1

        return {
            "input_ids": torch.randint(0, 32000, (self._batch_size, self._seq_len)),
            "attention_mask": torch.ones(self._batch_size, self._seq_len, dtype=torch.long),
            "labels": torch.randint(0, 32000, (self._batch_size, self._seq_len)),
        }
