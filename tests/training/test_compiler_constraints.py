"""Tests for compiler algorithm validation and cross-constraints."""

from __future__ import annotations

import pytest

from distensor.core.config import ParallelConfig
from distensor.core.exceptions import ConfigurationError
from distensor.sync.groups import WorkerPosition, WorkerTopology
from distensor.training.compiler import (
    _validate_algorithms,
    _validate_cross_constraints,
    compile_execution_plan,
)


def _make_topology(dp: int = 2, tp: int = 1, pp: int = 1) -> WorkerTopology:
    """Create a simple test topology."""
    config = ParallelConfig(
        data_parallel=dp,
        tensor_parallel=tp,
        pipeline_parallel=pp,
    )
    positions = []
    for d in range(dp):
        for t in range(tp):
            for p in range(pp):
                positions.append(
                    WorkerPosition(
                        worker_id=f"w_{d}_{t}_{p}",
                        dp_rank=d,
                        tp_rank=t,
                        pp_stage=p,
                    )
                )
    return WorkerTopology(parallel_config=config, positions=tuple(positions))


class TestAlgorithmValidation:
    """Tests for _validate_algorithms."""

    def test_valid_algorithms(self) -> None:
        """Valid algorithm selections should pass."""
        config = ParallelConfig(
            data_parallel=2,
            pipeline_schedule="1f1b",
            optimizer_strategy="dp",
            allreduce_op="ring",
        )
        errors = _validate_algorithms(config)
        assert errors == []

    def test_invalid_pipeline_schedule(self) -> None:
        """Invalid pipeline schedule should fail validation."""
        config = ParallelConfig(
            data_parallel=2,
            pipeline_schedule="invalid_schedule",
            optimizer_strategy="dp",
            allreduce_op="ring",
        )
        errors = _validate_algorithms(config)
        assert len(errors) == 1
        assert "pipeline_schedule" in errors[0]
        assert "not registered" in errors[0]

    def test_invalid_optimizer_strategy(self) -> None:
        """Invalid optimizer strategy should fail validation."""
        config = ParallelConfig(
            data_parallel=2,
            pipeline_schedule="1f1b",
            optimizer_strategy="invalid_strategy",
            allreduce_op="ring",
        )
        errors = _validate_algorithms(config)
        assert len(errors) == 1
        assert "optimizer_strategy" in errors[0]
        assert "not registered" in errors[0]

    def test_invalid_allreduce_op(self) -> None:
        """Invalid allreduce op should fail validation."""
        config = ParallelConfig(
            data_parallel=2,
            pipeline_schedule="1f1b",
            optimizer_strategy="dp",
            allreduce_op="invalid_op",
        )
        errors = _validate_algorithms(config)
        assert len(errors) == 1
        assert "allreduce_op" in errors[0]
        assert "not registered" in errors[0]


class TestCrossConstraintValidation:
    """Tests for _validate_cross_constraints."""

    def test_zero3_requires_dp_greater_than_1(self) -> None:
        """ZeRO-3 with dp=1 should fail."""
        config = ParallelConfig(
            data_parallel=1,
            optimizer_strategy="zero3",
            allreduce_op="ring",
        )
        errors = _validate_cross_constraints(config)
        assert len(errors) == 1
        assert "zero3" in errors[0].lower()
        assert "data_parallel > 1" in errors[0]

    def test_zero3_requires_ring_allreduce(self) -> None:
        """ZeRO-3 with non-ring allreduce should fail."""
        config = ParallelConfig(
            data_parallel=2,
            optimizer_strategy="zero3",
            allreduce_op="tree",
        )
        errors = _validate_cross_constraints(config)
        assert len(errors) == 1
        assert "zero3" in errors[0].lower()
        assert "ring" in errors[0].lower()

    def test_zero3_valid_config(self) -> None:
        """Valid ZeRO-3 config should pass."""
        config = ParallelConfig(
            data_parallel=4,
            optimizer_strategy="zero3",
            allreduce_op="ring",
        )
        errors = _validate_cross_constraints(config)
        assert errors == []

    def test_zero2_requires_ring_allreduce(self) -> None:
        """ZeRO-2 with non-ring allreduce should fail."""
        config = ParallelConfig(
            data_parallel=2,
            optimizer_strategy="zero2",
            allreduce_op="tree",
        )
        errors = _validate_cross_constraints(config)
        assert len(errors) == 1
        assert "zero2" in errors[0].lower()
        assert "ring" in errors[0].lower()

    def test_dp_strategy_allows_any_allreduce(self) -> None:
        """Standard DP strategy should allow any allreduce op."""
        config = ParallelConfig(
            data_parallel=2,
            optimizer_strategy="dp",
            allreduce_op="tree",
        )
        errors = _validate_cross_constraints(config)
        assert errors == []


class TestCompileExecutionPlan:
    """Integration tests for compile_execution_plan."""

    def test_compile_valid_plan(self) -> None:
        """Valid config should compile successfully."""
        topology = _make_topology(dp=2)
        config = ParallelConfig(
            data_parallel=2,
            optimizer_strategy="dp",
            allreduce_op="ring",
        )
        plan = compile_execution_plan(
            job_id="test-job",
            topology=topology,
            parallel_config=config,
        )
        assert plan.job_id == "test-job"
        assert plan.algorithms.optimizer_strategy == "dp"

    def test_compile_zero3_valid(self) -> None:
        """Valid ZeRO-3 config should compile."""
        topology = _make_topology(dp=4)
        config = ParallelConfig(
            data_parallel=4,
            optimizer_strategy="zero3",
            allreduce_op="ring",
        )
        plan = compile_execution_plan(
            job_id="zero3-job",
            topology=topology,
            parallel_config=config,
        )
        assert plan.algorithms.optimizer_strategy == "zero3"

    def test_compile_zero3_dp1_fails(self) -> None:
        """ZeRO-3 with dp=1 should fail at compile time."""
        topology = _make_topology(dp=1)
        config = ParallelConfig(
            data_parallel=1,
            optimizer_strategy="zero3",
            allreduce_op="ring",
        )
        with pytest.raises(ConfigurationError) as exc_info:
            compile_execution_plan(
                job_id="invalid-job",
                topology=topology,
                parallel_config=config,
            )
        assert "cross-constraint" in str(exc_info.value).lower()

    def test_compile_zero3_tree_fails(self) -> None:
        """ZeRO-3 with tree allreduce should fail at compile time."""
        topology = _make_topology(dp=2)
        config = ParallelConfig(
            data_parallel=2,
            optimizer_strategy="zero3",
            allreduce_op="tree",
        )
        with pytest.raises(ConfigurationError) as exc_info:
            compile_execution_plan(
                job_id="invalid-job",
                topology=topology,
                parallel_config=config,
            )
        assert "cross-constraint" in str(exc_info.value).lower()
