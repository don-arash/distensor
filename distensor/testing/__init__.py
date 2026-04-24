"""Shared testing utilities for disTensor.

Numerical parity helpers live in :mod:`distensor.testing.numerical`.
"""

from distensor.testing.numerical import (
    TOLERANCES,
    GoldenModels,
    assert_parity,
    golden_input,
    set_deterministic,
    simulate_allgather,
    simulate_allreduce,
    simulate_reducescatter,
)

__all__ = [
    "TOLERANCES",
    "GoldenModels",
    "assert_parity",
    "golden_input",
    "set_deterministic",
    "simulate_allgather",
    "simulate_allreduce",
    "simulate_reducescatter",
]
