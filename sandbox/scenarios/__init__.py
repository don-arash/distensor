"""Sandbox training scenarios.

Each scenario exercises a different parallelism configuration:
- dp_only: Data parallelism only (2 workers)
- tp_only: Tensor parallelism only (2 workers)
- dp_tp_pp: Full 3D parallelism (8 workers)
"""

from sandbox.scenarios import dp_only, dp_tp_pp, tp_only

__all__ = [
    "dp_only",
    "dp_tp_pp",
    "tp_only",
]

