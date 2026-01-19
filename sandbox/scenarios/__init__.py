"""Sandbox training scenarios.

Internal scenarios (use SandboxOrchestrator):
- dp_only: Data parallelism only (2 workers)
- tp_only: Tensor parallelism only (2 workers)
- dp_tp_pp: Full 3D parallelism (8 workers)
- zero3_dp: ZeRO-3 + full 3D parallelism (8 workers: DP=2, TP=2, PP=2)
- planner_auto: Auto-derive parallelism from mesh (uses all available workers)

User integration scenarios (show user-facing API patterns):
- user_loop_dp: User training loop with DP (2 workers)
- user_loop_tp: User training loop with TP (2 workers)
- user_loop_3d: User training loop with full 3D parallelism (8 workers)
"""

from sandbox.scenarios import (
    dp_only,
    dp_tp_pp,
    planner_auto,
    tp_only,
    user_loop_3d,
    user_loop_dp,
    user_loop_tp,
    zero3_dp,
)

__all__ = [
    "dp_only",
    "dp_tp_pp",
    "planner_auto",
    "tp_only",
    "user_loop_3d",
    "user_loop_dp",
    "user_loop_tp",
    "zero3_dp",
]
