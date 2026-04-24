"""gRPC-path numerical parity gate — the real distributed stack vs torch.

Runs the ``grad_correctness*`` scenarios inside the sandbox runner
container and asserts each exits 0. Any divergence beyond the scenario's
dtype tolerance fails the scenario, which fails the test, which fails
the ``integration`` CI job, which blocks ``publish`` (and any PR the
gate is configured for).

Scenarios exercised:

- ``grad_correctness`` — DP=2 TP=1 PP=1 sweep over {SGD,Adam,AdamW} x
  {fp32,bf16}. The existing baseline.
- ``grad_correctness_multistep`` — DP=2, Adam, fp32, 3 steps. Catches
  per-step drift.
- ``grad_correctness_gradaccum`` — DP=2, Adam, fp32, 4 accum / 1 step.
  Exercises the Trainer accumulation path.
- ``grad_correctness_3d`` — DP=2 x TP=2 x PP=2, SGD, fp32, 1 step.
  Currently ``xfail`` tracking a surfaced TP-replicate-drift bug; see
  plan/thoughts/2026-04-24-tp-replicate-drift.md.
"""

from __future__ import annotations

import pytest

from tests.integration.conftest import run_scenario


@pytest.mark.usefixtures("sandbox_up")
class TestGradCorrectness:
    def test_baseline_dp_only(self) -> None:
        """DP=2 TP=1 PP=1 sweep — the original defense against collective bugs."""
        result = run_scenario("grad_correctness", timeout=300)
        if result.returncode != 0:
            pytest.fail(
                f"grad_correctness scenario failed (exit {result.returncode}):\n"
                f"--- STDOUT ---\n{result.stdout[-2000:]}\n"
                f"--- STDERR ---\n{result.stderr[-2000:]}"
            )

    def test_multistep(self) -> None:
        """Three Adam steps — catches per-step drift a 1-step run cannot see."""
        result = run_scenario("grad_correctness_multistep", timeout=300)
        if result.returncode != 0:
            pytest.fail(
                f"grad_correctness_multistep failed (exit {result.returncode}):\n"
                f"--- STDOUT ---\n{result.stdout[-2000:]}\n"
                f"--- STDERR ---\n{result.stderr[-2000:]}"
            )

    def test_gradient_accumulation(self) -> None:
        """One step, 4 micro-batches — validates Trainer's accumulation path."""
        result = run_scenario("grad_correctness_gradaccum", timeout=300)
        if result.returncode != 0:
            pytest.fail(
                f"grad_correctness_gradaccum failed (exit {result.returncode}):\n"
                f"--- STDOUT ---\n{result.stdout[-2000:]}\n"
                f"--- STDERR ---\n{result.stderr[-2000:]}"
            )

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "TP replicate drift — embed.weight diverges ~1e-5 between TP ranks "
            "after one SGD step. Surfaced by this test on 2026-04-24; tracked "
            "in plan/thoughts/2026-04-24-tp-replicate-drift.md. Remove xfail "
            "once the underlying sync path is fixed."
        ),
    )
    def test_full_3d(self) -> None:
        """DP=2 x TP=2 x PP=2 — full-topology parity (xfail pending TP sync fix)."""
        result = run_scenario("grad_correctness_3d", timeout=300)
        if result.returncode != 0:
            pytest.fail(
                f"grad_correctness_3d failed (exit {result.returncode}):\n"
                f"--- STDOUT ---\n{result.stdout[-2000:]}\n"
                f"--- STDERR ---\n{result.stderr[-2000:]}"
            )
