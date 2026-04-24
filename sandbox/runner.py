"""Sandbox scenario runner.

Entry point for running training scenarios from inside the Docker network.
Executed from the 'runner' container against the coordinator and workers.

Usage:
    python -m sandbox.runner --scenario dp_only
    python -m sandbox.runner --scenario tp_only
    python -m sandbox.runner --scenario dp_tp_pp
    python -m sandbox.runner --scenario zero3_dp
    python -m sandbox.runner --scenario planner_auto
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from distensor.core.logging import configure_logging
from sandbox.scenarios import (
    dp_only,
    dp_tp_pp,
    grad_correctness,
    planner_auto,
    tp_only,
    zero3_dp,
)

configure_logging()
logger = logging.getLogger(__name__)


def main() -> int:
    """Run a sandbox training scenario."""
    parser = argparse.ArgumentParser(
        description="disTensor sandbox scenario runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Run DP-only scenario (2 workers)
    python -m sandbox.runner --scenario dp_only

    # Run TP-only scenario (2 workers)
    python -m sandbox.runner --scenario tp_only

    # Run full 3D parallelism scenario (8 workers)
    python -m sandbox.runner --scenario dp_tp_pp

    # Run ZeRO-3 + 3D parallelism scenario (8 workers: DP=2, TP=2, PP=2)
    python -m sandbox.runner --scenario zero3_dp

    # Run planner-based auto scenario (uses all available workers)
    python -m sandbox.runner --scenario planner_auto

    # Run gradient-correctness scenario (distributed step vs torch reference)
    python -m sandbox.runner --scenario grad_correctness
        """,
    )
    parser.add_argument(
        "--hub",
        type=str,
        default=os.environ.get("DISTENSOR_HUB_ENDPOINT", "coordinator:50051"),
        help="Hub endpoint (default: coordinator:50051 or DISTENSOR_HUB_ENDPOINT)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=os.environ.get("DISTENSOR_CHECKPOINT_DIR", "/checkpoints"),
        help="Checkpoint directory (default: /checkpoints or DISTENSOR_CHECKPOINT_DIR)",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        required=True,
        choices=[
            "dp_only",
            "tp_only",
            "dp_tp_pp",
            "zero3_dp",
            "planner_auto",
            "grad_correctness",
            "grad_correctness_3d",
            "grad_correctness_tp",
            "grad_correctness_pp",
            "grad_correctness_multistep",
            "grad_correctness_gradaccum",
        ],
        help="Training scenario to run",
    )
    args = parser.parse_args()

    logger.info(f"Starting scenario: {args.scenario}")
    logger.info(f"Hub endpoint: {args.hub}")
    logger.info(f"Checkpoint dir: {args.checkpoint_dir}")

    try:
        if args.scenario == "dp_only":
            dp_only.run(args.hub, args.checkpoint_dir)
        elif args.scenario == "tp_only":
            tp_only.run(args.hub, args.checkpoint_dir)
        elif args.scenario == "dp_tp_pp":
            dp_tp_pp.run(args.hub, args.checkpoint_dir)
        elif args.scenario == "zero3_dp":
            zero3_dp.run(args.hub, args.checkpoint_dir)
        elif args.scenario == "planner_auto":
            planner_auto.run(args.hub, args.checkpoint_dir)
        elif args.scenario == "grad_correctness":
            grad_correctness.run(args.hub, args.checkpoint_dir)
        elif args.scenario == "grad_correctness_3d":
            grad_correctness.run_3d(args.hub, args.checkpoint_dir)
        elif args.scenario == "grad_correctness_tp":
            grad_correctness.run_tp_only(args.hub, args.checkpoint_dir)
        elif args.scenario == "grad_correctness_pp":
            grad_correctness.run_pp_only(args.hub, args.checkpoint_dir)
        elif args.scenario == "grad_correctness_multistep":
            grad_correctness.run_multistep(args.hub, args.checkpoint_dir)
        elif args.scenario == "grad_correctness_gradaccum":
            grad_correctness.run_gradaccum(args.hub, args.checkpoint_dir)

        logger.info(f"Scenario {args.scenario} completed successfully")
        return 0

    except AssertionError as e:
        logger.error(f"Scenario verification failed: {e}")
        return 1
    except Exception as e:
        logger.exception(f"Scenario failed with error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
