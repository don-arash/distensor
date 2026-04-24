"""Session-scoped sandbox fixtures for the gRPC integration suite.

The fixture does **not** start the sandbox — doing so inside a pytest
session means a fresh compose up-and-down per `pytest` invocation,
which is minutes of overhead. Instead, the fixture verifies the
sandbox is already running (``make sandbox-up``) and fails fast with
a clear message otherwise. CI brings the sandbox up in a separate
workflow step.
"""

from __future__ import annotations

import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

COMPOSE_PROJECT = "distensor"
COMPOSE_FILE = "sandbox/docker-compose.yml"
RUNNER_SERVICE = "runner"


def _docker_available() -> bool:
    return shutil.which("docker") is not None


def _coordinator_running() -> bool:
    """Return True if the sandbox coordinator container is up and healthy."""
    if not _docker_available():
        return False
    result = subprocess.run(
        [
            "docker",
            "compose",
            "-p",
            COMPOSE_PROJECT,
            "-f",
            COMPOSE_FILE,
            "ps",
            "--services",
            "--filter",
            "status=running",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if result.returncode != 0:
        return False
    running = {line.strip() for line in result.stdout.splitlines() if line.strip()}
    return "coordinator" in running and RUNNER_SERVICE in running


@pytest.fixture(scope="session")
def sandbox_up() -> Iterator[None]:
    """Verify the sandbox is running; skip the suite otherwise."""
    if not _docker_available():
        pytest.skip("docker not available — skipping sandbox integration tests")
    if not _coordinator_running():
        pytest.skip(
            "sandbox not running — start it with `make sandbox-up` before "
            "`make test-integration`"
        )
    yield


def run_scenario(scenario: str, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    """Invoke a sandbox scenario inside the runner container.

    Args:
        scenario: ``--scenario`` argument for ``sandbox.runner``.
        timeout: Hard timeout in seconds.

    Returns:
        The completed process; call sites assert on ``returncode`` and
        ``stderr`` to produce readable failure messages.
    """
    return subprocess.run(
        [
            "docker",
            "compose",
            "-p",
            COMPOSE_PROJECT,
            "-f",
            COMPOSE_FILE,
            "exec",
            "-T",
            RUNNER_SERVICE,
            "python",
            "-m",
            "sandbox.runner",
            "--scenario",
            scenario,
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
