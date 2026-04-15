"""Log capture — redirect stdout/stderr to a rolling log file.

M1a ships with plain append (no rotation). M2 adds size-based
rotation (10MB max, 3 rotated files kept).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


class LogCapture:
    """Redirect stdout/stderr and logging to a file.

    The supervisor creates one LogCapture at startup. It configures
    the root logger to write to the log file and keeps a reference
    to the original stdout/stderr so they can be restored on shutdown.

    Args:
        log_file: Path to the log file.
    """

    def __init__(self, log_file: Path) -> None:
        self._log_file = log_file
        self._file = None
        self._original_stdout = sys.stdout
        self._original_stderr = sys.stderr
        self._handler: logging.FileHandler | None = None

    @property
    def path(self) -> Path:
        """Path to the log file."""
        return self._log_file

    def start(self) -> None:
        """Begin capturing logs to file."""
        self._log_file.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self._log_file, "a")  # noqa: SIM115

        # File handler for structured log output
        self._handler = logging.FileHandler(self._log_file)
        self._handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        logging.root.addHandler(self._handler)

        # Redirect stdout/stderr so print() and unhandled exceptions go to the file
        sys.stdout = self._file
        sys.stderr = self._file

        logger.info("Log capture started → %s", self._log_file)

    def stop(self) -> None:
        """Stop capturing and restore original streams."""
        sys.stdout = self._original_stdout
        sys.stderr = self._original_stderr

        if self._handler:
            logging.root.removeHandler(self._handler)
            self._handler.close()
            self._handler = None

        if self._file:
            self._file.close()
            self._file = None

    def tail(self, n: int = 200) -> list[str]:
        """Read the last N lines from the log file.

        Args:
            n: Number of lines to return (max 2000).

        Returns:
            List of log lines.
        """
        n = min(n, 2000)
        if not self._log_file.exists():
            return []
        try:
            lines = self._log_file.read_text().splitlines()
            return lines[-n:]
        except Exception:
            return []

    def size_bytes(self) -> int:
        """Current log file size in bytes."""
        try:
            return self._log_file.stat().st_size
        except FileNotFoundError:
            return 0
