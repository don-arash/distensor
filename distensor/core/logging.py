"""Colorized console logging for disTensor services.

Provides an ANSI color formatter that degrades gracefully when stdout is not a
TTY or when ``NO_COLOR`` is set (see https://no-color.org/).
"""

from __future__ import annotations

import logging
import os
import sys
from typing import TextIO

_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"

_LEVEL_COLORS: dict[int, str] = {
    logging.DEBUG: "\033[36m",      # cyan
    logging.INFO: "\033[32m",       # green
    logging.WARNING: "\033[33m",    # yellow
    logging.ERROR: "\033[31m",      # red
    logging.CRITICAL: "\033[1;41m", # bold on red bg
}

_NAME_COLOR = "\033[35m"   # magenta
_TIME_COLOR = _DIM          # dim grey


def supports_color(stream: TextIO | None = None) -> bool:
    """Return True if the stream should receive ANSI color codes."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    stream = stream or sys.stdout
    try:
        return stream.isatty()
    except Exception:
        return False


class ColorFormatter(logging.Formatter):
    """Logging formatter that colorizes level, name, and timestamp."""

    def __init__(
        self,
        fmt: str = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt: str | None = None,
        use_color: bool = True,
    ) -> None:
        super().__init__(fmt=fmt, datefmt=datefmt)
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        if not self.use_color:
            return super().format(record)

        # Snapshot originals so concurrent handlers don't observe mutated fields.
        original_levelname = record.levelname
        original_name = record.name
        color = _LEVEL_COLORS.get(record.levelno, "")
        record.levelname = f"{color}{_BOLD}{original_levelname}{_RESET}"
        record.name = f"{_NAME_COLOR}{original_name}{_RESET}"
        try:
            formatted = super().format(record)
        finally:
            record.levelname = original_levelname
            record.name = original_name

        # Dim the leading timestamp if the format starts with %(asctime)s.
        if self._fmt and self._fmt.startswith("%(asctime)s") and record.asctime:
            formatted = formatted.replace(
                record.asctime, f"{_TIME_COLOR}{record.asctime}{_RESET}", 1
            )
        return formatted


def configure_logging(
    level: int | str = logging.INFO,
    fmt: str = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream: TextIO | None = None,
    force: bool = True,
) -> None:
    """Install a colorized stream handler on the root logger.

    Args:
        level: Root log level.
        fmt: ``logging.Formatter`` format string.
        stream: Destination stream (defaults to ``sys.stderr``, matching
            ``logging.basicConfig``).
        force: Replace any existing handlers on the root logger.
    """
    stream = stream if stream is not None else sys.stderr
    root = logging.getLogger()
    if force:
        for handler in root.handlers[:]:
            root.removeHandler(handler)
    handler = logging.StreamHandler(stream)
    handler.setFormatter(ColorFormatter(fmt=fmt, use_color=supports_color(stream)))
    root.addHandler(handler)
    root.setLevel(level if isinstance(level, int) else getattr(logging, level.upper()))
