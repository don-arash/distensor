"""LogViewer widget — structured, color-coded log display."""

from __future__ import annotations

import re

from textual.widgets import Static

_LOG_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}\s+)?(\d{2}:\d{2}:\d{2})?\s*(DEBUG|INFO|WARN(?:ING)?|ERROR)\s+(.*)$",
    re.IGNORECASE,
)

_LEVEL_COLORS = {
    "INFO": "#6366f1",
    "WARN": "#f59e0b",
    "WARNING": "#f59e0b",
    "ERROR": "#ef4444",
    "DEBUG": "#3f3f46",
}


class LogViewer(Static):
    """Displays log lines with timestamp, level coloring, and follow mode."""

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self._lines: list[str] = []
        self.follow: bool = True

    def render(self) -> str:
        if not self._lines:
            return ""
        rendered = []
        for raw in self._lines[-200:]:
            rendered.append(self._format_line(raw))
        return "\n".join(rendered)

    def update_lines(self, lines: list[str]) -> None:
        """Replace displayed lines."""
        if self.follow:
            self._lines = lines
            self.refresh()

    def toggle_follow(self) -> None:
        """Toggle follow/pause mode."""
        self.follow = not self.follow

    def clear(self) -> None:
        """Clear all displayed lines."""
        self._lines = []
        self.refresh()

    @staticmethod
    def _format_line(raw: str) -> str:
        m = _LOG_RE.match(raw.strip())
        if not m:
            return f"[#71717a]{raw}[/]"
        _, ts, level, msg = m.groups()
        ts_str = ts or ""
        level_upper = level.upper()
        if level_upper == "WARNING":
            level_upper = "WARN"
        color = _LEVEL_COLORS.get(level.upper(), "#71717a")
        return (
            f"[#3f3f46]{ts_str:<9s}[/]"
            f"[bold {color}]{level_upper:<6s}[/]"
            f"[#a1a1aa]{msg}[/]"
        )
