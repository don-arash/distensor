"""HealthStrip widget — inline health check summary for the dashboard."""

from __future__ import annotations

from textual.widgets import Static


class HealthStrip(Static):
    """Compact row of check/cross icons with check names."""

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self._checks: list[dict] = []

    def render(self) -> str:
        if not self._checks:
            return ""
        parts = []
        for check in self._checks:
            ok = check.get("ok", False)
            name = check.get("name", "?")
            icon = "[#22c55e]✓[/]" if ok else "[#ef4444]✗[/]"
            parts.append(f"{icon} {name}")
        return "  ".join(parts)

    def update_checks(self, checks: list[dict]) -> None:
        """Update from /health checks data."""
        self._checks = checks
        self.refresh()
