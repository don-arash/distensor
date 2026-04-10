"""Health screen — environment sanity checks.

Reads from /health and renders each check as green/red with detail.
Press 'r' to re-run checks.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.screen import Screen
from textual.widgets import Footer, Header, Label, Static


class HealthScreen(Screen):
    """Shows environment health checks from the server."""

    BINDINGS = [
        ("d", "switch_screen('dashboard')", "Dashboard"),
        ("l", "switch_screen('logs')", "Logs"),
        ("s", "switch_screen('settings')", "Settings"),
        ("r", "refresh_health", "Refresh"),
        ("q", "quit", "Quit"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Label("  Environment Health", classes="screen-title")
        yield Static("Loading...", id="health-grid")
        yield Footer()

    def update_from_health(self, data: dict | None) -> None:
        """Refresh the check grid from /health data."""
        grid = self.query_one("#health-grid", Static)
        if data is None:
            grid.update("[red]Server unreachable[/]")
            return

        checks = data.get("checks", [])
        lines = []
        for check in checks:
            ok = check.get("ok", False)
            icon = "[green]✓[/]" if ok else "[red]✗[/]"
            name = check.get("name", "unknown")
            detail = check.get("detail", "")
            lines.append(f"  {icon}  {name:20s}  {detail}")

        grid.update("\n".join(lines) if lines else "No checks returned.")

    def action_refresh_health(self) -> None:
        """Trigger a health data refresh from the app."""
        self.app.refresh_health()  # type: ignore[attr-defined]
