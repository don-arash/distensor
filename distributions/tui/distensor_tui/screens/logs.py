"""Logs screen — live tail of the supervisor's log file.

Pulls from /logs?tail=N and polls for new lines.
'f' toggles follow mode, '/' searches, 'c' clears the view.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.screen import Screen
from textual.widgets import Footer, Header, Label, Static


class LogsScreen(Screen):
    """Live log viewer fed from the status endpoint."""

    BINDINGS = [
        ("d", "switch_screen('dashboard')", "Dashboard"),
        ("h", "switch_screen('health')", "Health"),
        ("s", "switch_screen('settings')", "Settings"),
        ("f", "toggle_follow", "Follow"),
        ("c", "clear_logs", "Clear"),
        ("q", "quit", "Quit"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._follow = True
        self._lines: list[str] = []

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Label("  Logs [follow]", id="logs-title", classes="screen-title")
        yield Static("", id="log-content", classes="log-view")
        yield Footer()

    def update_from_logs(self, data: dict | None) -> None:
        """Refresh log content from /logs data."""
        content = self.query_one("#log-content", Static)
        if data is None:
            content.update("[red]Server unreachable[/]")
            return

        lines = data.get("lines", [])
        if lines:
            self._lines = lines
        if self._follow:
            content.update("\n".join(self._lines[-200:]))

    def action_toggle_follow(self) -> None:
        """Toggle auto-scroll follow mode."""
        self._follow = not self._follow
        title = self.query_one("#logs-title", Label)
        mode = "follow" if self._follow else "paused"
        title.update(f"  Logs [{mode}]")

    def action_clear_logs(self) -> None:
        """Clear the displayed log lines."""
        self._lines = []
        self.query_one("#log-content", Static).update("")
