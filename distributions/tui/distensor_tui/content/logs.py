"""Logs content panel — live log tail with follow mode."""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import Label, Static

from distensor_tui.widgets.log_viewer import LogViewer

if TYPE_CHECKING:
    from textual.app import ComposeResult


class LogsContent(Widget):
    """Log viewer panel with follow/pause toggle."""

    def compose(self) -> ComposeResult:
        with Vertical():
            with Horizontal(classes="content-header"):
                yield Label("Logs", classes="content-title")
                yield Static("", id="logs-meta", classes="content-meta")
            yield LogViewer(id="log-viewer")

    def on_mount(self) -> None:
        self._update_meta()

    def update_from_logs(self, data: dict | None) -> None:
        """Refresh from /logs data."""
        viewer = self.query_one("#log-viewer", LogViewer)
        if data is None:
            return
        lines = data.get("lines", [])
        if lines:
            viewer.update_lines(lines)
        self._update_meta()

    def toggle_follow(self) -> None:
        """Toggle log follow mode."""
        self.query_one("#log-viewer", LogViewer).toggle_follow()
        self._update_meta()

    def clear_logs(self) -> None:
        """Clear displayed logs."""
        self.query_one("#log-viewer", LogViewer).clear()

    @property
    def follow(self) -> bool:
        return self.query_one("#log-viewer", LogViewer).follow

    def _update_meta(self) -> None:
        viewer = self.query_one("#log-viewer", LogViewer)
        if viewer.follow:
            badge = "[on rgba(74,222,128,0.15)][#4ade80] ● follow [/][/]"
        else:
            badge = "[on rgba(251,191,36,0.15)][#fbbf24] ● paused [/][/]"
        meta = self.query_one("#logs-meta", Static)
        meta.update(f"{badge}  [#555555][f] toggle · [c] clear[/]")
