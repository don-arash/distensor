"""Sidebar widget — persistent navigation and branding."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.text import Text
from textual.containers import Vertical
from textual.css.query import NoMatches
from textual.message import Message
from textual.reactive import reactive
from textual.widget import Widget
from textual.widgets import Label, Static

if TYPE_CHECKING:
    from textual.app import ComposeResult

ASCII_LOGO = """\
╺━━╸╺━━╸╺━━╸
┃▓▓┃┃▓▓┃┃▓▓┃
╺━━╸╺━━╸╺━━╸"""

NAV_ITEMS = [
    ("dashboard", "d"),
    ("health", "h"),
    ("logs", "l"),
    ("settings", "s"),
]


class NavItem(Static, can_focus=True):
    """Single navigation entry — focusable for arrow key navigation."""

    is_active: reactive[bool] = reactive(False)

    class Selected(Message):
        """Posted when a nav item is activated via enter or click."""

        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name

    def __init__(self, label: str, key: str, *, id: str | None = None) -> None:
        super().__init__(id=id, classes="nav-item")
        self._label = label
        self._key = key

    def render(self) -> Text:
        arrow = "▸" if self.is_active else " "
        return Text(f" {arrow} {self._label:<12s} {self._key}")

    def watch_is_active(self, value: bool) -> None:
        self.set_class(value, "--active")

    def _activate(self) -> None:
        self.post_message(self.Selected(self._label))

    async def _on_key(self, event) -> None:
        if event.key == "enter":
            event.stop()
            self._activate()

    async def _on_click(self, event) -> None:
        event.stop()
        self._activate()


class Sidebar(Widget):
    """Persistent sidebar with logo, navigation, and connection status."""

    active_page: reactive[str] = reactive("dashboard")

    def compose(self) -> ComposeResult:
        with Vertical(id="sidebar"):
            yield Static(ASCII_LOGO, id="logo")
            yield Label("disTensor", id="logo-name")
            yield Label("provider node", id="logo-sub")
            for name, key in NAV_ITEMS:
                yield NavItem(name, key, id=f"nav-{name}")
            yield Static("", id="conn-status")

    def on_mount(self) -> None:
        self.set_active(self.active_page)

    def set_active(self, page: str) -> None:
        """Highlight the given page in the nav."""
        self.active_page = page
        for name, _ in NAV_ITEMS:
            item = self.query_one(f"#nav-{name}", NavItem)
            item.is_active = name == page

    def update_connection(
        self,
        connected: bool,
        node_id: str = "—",
        backend: str = "—",
        gpu_type: str = "",
        memory: str = "",
    ) -> None:
        """Update the connection status display."""
        dot = "[#4ade80]●[/]" if connected else "[#f87171]●[/]"
        label = "connected" if connected else "disconnected"
        detail = node_id
        if gpu_type and backend != "—":
            detail += f" · {gpu_type} ({backend})"
        elif backend != "—":
            detail += f" · {backend}"
        if memory:
            detail += f" · {memory}"
        try:
            conn = self.query_one("#conn-status", Static)
        except NoMatches:
            # Background poll fired before compose() finished — skip;
            # the next tick will repaint with fresh data.
            return
        conn.update(f" {dot} {label}\n [#555555]{detail}[/]")
