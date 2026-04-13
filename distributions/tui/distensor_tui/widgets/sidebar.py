"""Sidebar widget — persistent navigation and branding."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.text import Text
from textual.containers import Vertical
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


class NavItem(Static):
    """Single navigation entry."""

    is_active: reactive[bool] = reactive(False)

    def __init__(self, label: str, key: str, *, id: str | None = None) -> None:
        super().__init__(id=id, classes="nav-item")
        self._label = label
        self._key = key

    def render(self) -> Text:
        arrow = "▸" if self.is_active else " "
        return Text(f" {arrow} {self._label:<12s} {self._key}")

    def watch_is_active(self, value: bool) -> None:
        self.set_class(value, "--active")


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
        """Highlight the given page in the nav.

        Args:
            page: Name of the page to mark as active.
        """
        self.active_page = page
        for name, _ in NAV_ITEMS:
            item = self.query_one(f"#nav-{name}", NavItem)
            item.is_active = name == page

    def update_connection(
        self,
        connected: bool,
        node_id: str = "—",
        backend: str = "—",
        memory: str = "",
    ) -> None:
        """Update the connection status display.

        Args:
            connected: Whether the node is connected.
            node_id: Node identifier string.
            backend: Compute backend name.
            memory: Memory size string.
        """
        dot = "[#22c55e]●[/]" if connected else "[#ef4444]●[/]"
        label = "connected" if connected else "disconnected"
        detail = node_id
        if backend != "—":
            detail += f" · {backend}"
        if memory:
            detail += f" · {memory}"
        conn = self.query_one("#conn-status", Static)
        conn.update(f" {dot} {label}\n [#3f3f46]{detail}[/]")
