"""Settings content panel — read-only configuration display."""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import Label, Static

if TYPE_CHECKING:
    from textual.app import ComposeResult


def _setting_line(label: str, value: str, dim: bool = False) -> str:
    """Format a single setting row."""
    color = "#555555" if dim else "#ececec"
    return f" [#555555]{label:<20s}[/] [{color}]{value}[/]"


def _badge(ok: bool) -> str:
    if ok:
        return "[on rgba(74,222,128,0.1)][#4ade80] ● set [/][/]"
    return "[on rgba(248,113,113,0.1)][#f87171] ● not set [/][/]"


class SettingsContent(Widget):
    """Read-only settings organized in grouped panels."""

    def compose(self) -> ComposeResult:
        with Vertical():
            with Horizontal(classes="content-header"):
                yield Label("Settings", classes="content-title")
                yield Static("[#555555]read-only[/]", classes="content-meta")
            yield Static("Loading...", id="settings-body")

    def update_from_config(self, config: dict | None, status: dict | None) -> None:
        """Refresh from /config and /status data."""
        body = self.query_one("#settings-body", Static)
        if config is None:
            body.update("[#f87171]Server unreachable[/]")
            return

        api_key_set = False
        if status:
            api_key_set = status.get("node", {}).get("api_key_set", False)
            if not api_key_set:
                api_key_set = status.get("supervisor", {}).get("api_key_set", False)

        sections = []

        # Credentials
        sections.append("[bold #555555]CREDENTIALS[/]")
        sections.append(f" [#555555]{'API Key':<20s}[/] {_badge(api_key_set)}")
        sections.append("")

        # Endpoints
        sections.append("[bold #555555]ENDPOINTS[/]")
        sections.append(_setting_line("Hub", config.get("hub_endpoint", "—")))
        sections.append(_setting_line("Cloud API", config.get("cloud_api_endpoint", "—")))
        sections.append("")

        # Node
        sections.append("[bold #555555]NODE[/]")
        sections.append(_setting_line("Node ID", config.get("node_id", "—")))
        sections.append(_setting_line("Device", config.get("device", "—")))
        sections.append(_setting_line("Status Port", str(config.get("status_port", "—"))))
        sections.append("")

        # Paths
        sections.append("[bold #555555]PATHS[/]")
        sections.append(_setting_line("Log File", config.get("log_file", "—"), dim=True))
        sections.append(_setting_line("Config File", config.get("config_file", "—"), dim=True))

        body.update("\n".join(sections))
