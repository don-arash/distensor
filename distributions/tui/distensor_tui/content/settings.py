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
    color = "#52525b" if dim else "#e4e4e7"
    return f" [#52525b]{label:<20s}[/] [{color}]{value}[/]"


def _badge(ok: bool) -> str:
    if ok:
        return "[on rgba(34,197,94,0.1)][#22c55e] ● set [/][/]"
    return "[on rgba(239,68,68,0.1)][#ef4444] ● not set [/][/]"


class SettingsContent(Widget):
    """Read-only settings organized in grouped panels."""

    def compose(self) -> ComposeResult:
        with Vertical():
            with Horizontal(classes="content-header"):
                yield Label("Settings", classes="content-title")
                yield Static("[#3f3f46]read-only[/]", classes="content-meta")
            yield Static("Loading...", id="settings-body")

    def update_from_config(self, config: dict | None, status: dict | None) -> None:
        """Refresh from /config and /status data."""
        body = self.query_one("#settings-body", Static)
        if config is None:
            body.update("[#ef4444]Server unreachable[/]")
            return

        api_key_set = False
        if status:
            api_key_set = status.get("node", {}).get("api_key_set", False)
            if not api_key_set:
                api_key_set = status.get("supervisor", {}).get("api_key_set", False)

        sections = []

        # Credentials
        sections.append("[bold #52525b]CREDENTIALS[/]")
        sections.append(f" [#52525b]{'API Key':<20s}[/] {_badge(api_key_set)}")
        sections.append("")

        # Endpoints
        sections.append("[bold #52525b]ENDPOINTS[/]")
        sections.append(_setting_line("Hub", config.get("hub_endpoint", "—")))
        sections.append(_setting_line("Cloud API", config.get("cloud_api_endpoint", "—")))
        sections.append("")

        # Node
        sections.append("[bold #52525b]NODE[/]")
        sections.append(_setting_line("Node ID", config.get("node_id", "—")))
        sections.append(_setting_line("Device", config.get("device", "—")))
        sections.append(_setting_line("Status Port", str(config.get("status_port", "—"))))
        sections.append("")

        # Paths
        sections.append("[bold #52525b]PATHS[/]")
        sections.append(_setting_line("Log File", config.get("log_file", "—"), dim=True))
        sections.append(_setting_line("Config File", config.get("config_file", "—"), dim=True))

        body.update("\n".join(sections))
