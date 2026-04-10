"""Settings screen — read-only configuration display (v1).

Actions (rotate key, restart, quit) land in M3.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.screen import Screen
from textual.widgets import Footer, Header, Label, Static


class SettingsScreen(Screen):
    """Read-only settings display from /config and /status."""

    BINDINGS = [
        ("d", "switch_screen('dashboard')", "Dashboard"),
        ("h", "switch_screen('health')", "Health"),
        ("l", "switch_screen('logs')", "Logs"),
        ("q", "quit", "Quit"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Label("  Settings", classes="screen-title")
        yield Static("Loading...", id="settings-content")
        yield Footer()

    def update_from_config(self, config: dict | None, status: dict | None) -> None:
        """Refresh settings display from /config and /status data."""
        content = self.query_one("#settings-content", Static)
        if config is None:
            content.update("[red]Server unreachable[/]")
            return

        api_key_set = False
        if status:
            api_key_set = status.get("node", {}).get("api_key_set", False)
            if not api_key_set:
                api_key_set = status.get("supervisor", {}).get("api_key_set", False)

        key_display = "[green]●[/] set" if api_key_set else "[red]●[/] not set"

        lines = [
            f"  API key          {key_display}",
            f"  Hub endpoint     {config.get('hub_endpoint', '—')}",
            f"  Cloud API        {config.get('cloud_api_endpoint', '—')}",
            f"  Device           {config.get('device', '—')}",
            f"  Node ID          {config.get('node_id', '—')}",
            f"  Status port      {config.get('status_port', '—')}",
            f"  Log file         {config.get('log_file', '—')}",
            f"  Config file      {config.get('config_file', '—')}",
            f"  Data source      local server",
        ]
        content.update("\n".join(lines))
