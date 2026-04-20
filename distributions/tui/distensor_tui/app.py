"""ProviderApp — the main Textual application.

Uses a persistent sidebar + ContentSwitcher layout. The sidebar and footer
are always visible; content panels swap based on navigation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import ClassVar

from textual.app import App, ComposeResult
from textual.containers import Horizontal
from textual.widgets import ContentSwitcher, Static

from distensor_tui.client import StatusClient
from distensor_tui.content.dashboard import DashboardContent
from distensor_tui.content.health import HealthContent
from distensor_tui.content.logs import LogsContent
from distensor_tui.content.settings import SettingsContent
from distensor_tui.screens.onboarding import OnboardingModal
from distensor_tui.widgets.sidebar import NavItem, Sidebar

logger = logging.getLogger(__name__)

DISTENSOR_DIR = Path.home() / ".distensor"
CONFIG_FILE = DISTENSOR_DIR / "config.toml"
CSS_PATH = Path(__file__).parent / "styles.tcss"

POLL_INTERVAL = 0.5

FOOTER_KEYS = [
    ("↑↓", "navigate"),
    ("d", "dashboard"),
    ("h", "health"),
    ("l", "logs"),
    ("s", "settings"),
    ("q", "quit"),
]


class ProviderApp(App):
    """disTensor provider terminal dashboard."""

    TITLE = "disTensor"
    SUB_TITLE = "provider node"
    CSS_PATH = CSS_PATH

    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
        ("d", "switch_panel('dashboard')", "Dashboard"),
        ("h", "switch_panel('health')", "Health"),
        ("l", "switch_panel('logs')", "Logs"),
        ("s", "switch_panel('settings')", "Settings"),
        ("up", "nav_prev", "Up"),
        ("down", "nav_next", "Down"),
        ("r", "refresh", "Refresh"),
        ("f", "toggle_follow", "Follow"),
        ("c", "clear_logs", "Clear"),
        ("q", "quit", "Quit"),
    ]

    PANEL_ORDER: ClassVar[list[str]] = ["dashboard", "health", "logs", "settings"]

    def __init__(
        self,
        host_override: str | None = None,
        log_level: str = "WARNING",
    ) -> None:
        super().__init__()
        self._client = StatusClient(host_override=host_override)
        self._log_level = log_level
        self._current = "dashboard"

    def compose(self) -> ComposeResult:
        with Horizontal(id="app-layout"):
            yield Sidebar()
            with ContentSwitcher(id="content-switcher", initial="panel-dashboard"):
                yield DashboardContent(id="panel-dashboard")
                yield HealthContent(id="panel-health")
                yield LogsContent(id="panel-logs")
                yield SettingsContent(id="panel-settings")
        yield self._build_footer()

    def _build_footer(self) -> Static:
        parts = []
        for key, label in FOOTER_KEYS:
            parts.append(f"[bold #888888 on #242428] {key} [/] [#555555]{label}[/]")
        return Static("  ".join(parts), id="app-footer")

    async def on_mount(self) -> None:
        needs_onboarding = not self._client.available
        if needs_onboarding:
            cloud_api = self._read_cloud_api()
            self.push_screen(OnboardingModal(cloud_api=cloud_api), self._on_onboarding_done)
        else:
            self.set_interval(POLL_INTERVAL, self._poll)

    @staticmethod
    def _read_cloud_api() -> str:
        """Read cloud_api_endpoint from config.toml directly.

        Used during onboarding when the server isn't running yet and
        the status endpoint is unavailable.
        """
        if not CONFIG_FILE.exists():
            return ""
        try:
            try:
                import tomllib
            except ModuleNotFoundError:
                import tomli as tomllib  # type: ignore[no-redef]
            with CONFIG_FILE.open("rb") as f:
                data = tomllib.load(f)
            server = data.get("server", data)
            return server.get("cloud_api_endpoint", "")
        except Exception:
            logger.debug("Failed to read config.toml for cloud_api", exc_info=True)
            return ""

    def _on_onboarding_done(self, success: bool) -> None:
        if success:
            self.set_interval(POLL_INTERVAL, self._poll)
        else:
            self.exit()

    def on_nav_item_selected(self, message: NavItem.Selected) -> None:
        """Handle click/enter on a sidebar nav item."""
        self.action_switch_panel(message.name)

    def action_switch_panel(self, name: str) -> None:
        """Switch the active content panel."""
        self._current = name
        switcher = self.query_one("#content-switcher", ContentSwitcher)
        switcher.current = f"panel-{name}"
        self.query_one(Sidebar).set_active(name)
        self._update_footer(name)

    def action_nav_prev(self) -> None:
        """Move to the previous panel."""
        idx = self.PANEL_ORDER.index(self._current)
        prev_name = self.PANEL_ORDER[(idx - 1) % len(self.PANEL_ORDER)]
        self.action_switch_panel(prev_name)
        self.query_one(f"#nav-{prev_name}", NavItem).focus()

    def action_nav_next(self) -> None:
        """Move to the next panel."""
        idx = self.PANEL_ORDER.index(self._current)
        next_name = self.PANEL_ORDER[(idx + 1) % len(self.PANEL_ORDER)]
        self.action_switch_panel(next_name)
        self.query_one(f"#nav-{next_name}", NavItem).focus()

    def action_refresh(self) -> None:
        """Force refresh (relevant on health screen)."""
        if self._current == "health":
            self._force_refresh_health()

    def action_toggle_follow(self) -> None:
        """Toggle log follow mode."""
        if self._current == "logs":
            self.query_one(LogsContent).toggle_follow()

    def action_clear_logs(self) -> None:
        """Clear displayed logs."""
        if self._current == "logs":
            self.query_one(LogsContent).clear_logs()

    def _update_footer(self, panel: str) -> None:
        """Update footer to show context-relevant keys."""
        keys = list(FOOTER_KEYS)
        if panel == "health":
            keys.insert(-1, ("r", "refresh"))
        elif panel == "logs":
            keys.insert(-1, ("f", "follow"))
            keys.insert(-1, ("c", "clear"))
        parts = []
        for key, label in keys:
            parts.append(f"[bold #888888 on #242428] {key} [/] [#555555]{label}[/]")
        self.query_one("#app-footer", Static).update("  ".join(parts))

    async def _poll(self) -> None:
        """Poll status endpoint and update the active panel + sidebar."""
        # Always update sidebar connection status
        status = await self._client.get_status()
        sidebar = self.query_one(Sidebar)
        metrics = None
        if status:
            node = status.get("node", {})
            mem = ""
            if self._current == "dashboard":
                metrics = await self._client.get_metrics()
            if metrics:
                total = metrics.get("memory", {}).get("total_bytes", 0)
                if total:
                    mem = f"{total / (1024**3):.0f} GB"
            sidebar.update_connection(
                connected=node.get("connected", False),
                node_id=node.get("node_id") or "—",
                backend=node.get("backend", "—"),
                gpu_type=node.get("gpu_type", ""),
                memory=mem,
            )
        else:
            sidebar.update_connection(connected=False)

        # Update active panel
        if self._current == "dashboard":
            if metrics is None and status:
                metrics = await self._client.get_metrics()
            dash = self.query_one(DashboardContent)
            dash.update_from_status(status, metrics)
            health = await self._client.get_health()
            dash.update_health(health)

        elif self._current == "health":
            health = await self._client.get_health()
            self.query_one(HealthContent).update_from_health(health)

        elif self._current == "logs":
            logs = await self._client.get_logs(tail=200)
            self.query_one(LogsContent).update_from_logs(logs)

        elif self._current == "settings":
            config = await self._client.get_config()
            self.query_one(SettingsContent).update_from_config(config, status)

    def _force_refresh_health(self) -> None:
        """Trigger an immediate health refresh."""
        self.call_later(self._do_refresh_health)

    async def _do_refresh_health(self) -> None:
        health = await self._client.get_health()
        self.query_one(HealthContent).update_from_health(health)

    async def on_unmount(self) -> None:
        await self._client.close()
