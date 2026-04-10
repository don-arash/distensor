"""ProviderApp — the main Textual application.

Owns the four screens (Dashboard, Health, Logs, Settings),
the StatusClient, and the poll timer that drives live updates.
"""

from __future__ import annotations

from pathlib import Path

from textual.app import App, ComposeResult
from textual.widgets import Footer, Header

from distensor_tui.client import StatusClient
from distensor_tui.screens.dashboard import DashboardScreen
from distensor_tui.screens.health import HealthScreen
from distensor_tui.screens.logs import LogsScreen
from distensor_tui.screens.onboarding import OnboardingModal
from distensor_tui.screens.settings import SettingsScreen

CSS_PATH = Path(__file__).parent / "styles.tcss"

POLL_INTERVAL = 0.5  # seconds


class ProviderApp(App):
    """disTensor provider terminal dashboard."""

    TITLE = "disTensor"
    SUB_TITLE = "provider node"
    CSS_PATH = CSS_PATH

    SCREENS = {
        "dashboard": DashboardScreen,
        "health": HealthScreen,
        "logs": LogsScreen,
        "settings": SettingsScreen,
    }

    def __init__(
        self,
        host_override: str | None = None,
        log_level: str = "WARNING",
    ) -> None:
        super().__init__()
        self._client = StatusClient(host_override=host_override)
        self._log_level = log_level

    async def on_mount(self) -> None:
        """Called when the app is mounted."""
        # Check if we should show onboarding
        needs_onboarding = not self._client.available

        if needs_onboarding:
            # Fetch cloud API URL from config if server is available
            cloud_api = ""
            config = await self._client.get_config()
            if config:
                cloud_api = config.get("cloud_api_endpoint", "")
            self.push_screen(OnboardingModal(cloud_api=cloud_api), self._on_onboarding_done)
        else:
            self.push_screen("dashboard")
            self.set_interval(POLL_INTERVAL, self._poll)

    def _on_onboarding_done(self, success: bool) -> None:
        """Handle onboarding completion."""
        if success:
            self.push_screen("dashboard")
            self.set_interval(POLL_INTERVAL, self._poll)
        else:
            self.exit()

    async def _poll(self) -> None:
        """Poll the status endpoint and update the active screen."""
        screen = self.screen

        if isinstance(screen, DashboardScreen):
            status = await self._client.get_status()
            metrics = await self._client.get_metrics()
            screen.update_from_status(status, metrics)

        elif isinstance(screen, HealthScreen):
            health = await self._client.get_health()
            screen.update_from_health(health)

        elif isinstance(screen, LogsScreen):
            logs = await self._client.get_logs(tail=200)
            screen.update_from_logs(logs)

        elif isinstance(screen, SettingsScreen):
            config = await self._client.get_config()
            status = await self._client.get_status()
            screen.update_from_config(config, status)

    async def refresh_health(self) -> None:
        """Force-refresh health data (called by Health screen on 'r')."""
        screen = self.screen
        if isinstance(screen, HealthScreen):
            health = await self._client.get_health()
            screen.update_from_health(health)

    async def on_unmount(self) -> None:
        """Clean up the HTTP client."""
        await self._client.close()
