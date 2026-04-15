"""Content panels for the TUI — one per navigation destination."""

from distensor_tui.content.dashboard import DashboardContent
from distensor_tui.content.health import HealthContent
from distensor_tui.content.logs import LogsContent
from distensor_tui.content.settings import SettingsContent

__all__ = ["DashboardContent", "HealthContent", "LogsContent", "SettingsContent"]
