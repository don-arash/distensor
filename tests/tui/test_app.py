"""Tests for the main ProviderApp layout and navigation."""

from __future__ import annotations

from unittest import IsolatedAsyncioTestCase

from distensor_tui.app import ProviderApp
from distensor_tui.content.dashboard import DashboardContent
from distensor_tui.content.health import HealthContent
from distensor_tui.content.logs import LogsContent
from distensor_tui.content.settings import SettingsContent
from distensor_tui.widgets.sidebar import Sidebar


class TestAppLayout(IsolatedAsyncioTestCase):

    async def test_has_sidebar(self) -> None:
        app = ProviderApp(host_override="http://127.0.0.1:1")
        async with app.run_test() as pilot:
            sidebar = app.query_one(Sidebar)
            self.assertIsNotNone(sidebar)

    async def test_has_all_content_panels(self) -> None:
        app = ProviderApp(host_override="http://127.0.0.1:1")
        async with app.run_test() as pilot:
            self.assertEqual(len(app.query(DashboardContent)), 1)
            self.assertEqual(len(app.query(HealthContent)), 1)
            self.assertEqual(len(app.query(LogsContent)), 1)
            self.assertEqual(len(app.query(SettingsContent)), 1)

    async def test_dashboard_is_default(self) -> None:
        app = ProviderApp(host_override="http://127.0.0.1:1")
        async with app.run_test() as pilot:
            switcher = app.query_one("#content-switcher")
            self.assertEqual(switcher.current, "panel-dashboard")

    async def test_navigation_keys(self) -> None:
        app = ProviderApp(host_override="http://127.0.0.1:1")
        async with app.run_test() as pilot:
            await pilot.press("h")
            switcher = app.query_one("#content-switcher")
            self.assertEqual(switcher.current, "panel-health")
            await pilot.press("l")
            self.assertEqual(switcher.current, "panel-logs")
            await pilot.press("s")
            self.assertEqual(switcher.current, "panel-settings")
            await pilot.press("d")
            self.assertEqual(switcher.current, "panel-dashboard")
