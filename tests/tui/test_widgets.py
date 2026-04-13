"""Tests for TUI widgets."""

from __future__ import annotations

from unittest import IsolatedAsyncioTestCase

from textual.app import App, ComposeResult

from distensor_tui.widgets.sidebar import Sidebar


class SidebarTestApp(App):
    def compose(self) -> ComposeResult:
        yield Sidebar()


class TestSidebar(IsolatedAsyncioTestCase):

    async def test_sidebar_renders_logo(self) -> None:
        app = SidebarTestApp()
        async with app.run_test() as pilot:
            sidebar = app.query_one(Sidebar)
            self.assertIsNotNone(sidebar)
            logo = app.query_one("#logo")
            self.assertIn("╺━━╸", logo.render().plain)

    async def test_sidebar_nav_items(self) -> None:
        app = SidebarTestApp()
        async with app.run_test() as pilot:
            items = app.query(".nav-item")
            self.assertEqual(len(items), 4)

    async def test_sidebar_set_active(self) -> None:
        app = SidebarTestApp()
        async with app.run_test() as pilot:
            sidebar = app.query_one(Sidebar)
            sidebar.set_active("health")
            active = app.query(".nav-item.--active")
            self.assertEqual(len(active), 1)
            self.assertIn("health", active[0].render().plain)

    async def test_sidebar_update_connection(self) -> None:
        app = SidebarTestApp()
        async with app.run_test() as pilot:
            sidebar = app.query_one(Sidebar)
            sidebar.update_connection(
                connected=True, node_id="node-abc", backend="mps", memory="8 GB"
            )
            conn = app.query_one("#conn-status")
            text = conn.render().plain
            self.assertIn("node-abc", text)
