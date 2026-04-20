"""Tests for TUI widgets."""

from __future__ import annotations

from unittest import IsolatedAsyncioTestCase

from distensor_tui.widgets.health_strip import HealthStrip
from distensor_tui.widgets.log_viewer import LogViewer
from distensor_tui.widgets.metric_card import MetricCard
from distensor_tui.widgets.sidebar import Sidebar
from distensor_tui.widgets.work_table import WorkTable
from textual.app import App, ComposeResult


class SidebarTestApp(App):
    def compose(self) -> ComposeResult:
        yield Sidebar()


class TestSidebar(IsolatedAsyncioTestCase):
    async def test_sidebar_renders_logo(self) -> None:
        app = SidebarTestApp()
        async with app.run_test():
            sidebar = app.query_one(Sidebar)
            self.assertIsNotNone(sidebar)
            logo = app.query_one("#logo")
            self.assertIn("╺━━╸", logo.render().plain)

    async def test_sidebar_nav_items(self) -> None:
        app = SidebarTestApp()
        async with app.run_test():
            items = app.query(".nav-item")
            self.assertEqual(len(items), 4)

    async def test_sidebar_set_active(self) -> None:
        app = SidebarTestApp()
        async with app.run_test():
            sidebar = app.query_one(Sidebar)
            sidebar.set_active("health")
            active = app.query(".nav-item.--active")
            self.assertEqual(len(active), 1)
            self.assertIn("health", active[0].render().plain)

    async def test_sidebar_update_connection(self) -> None:
        app = SidebarTestApp()
        async with app.run_test():
            sidebar = app.query_one(Sidebar)
            sidebar.update_connection(
                connected=True, node_id="node-abc", backend="mps", memory="8 GB"
            )
            conn = app.query_one("#conn-status")
            text = conn.render().plain
            self.assertIn("node-abc", text)

    async def test_sidebar_shows_gpu_type(self) -> None:
        app = SidebarTestApp()
        async with app.run_test():
            sidebar = app.query_one(Sidebar)
            sidebar.update_connection(
                connected=True,
                node_id="node-abc",
                backend="mps",
                gpu_type="Apple M4 Pro",
                memory="36 GB",
            )
            text = app.query_one("#conn-status").render().plain
            self.assertIn("Apple M4 Pro", text)
            self.assertIn("mps", text)


class MetricCardTestApp(App):
    def compose(self) -> ComposeResult:
        yield MetricCard("GPU Memory", id="gpu")


class TestMetricCard(IsolatedAsyncioTestCase):
    async def test_renders_label(self) -> None:
        app = MetricCardTestApp()
        async with app.run_test():
            card = app.query_one("#gpu", MetricCard)
            text = card.render()
            self.assertIn("GPU Memory", text)

    async def test_update_value(self) -> None:
        app = MetricCardTestApp()
        async with app.run_test():
            card = app.query_one("#gpu", MetricCard)
            card.update_value("6.2", unit="/ 8.0 GB", bar_pct=77)
            text = card.render()
            self.assertIn("6.2", text)
            self.assertIn("8.0 GB", text)

    async def test_update_value_with_detail(self) -> None:
        app = MetricCardTestApp()
        async with app.run_test():
            card = app.query_one("#gpu", MetricCard)
            card.update_value("2", unit="active", detail="loss: 2.34")
            text = card.render()
            self.assertIn("loss: 2.34", text)


class WorkTableTestApp(App):
    def compose(self) -> ComposeResult:
        yield WorkTable(id="work")


class TestWorkTable(IsolatedAsyncioTestCase):
    async def test_idle_state(self) -> None:
        app = WorkTableTestApp()
        async with app.run_test():
            table = app.query_one("#work", WorkTable)
            table.update_from_shards([])
            text = table.render()
            self.assertIn("waiting for work", text)

    async def test_active_shards(self) -> None:
        app = WorkTableTestApp()
        async with app.run_test():
            table = app.query_one("#work", WorkTable)
            table.update_from_shards(
                [
                    {"job_id": "llama-7b", "pp_stage": 1, "dp_rank": 0, "tp_rank": 0},
                    {"job_id": "llama-7b", "pp_stage": 2, "dp_rank": 0, "tp_rank": 1},
                ]
            )
            text = table.render()
            self.assertIn("llama-7b", text)
            self.assertIn("running", text)


class HealthStripTestApp(App):
    def compose(self) -> ComposeResult:
        yield HealthStrip(id="hs")


class TestHealthStrip(IsolatedAsyncioTestCase):
    async def test_renders_checks(self) -> None:
        app = HealthStripTestApp()
        async with app.run_test():
            strip = app.query_one("#hs", HealthStrip)
            strip.update_checks(
                [
                    {"name": "PyTorch", "ok": True},
                    {"name": "NVLink", "ok": False},
                ]
            )
            text = strip.render()
            self.assertIn("PyTorch", text)
            self.assertIn("NVLink", text)

    async def test_empty_checks(self) -> None:
        app = HealthStripTestApp()
        async with app.run_test():
            strip = app.query_one("#hs", HealthStrip)
            strip.update_checks([])
            text = strip.render()
            self.assertEqual(text.strip(), "")


class LogViewerTestApp(App):
    def compose(self) -> ComposeResult:
        yield LogViewer(id="lv")


class TestLogViewer(IsolatedAsyncioTestCase):
    async def test_renders_lines(self) -> None:
        app = LogViewerTestApp()
        async with app.run_test():
            viewer = app.query_one("#lv", LogViewer)
            viewer.update_lines(
                [
                    "2026-04-13 14:22:01 INFO Supervisor started",
                    "2026-04-13 14:22:02 WARN Slow heartbeat",
                ]
            )
            text = viewer.render()
            self.assertIn("Supervisor started", text)
            self.assertIn("Slow heartbeat", text)

    async def test_follow_mode(self) -> None:
        app = LogViewerTestApp()
        async with app.run_test():
            viewer = app.query_one("#lv", LogViewer)
            self.assertTrue(viewer.follow)
            viewer.toggle_follow()
            self.assertFalse(viewer.follow)
            viewer.toggle_follow()
            self.assertTrue(viewer.follow)

    async def test_clear(self) -> None:
        app = LogViewerTestApp()
        async with app.run_test():
            viewer = app.query_one("#lv", LogViewer)
            viewer.update_lines(["line 1", "line 2"])
            viewer.clear()
            text = viewer.render()
            self.assertEqual(text.strip(), "")
