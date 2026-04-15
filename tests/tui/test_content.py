"""Tests for TUI content panels."""

from __future__ import annotations

from unittest import IsolatedAsyncioTestCase

from distensor_tui.content.dashboard import DashboardContent
from distensor_tui.content.health import HealthContent
from distensor_tui.content.logs import LogsContent
from distensor_tui.content.settings import SettingsContent
from textual.app import App, ComposeResult


class DashboardTestApp(App):
    def compose(self) -> ComposeResult:
        yield DashboardContent()


class TestDashboardContent(IsolatedAsyncioTestCase):
    async def test_renders_metric_cards(self) -> None:
        app = DashboardTestApp()
        async with app.run_test():
            from distensor_tui.widgets.metric_card import MetricCard

            cards = app.query(MetricCard)
            self.assertEqual(len(cards), 3)

    async def test_update_from_status(self) -> None:
        app = DashboardTestApp()
        async with app.run_test():
            content = app.query_one(DashboardContent)
            content.update_from_status(
                status={
                    "supervisor": {"uptime_seconds": 8040},
                    "node": {"connected": True, "node_id": "n1", "backend": "mps"},
                    "work": {
                        "shards": [{"job_id": "j1", "pp_stage": 0, "dp_rank": 0, "tp_rank": 0}],
                        "last_loss": 2.5,
                        "last_grad_norm_max": 0.9,
                    },
                },
                metrics={
                    "memory": {
                        "allocated_bytes": 6_442_450_944,
                        "total_bytes": 8_589_934_592,
                        "utilization": 0.75,
                    },
                    "cpu": {"utilization": 0.34},
                    "heartbeat": {"age_seconds": 1.2, "last_ok": True},
                },
            )
            # Should not raise


class HealthTestApp(App):
    def compose(self) -> ComposeResult:
        yield HealthContent()


class TestHealthContent(IsolatedAsyncioTestCase):
    async def test_update_from_health(self) -> None:
        app = HealthTestApp()
        async with app.run_test():
            content = app.query_one(HealthContent)
            content.update_from_health(
                {
                    "checks": [
                        {"name": "PyTorch", "ok": True, "detail": "2.2.0"},
                        {"name": "NVLink", "ok": False, "detail": "not detected"},
                    ]
                }
            )


class LogsTestApp(App):
    def compose(self) -> ComposeResult:
        yield LogsContent()


class TestLogsContent(IsolatedAsyncioTestCase):
    async def test_update_from_logs(self) -> None:
        app = LogsTestApp()
        async with app.run_test():
            content = app.query_one(LogsContent)
            content.update_from_logs({"lines": ["14:22:01 INFO hello"]})


class SettingsTestApp(App):
    def compose(self) -> ComposeResult:
        yield SettingsContent()


class TestSettingsContent(IsolatedAsyncioTestCase):
    async def test_update_from_config(self) -> None:
        app = SettingsTestApp()
        async with app.run_test():
            content = app.query_one(SettingsContent)
            content.update_from_config(
                config={"hub_endpoint": "hub:50051", "cloud_api_endpoint": "https://api.dt.com"},
                status={"node": {"api_key_set": True}},
            )
