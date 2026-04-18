"""Dashboard content panel — metrics, active work, and health strip."""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import Label, Static

from distensor_tui.widgets.health_strip import HealthStrip
from distensor_tui.widgets.metric_card import MetricCard
from distensor_tui.widgets.work_table import WorkTable

if TYPE_CHECKING:
    from textual.app import ComposeResult


class DashboardContent(Widget):
    """Main dashboard view — the default landing panel."""

    def compose(self) -> ComposeResult:
        with Vertical():
            # Header
            with Horizontal(classes="content-header"):
                yield Label("Dashboard", classes="content-title")
                yield Static("", id="dash-meta", classes="content-meta")
            # Metric cards
            with Horizontal(classes="metrics-row"):
                yield MetricCard("GPU Memory", bar_color="amber", id="mc-gpu")
                yield MetricCard("CPU", bar_color="indigo", id="mc-cpu")
                yield MetricCard("Shards", id="mc-shards")
            # Active work
            with Vertical(classes="panel"):
                yield Label("ACTIVE WORK", classes="panel-header")
                yield WorkTable(id="work-table")
            # Health strip
            yield HealthStrip(id="health-strip")

    def update_from_status(self, status: dict | None, metrics: dict | None) -> None:
        """Refresh all widgets from /status and /metrics data."""
        meta = self.query_one("#dash-meta", Static)

        if status is None:
            meta.update("[#f87171]server offline[/]")
            return

        sup = status.get("supervisor", {})
        node = status.get("node", {})
        work = status.get("work", {})

        # Header metadata
        uptime = int(sup.get("uptime_seconds", 0))
        h, m = divmod(uptime // 60, 60)
        accel_text = ""
        backend = node.get("backend", "")
        gpu_type = node.get("gpu_type", "")
        if gpu_type and backend:
            accel_text = f" · [#36b5a0]{gpu_type}[/] [#888888]({backend.upper()})[/]"
        elif backend:
            accel_text = f" · [#36b5a0]{backend.upper()}[/]"
        hb_text = ""
        if metrics:
            hb = metrics.get("heartbeat", {})
            age = hb.get("age_seconds")
            if age is not None:
                hb_text = f" · heartbeat [#4ade80]{age:.1f}s ago[/]"
                if not hb.get("last_ok", False) and hb.get("last_error"):
                    hb_text = f" · heartbeat [#f87171]{hb['last_error']}[/]"
        meta.update(f"uptime [#36b5a0]{h}h{m:02d}m[/]{accel_text}{hb_text}")

        # Metrics
        if metrics:
            mem = metrics.get("memory", {})
            alloc_gb = mem.get("allocated_bytes", 0) / (1024**3)
            total_gb = mem.get("total_bytes", 0) / (1024**3)
            util = mem.get("utilization", 0)
            self.query_one("#mc-gpu", MetricCard).update_value(
                f"{alloc_gb:.1f}", unit=f"/ {total_gb:.1f} GB", bar_pct=round(util * 100)
            )
            cpu = metrics.get("cpu", {})
            cpu_pct = round(cpu.get("utilization", 0) * 100)
            self.query_one("#mc-cpu", MetricCard).update_value(
                str(cpu_pct), unit="%", bar_pct=cpu_pct
            )

        # Shards card
        shards = work.get("shards", [])
        loss = work.get("last_loss")
        grad = work.get("last_grad_norm_max")
        detail_parts = []
        if loss is not None:
            detail_parts.append(f"loss: {loss:.4f}")
        if grad is not None:
            detail_parts.append(f"grad: {grad:.4f}")
        self.query_one("#mc-shards", MetricCard).update_value(
            str(len(shards)),
            unit="active",
            detail=" · ".join(detail_parts) if detail_parts else "no training data",
        )

        # Work table
        self.query_one("#work-table", WorkTable).update_from_shards(shards)

    def update_health(self, data: dict | None) -> None:
        """Update the health strip from /health data."""
        strip = self.query_one("#health-strip", HealthStrip)
        if data:
            strip.update_checks(data.get("checks", []))
