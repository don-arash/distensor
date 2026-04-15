"""Health content panel — environment checks with pass/fail grid."""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import Label, Static

from distensor_tui.widgets.metric_card import MetricCard

if TYPE_CHECKING:
    from textual.app import ComposeResult


class HealthContent(Widget):
    """Full health check display with summary counters and detail grid."""

    def compose(self) -> ComposeResult:
        with Vertical():
            with Horizontal(classes="content-header"):
                yield Label("Health", classes="content-title")
                yield Static("", id="health-meta", classes="content-meta")
            with Horizontal(classes="health-summary"):
                yield MetricCard("Passing", id="hc-pass")
                yield MetricCard("Failing", id="hc-fail")
                yield MetricCard("Total", id="hc-total")
            yield Static("Loading...", id="health-grid", classes="health-grid")

    def update_from_health(self, data: dict | None) -> None:
        """Refresh from /health data."""
        meta = self.query_one("#health-meta", Static)
        grid = self.query_one("#health-grid", Static)

        if data is None:
            meta.update("")
            grid.update("[#f87171]Server unreachable[/]")
            return

        checks = data.get("checks", [])
        passing = sum(1 for c in checks if c.get("ok", False))
        failing = len(checks) - passing

        self.query_one("#hc-pass", MetricCard).update_value(
            str(passing), unit="", detail=""
        )
        self.query_one("#hc-fail", MetricCard).update_value(
            str(failing), unit="", detail=""
        )
        self.query_one("#hc-total", MetricCard).update_value(
            str(len(checks)), unit="", detail=""
        )

        meta.update(f"[#555555]{len(checks)} checks[/]")

        lines = []
        for check in checks:
            ok = check.get("ok", False)
            name = check.get("name", "?")
            detail = check.get("detail", "")
            if ok:
                icon = "[#4ade80]✓[/]"
                line = f" {icon}  [#ececec]{name:<20s}[/] [#555555]{detail}[/]"
            else:
                icon = "[#f87171]✗[/]"
                line = f" {icon}  [#f87171]{name:<20s}[/] [#f87171]{detail}[/]"
            lines.append(line)

        grid.update("\n".join(lines) if lines else "No checks returned.")
