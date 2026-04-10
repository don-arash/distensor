"""Dashboard screen — the default landing view.

Shows connection status, active work, and live metric tiles,
all sourced from the server's /status and /metrics endpoints.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Footer, Header, Label, Static


class MetricTile(Static):
    """A small box displaying a single metric value."""

    def __init__(self, title: str, value: str = "—", *, id: str | None = None) -> None:
        super().__init__(id=id)
        self._title = title
        self._value = value

    def compose(self) -> ComposeResult:
        yield Label(self._title, classes="tile-title")
        yield Label(self._value, id=f"{self.id}-value" if self.id else None, classes="tile-value")

    def update_value(self, value: str) -> None:
        """Update the displayed value."""
        self._value = value
        value_label = self.query_one(".tile-value", Label)
        value_label.update(value)


class ShardRow(Static):
    """One row in the active-work panel."""

    def __init__(self, shard: dict) -> None:
        super().__init__()
        self._shard = shard

    def compose(self) -> ComposeResult:
        s = self._shard
        text = (
            f"  {s.get('job_id', '?'):16s}  "
            f"stage={s.get('pp_stage', '?')}  "
            f"dp={s.get('dp_rank', 0)} tp={s.get('tp_rank', 0)}  "
            f"layers={s.get('layer_count', 0)}"
        )
        yield Label(text)


class DashboardScreen(Screen):
    """Main dashboard showing node state and metrics."""

    BINDINGS = [
        ("h", "switch_screen('health')", "Health"),
        ("l", "switch_screen('logs')", "Logs"),
        ("s", "switch_screen('settings')", "Settings"),
        ("q", "quit", "Quit"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static("", id="status-bar", classes="status-bar")
        with Horizontal(id="panels"):
            with Vertical(id="work-panel", classes="panel"):
                yield Label("Active Work", classes="panel-title")
                yield Static("idle", id="work-content")
            with Vertical(id="metrics-panel", classes="panel"):
                yield Label("Metrics", classes="panel-title")
                yield MetricTile("GPU Memory", id="mem-tile")
                yield MetricTile("CPU", id="cpu-tile")
                yield MetricTile("Heartbeat", id="hb-tile")
        with Horizontal(id="session-stats"):
            yield Static("shards: 0", id="stat-shards")
            yield Static("loss: —", id="stat-loss")
            yield Static("grad norm: —", id="stat-grad")
        yield Footer()

    def update_from_status(self, status: dict | None, metrics: dict | None) -> None:
        """Refresh all widgets from server data."""
        if status is None:
            self._set_status_bar("server offline", False)
            return

        sup = status.get("supervisor", {})
        node = status.get("node", {})
        work = status.get("work", {})

        # Status bar
        connected = node.get("connected", False)
        dot = "[green]●[/]" if connected else "[red]●[/]"
        node_id = node.get("node_id") or "—"
        backend = node.get("backend", "—")
        uptime = int(sup.get("uptime_seconds", 0))
        h, m = divmod(uptime // 60, 60)
        self._set_status_bar(
            f"  {dot}  {node_id}  |  {backend}  |  {h}h{m:02d}m", connected
        )

        # Work panel
        shards = work.get("shards", [])
        work_content = self.query_one("#work-content", Static)
        if shards:
            lines = []
            for s in shards:
                lines.append(
                    f"  {s.get('job_id', '?'):16s}  "
                    f"stage={s.get('pp_stage', '?')}  "
                    f"dp={s.get('dp_rank', 0)} tp={s.get('tp_rank', 0)}  "
                    f"layers={s.get('layer_count', 0)}"
                )
            work_content.update("\n".join(lines))
        else:
            work_content.update("  idle")

        # Session stats
        self.query_one("#stat-shards", Static).update(f"shards: {len(shards)}")
        loss = work.get("last_loss")
        self.query_one("#stat-loss", Static).update(
            f"loss: {loss:.4f}" if loss is not None else "loss: —"
        )
        grad = work.get("last_grad_norm_max")
        self.query_one("#stat-grad", Static).update(
            f"grad norm: {grad:.4f}" if grad is not None else "grad norm: —"
        )

        # Metrics
        if metrics:
            mem = metrics.get("memory", {})
            alloc_gb = mem.get("allocated_bytes", 0) / (1024**3)
            total_gb = mem.get("total_bytes", 0) / (1024**3)
            util = mem.get("utilization", 0)
            self.query_one("#mem-tile", MetricTile).update_value(
                f"{alloc_gb:.1f} / {total_gb:.1f} GB ({util:.0%})"
            )

            cpu = metrics.get("cpu", {})
            self.query_one("#cpu-tile", MetricTile).update_value(
                f"{cpu.get('utilization', 0):.0%}"
            )

            hb = metrics.get("heartbeat", {})
            age = hb.get("age_seconds")
            hb_text = f"{age:.1f}s ago" if age is not None else "—"
            if not hb.get("last_ok", False) and hb.get("last_error"):
                hb_text += f"  [red]({hb['last_error']})[/]"
            self.query_one("#hb-tile", MetricTile).update_value(hb_text)

    def _set_status_bar(self, text: str, connected: bool) -> None:
        bar = self.query_one("#status-bar", Static)
        bar.update(text)
