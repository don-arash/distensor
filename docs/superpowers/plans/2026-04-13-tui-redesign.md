# TUI Redesign (Warm Operator) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Redesign the disTensor provider TUI with a persistent sidebar layout, Warm Operator color palette (amber/indigo), ASCII branding, structured data displays, and a polished footer bar.

**Architecture:** Replace the current multi-Screen approach with a single App layout using Textual's `ContentSwitcher` to swap content panels while keeping the sidebar and footer always visible. Extract reusable widgets (MetricCard, WorkTable, HealthStrip, LogViewer) into a `widgets/` subpackage. Restyle everything via `styles.tcss` using the Warm Operator palette.

**Tech Stack:** Python 3.10+, Textual >=0.50, httpx

**Spec:** `docs/superpowers/specs/2026-04-13-tui-redesign-design.md`

---

## File Structure

### New files
- `distributions/tui/distensor_tui/widgets/__init__.py` — Widget exports
- `distributions/tui/distensor_tui/widgets/sidebar.py` — `Sidebar` widget (logo, nav, connection status)
- `distributions/tui/distensor_tui/widgets/metric_card.py` — `MetricCard` widget (label, big value, bar, detail)
- `distributions/tui/distensor_tui/widgets/work_table.py` — `WorkTable` widget (columnar shard display or idle state)
- `distributions/tui/distensor_tui/widgets/health_strip.py` — `HealthStrip` widget (inline check summary for dashboard)
- `distributions/tui/distensor_tui/widgets/log_viewer.py` — `LogViewer` widget (structured, color-coded log lines)
- `distributions/tui/distensor_tui/content/__init__.py` — Content panel exports
- `distributions/tui/distensor_tui/content/dashboard.py` — `DashboardContent` panel
- `distributions/tui/distensor_tui/content/health.py` — `HealthContent` panel
- `distributions/tui/distensor_tui/content/logs.py` — `LogsContent` panel
- `distributions/tui/distensor_tui/content/settings.py` — `SettingsContent` panel
- `tests/tui/test_widgets.py` — Widget unit tests
- `tests/tui/test_content.py` — Content panel tests
- `tests/tui/test_app.py` — App-level integration tests

### Modified files
- `distributions/tui/distensor_tui/styles.tcss` — Complete rewrite with Warm Operator palette
- `distributions/tui/distensor_tui/app.py` — Rewrite to use sidebar + ContentSwitcher layout
- `distributions/tui/distensor_tui/screens/onboarding.py` — Restyle to Warm Operator palette

### Deleted files
- `distributions/tui/distensor_tui/screens/dashboard.py` — Replaced by `content/dashboard.py`
- `distributions/tui/distensor_tui/screens/health.py` — Replaced by `content/health.py`
- `distributions/tui/distensor_tui/screens/logs.py` — Replaced by `content/logs.py`
- `distributions/tui/distensor_tui/screens/settings.py` — Replaced by `content/settings.py`

### Unchanged files
- `distributions/tui/distensor_tui/__init__.py`
- `distributions/tui/distensor_tui/__main__.py`
- `distributions/tui/distensor_tui/client.py`
- `distributions/tui/pyproject.toml`

---

### Task 1: Styles — Warm Operator palette

**Files:**
- Modify: `distributions/tui/distensor_tui/styles.tcss`

- [ ] **Step 1: Rewrite styles.tcss with the full Warm Operator theme**

```tcss
/* disTensor TUI — Warm Operator theme */

Screen {
    background: #0c0c10;
}

/* ── Sidebar ────────────────────────────────────────── */

#sidebar {
    width: 26;
    border-right: solid #1e1e2a;
    background: #0c0c10;
    padding: 1 1 0 1;
}

#logo {
    color: #f59e0b;
    margin: 0 0 0 0;
}

#logo-name {
    color: #e4e4e7;
    text-style: bold;
    margin: 0 0 0 0;
}

#logo-sub {
    color: #3f3f46;
    margin: 0 0 1 0;
}

.nav-item {
    padding: 0 1;
    height: 1;
    color: #71717a;
}

.nav-item.--active {
    color: #f59e0b;
    background: rgba(245, 158, 11, 0.08);
    text-style: bold;
}

.nav-key {
    color: #3f3f46;
    dock: right;
}

#conn-status {
    margin: 1 0 0 0;
    dock: bottom;
    height: 3;
    border-top: solid #1e1e2a;
    padding: 1 1 0 1;
}

.conn-dot-on {
    color: #22c55e;
}

.conn-dot-off {
    color: #ef4444;
}

.conn-detail {
    color: #3f3f46;
}

/* ── Main content area ──────────────────────────────── */

#main-area {
    height: 1fr;
}

.content-header {
    height: 3;
    padding: 1 1 0 1;
    border-bottom: solid #1e1e2a;
}

.content-title {
    text-style: bold;
    color: #e4e4e7;
}

.content-meta {
    color: #52525b;
    dock: right;
}

/* ── Metric cards ───────────────────────────────────── */

.metrics-row {
    height: auto;
    padding: 1 1 0 1;
}

MetricCard {
    height: 5;
    border: solid #1e1e2a;
    padding: 0 1;
    margin: 0 1 0 0;
    width: 1fr;
}

.mc-label {
    color: #52525b;
    text-style: bold;
}

.mc-value {
    color: #e4e4e7;
    text-style: bold;
}

.mc-unit {
    color: #52525b;
}

.mc-detail {
    color: #52525b;
}

ProgressBar Bar {
    color: #f59e0b;
    background: #1e1e2a;
}

ProgressBar.-indigo Bar {
    color: #6366f1;
}

/* ── Panels (work table, health grid, settings groups) ── */

.panel {
    border: solid #1e1e2a;
    margin: 1 1 0 1;
    padding: 1;
}

.panel-header {
    color: #52525b;
    text-style: bold;
    margin: 0 0 1 0;
}

/* Table styling */
.tbl-head {
    color: #3f3f46;
    text-style: bold;
    height: 1;
}

.tbl-row {
    height: 1;
    border-bottom: solid #16161e;
}

.col-name {
    color: #e4e4e7;
}

.col-dim {
    color: #71717a;
}

.col-ok {
    color: #22c55e;
}

.col-err {
    color: #ef4444;
}

/* Idle state */
.idle-message {
    color: #3f3f46;
    text-align: center;
    padding: 2 0;
}

/* ── Health ──────────────────────────────────────────── */

.health-summary {
    height: auto;
    padding: 1;
}

.health-grid {
    padding: 0 1;
}

.health-item {
    height: 1;
    padding: 0 1;
}

.health-item.--fail {
    color: #ef4444;
}

.health-pass {
    color: #22c55e;
}

.health-fail {
    color: #ef4444;
}

.health-name {
    color: #e4e4e7;
}

.health-detail {
    color: #52525b;
    dock: right;
}

/* ── Health strip (dashboard inline) ────────────────── */

#health-strip {
    height: 1;
    padding: 0 1;
    margin: 1 1 0 1;
}

/* ── Logs ────────────────────────────────────────────── */

#log-viewer {
    padding: 0 1;
    height: 1fr;
    overflow-y: auto;
}

.log-ts {
    color: #3f3f46;
}

.log-info {
    color: #6366f1;
    text-style: bold;
}

.log-warn {
    color: #f59e0b;
    text-style: bold;
}

.log-error {
    color: #ef4444;
    text-style: bold;
}

.log-debug {
    color: #3f3f46;
}

.log-msg {
    color: #a1a1aa;
}

.log-mode-follow {
    background: rgba(34, 197, 94, 0.15);
    color: #22c55e;
}

.log-mode-paused {
    background: rgba(245, 158, 11, 0.15);
    color: #f59e0b;
}

/* ── Settings ────────────────────────────────────────── */

.setting-row {
    height: 1;
    padding: 0 1;
    border-bottom: solid #16161e;
}

.setting-label {
    color: #52525b;
    width: 22;
}

.setting-value {
    color: #e4e4e7;
}

.setting-value.--dim {
    color: #52525b;
}

.badge-ok {
    background: rgba(34, 197, 94, 0.1);
    color: #22c55e;
}

.badge-err {
    background: rgba(239, 68, 68, 0.1);
    color: #ef4444;
}

/* ── Footer ──────────────────────────────────────────── */

#app-footer {
    dock: bottom;
    height: 1;
    background: #0a0a0e;
    border-top: solid #1e1e2a;
    padding: 0 1;
    color: #3f3f46;
}

.footer-key {
    color: #71717a;
    background: #1e1e2a;
    text-style: bold;
}

/* ── Onboarding ──────────────────────────────────────── */

#onboarding-container {
    width: 64;
    max-height: 80%;
    border: thick #f59e0b;
    background: #0c0c10;
    padding: 1 2;
}

#onboarding-container Label {
    width: 100%;
    margin: 0 0 1 0;
}

#onboarding-container Input {
    width: 100%;
    margin: 0 0 1 0;
    background: #18181b;
    border: solid #1e1e2a;
}

#onboarding-container Button {
    margin: 0 1;
}

#onboarding-container .--primary {
    background: #f59e0b;
    color: #0c0c10;
}

.error-text {
    color: #ef4444;
}

.success-text {
    color: #22c55e;
}
```

- [ ] **Step 2: Commit**

```bash
git add distributions/tui/distensor_tui/styles.tcss
git commit -m "style(tui): rewrite styles.tcss with Warm Operator palette"
```

---

### Task 2: Sidebar widget

**Files:**
- Create: `distributions/tui/distensor_tui/widgets/__init__.py`
- Create: `distributions/tui/distensor_tui/widgets/sidebar.py`
- Create: `tests/tui/__init__.py`
- Create: `tests/tui/test_widgets.py`

- [ ] **Step 1: Create widgets package init**

```python
"""Reusable TUI widgets."""

from distensor_tui.widgets.sidebar import Sidebar

__all__ = ["Sidebar"]
```

- [ ] **Step 2: Write the failing test for Sidebar**

`tests/tui/__init__.py`:
```python
"""TUI tests."""
```

`tests/tui/test_widgets.py`:
```python
"""Tests for TUI widgets."""

from __future__ import annotations

import asyncio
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
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `cd /Users/arash/workspace/distensor && python -m pytest tests/tui/test_widgets.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'distensor_tui.widgets.sidebar'`

- [ ] **Step 4: Implement Sidebar widget**

`distributions/tui/distensor_tui/widgets/sidebar.py`:
```python
"""Sidebar widget — persistent navigation and branding."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.reactive import reactive
from textual.widget import Widget
from textual.widgets import Label, Static


ASCII_LOGO = """\
╺━━╸╺━━╸╺━━╸
┃▓▓┃┃▓▓┃┃▓▓┃
╺━━╸╺━━╸╺━━╸"""

NAV_ITEMS = [
    ("dashboard", "d"),
    ("health", "h"),
    ("logs", "l"),
    ("settings", "s"),
]


class NavItem(Static):
    """Single navigation entry."""

    is_active: reactive[bool] = reactive(False)

    def __init__(self, label: str, key: str, *, id: str | None = None) -> None:
        super().__init__(id=id, classes="nav-item")
        self._label = label
        self._key = key

    def render(self) -> str:
        arrow = "▸" if self.is_active else " "
        return f" {arrow} {self._label:<12s} {self._key}"

    def watch_is_active(self, value: bool) -> None:
        self.set_class(value, "--active")


class Sidebar(Widget):
    """Persistent sidebar with logo, navigation, and connection status."""

    active_page: reactive[str] = reactive("dashboard")

    def compose(self) -> ComposeResult:
        with Vertical(id="sidebar"):
            yield Static(ASCII_LOGO, id="logo")
            yield Label("disTensor", id="logo-name")
            yield Label("provider node", id="logo-sub")
            for name, key in NAV_ITEMS:
                yield NavItem(name, key, id=f"nav-{name}")
            yield Static("", id="conn-status")

    def on_mount(self) -> None:
        self.set_active(self.active_page)

    def set_active(self, page: str) -> None:
        """Highlight the given page in the nav."""
        self.active_page = page
        for name, _ in NAV_ITEMS:
            item = self.query_one(f"#nav-{name}", NavItem)
            item.is_active = name == page

    def update_connection(
        self,
        connected: bool,
        node_id: str = "—",
        backend: str = "—",
        memory: str = "",
    ) -> None:
        """Update the connection status display."""
        dot = "[#22c55e]●[/]" if connected else "[#ef4444]●[/]"
        label = "connected" if connected else "disconnected"
        detail = node_id
        if backend != "—":
            detail += f" · {backend}"
        if memory:
            detail += f" · {memory}"
        conn = self.query_one("#conn-status", Static)
        conn.update(f" {dot} {label}\n [#3f3f46]{detail}[/]")
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd /Users/arash/workspace/distensor && python -m pytest tests/tui/test_widgets.py -v`
Expected: PASS (4 tests)

- [ ] **Step 6: Commit**

```bash
git add distributions/tui/distensor_tui/widgets/ tests/tui/
git commit -m "feat(tui): add Sidebar widget with logo, nav, and connection status"
```

---

### Task 3: MetricCard widget

**Files:**
- Create: `distributions/tui/distensor_tui/widgets/metric_card.py`
- Modify: `distributions/tui/distensor_tui/widgets/__init__.py`
- Modify: `tests/tui/test_widgets.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/tui/test_widgets.py`:
```python
from distensor_tui.widgets.metric_card import MetricCard


class MetricCardTestApp(App):
    def compose(self) -> ComposeResult:
        yield MetricCard("GPU Memory", id="gpu")


class TestMetricCard(IsolatedAsyncioTestCase):

    async def test_renders_label(self) -> None:
        app = MetricCardTestApp()
        async with app.run_test() as pilot:
            card = app.query_one("#gpu", MetricCard)
            text = card.render().plain
            self.assertIn("GPU Memory", text)

    async def test_update_value(self) -> None:
        app = MetricCardTestApp()
        async with app.run_test() as pilot:
            card = app.query_one("#gpu", MetricCard)
            card.update_value("6.2", unit="/ 8.0 GB", bar_pct=77)
            text = card.render().plain
            self.assertIn("6.2", text)
            self.assertIn("8.0 GB", text)

    async def test_update_value_with_detail(self) -> None:
        app = MetricCardTestApp()
        async with app.run_test() as pilot:
            card = app.query_one("#gpu", MetricCard)
            card.update_value("2", unit="active", detail="loss: 2.34")
            text = card.render().plain
            self.assertIn("loss: 2.34", text)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/arash/workspace/distensor && python -m pytest tests/tui/test_widgets.py::TestMetricCard -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement MetricCard**

`distributions/tui/distensor_tui/widgets/metric_card.py`:
```python
"""MetricCard widget — displays a labeled metric with optional progress bar."""

from __future__ import annotations

from textual.reactive import reactive
from textual.widgets import Static


class MetricCard(Static):
    """Compact metric display: label, big value, optional bar, optional detail."""

    def __init__(self, label: str, *, bar_color: str = "amber", id: str | None = None) -> None:
        super().__init__(id=id)
        self._label = label
        self._bar_color = bar_color
        self._big = "—"
        self._unit = ""
        self._bar_pct: int | None = None
        self._detail = ""

    def render(self) -> str:
        lines = [f"[#52525b]{self._label}[/]"]
        value_line = f"[bold #e4e4e7]{self._big}[/]"
        if self._unit:
            value_line += f" [#52525b]{self._unit}[/]"
        lines.append(value_line)
        if self._bar_pct is not None:
            bar_w = 18
            filled = max(0, min(bar_w, round(bar_w * self._bar_pct / 100)))
            empty = bar_w - filled
            color = "#f59e0b" if self._bar_color == "amber" else "#6366f1"
            lines.append(f"[{color}]{'━' * filled}[/][#1e1e2a]{'━' * empty}[/]")
        if self._detail:
            lines.append(f"[#52525b]{self._detail}[/]")
        return "\n".join(lines)

    def update_value(
        self,
        big: str,
        *,
        unit: str = "",
        bar_pct: int | None = None,
        detail: str = "",
    ) -> None:
        """Update displayed metric values."""
        self._big = big
        self._unit = unit
        self._bar_pct = bar_pct
        self._detail = detail
        self.refresh()
```

- [ ] **Step 4: Update widgets __init__.py**

```python
"""Reusable TUI widgets."""

from distensor_tui.widgets.metric_card import MetricCard
from distensor_tui.widgets.sidebar import Sidebar

__all__ = ["MetricCard", "Sidebar"]
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd /Users/arash/workspace/distensor && python -m pytest tests/tui/test_widgets.py -v`
Expected: PASS (all tests)

- [ ] **Step 6: Commit**

```bash
git add distributions/tui/distensor_tui/widgets/metric_card.py distributions/tui/distensor_tui/widgets/__init__.py tests/tui/test_widgets.py
git commit -m "feat(tui): add MetricCard widget with progress bar"
```

---

### Task 4: WorkTable widget

**Files:**
- Create: `distributions/tui/distensor_tui/widgets/work_table.py`
- Modify: `distributions/tui/distensor_tui/widgets/__init__.py`
- Modify: `tests/tui/test_widgets.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/tui/test_widgets.py`:
```python
from distensor_tui.widgets.work_table import WorkTable


class WorkTableTestApp(App):
    def compose(self) -> ComposeResult:
        yield WorkTable(id="work")


class TestWorkTable(IsolatedAsyncioTestCase):

    async def test_idle_state(self) -> None:
        app = WorkTableTestApp()
        async with app.run_test() as pilot:
            table = app.query_one("#work", WorkTable)
            table.update_from_shards([])
            text = table.render().plain
            self.assertIn("waiting for work", text)

    async def test_active_shards(self) -> None:
        app = WorkTableTestApp()
        async with app.run_test() as pilot:
            table = app.query_one("#work", WorkTable)
            table.update_from_shards([
                {"job_id": "llama-7b", "pp_stage": 1, "dp_rank": 0, "tp_rank": 0},
                {"job_id": "llama-7b", "pp_stage": 2, "dp_rank": 0, "tp_rank": 1},
            ])
            text = table.render().plain
            self.assertIn("llama-7b", text)
            self.assertIn("running", text)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/arash/workspace/distensor && python -m pytest tests/tui/test_widgets.py::TestWorkTable -v`
Expected: FAIL

- [ ] **Step 3: Implement WorkTable**

`distributions/tui/distensor_tui/widgets/work_table.py`:
```python
"""WorkTable widget — columnar shard display or idle state."""

from __future__ import annotations

from textual.widgets import Static


HEADER = (
    "[bold #3f3f46]"
    f"{'JOB':<16s} {'STAGE':<8s} {'RANK':<16s} {'STATUS':<10s}"
    "[/]"
)

IDLE_TEXT = (
    "\n[#3f3f46]        ○\n"
    "        waiting for work\n"
    "    [#27272a]node registered and ready[/][/]"
)


class WorkTable(Static):
    """Displays active shards as a table or an idle message."""

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self._shards: list[dict] = []

    def render(self) -> str:
        if not self._shards:
            return IDLE_TEXT

        lines = [HEADER]
        for s in self._shards:
            job = s.get("job_id", "?")
            stage = str(s.get("pp_stage", "?"))
            rank = f"dp={s.get('dp_rank', 0)} tp={s.get('tp_rank', 0)}"
            lines.append(
                f"[#e4e4e7]{job:<16s}[/] [#71717a]{stage:<8s} {rank:<16s}[/] "
                f"[#22c55e]● running[/]"
            )
        return "\n".join(lines)

    def update_from_shards(self, shards: list[dict]) -> None:
        """Update the table from shard data."""
        self._shards = shards
        self.refresh()
```

- [ ] **Step 4: Update widgets __init__.py**

```python
"""Reusable TUI widgets."""

from distensor_tui.widgets.metric_card import MetricCard
from distensor_tui.widgets.sidebar import Sidebar
from distensor_tui.widgets.work_table import WorkTable

__all__ = ["MetricCard", "Sidebar", "WorkTable"]
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd /Users/arash/workspace/distensor && python -m pytest tests/tui/test_widgets.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add distributions/tui/distensor_tui/widgets/work_table.py distributions/tui/distensor_tui/widgets/__init__.py tests/tui/test_widgets.py
git commit -m "feat(tui): add WorkTable widget with idle state"
```

---

### Task 5: HealthStrip and LogViewer widgets

**Files:**
- Create: `distributions/tui/distensor_tui/widgets/health_strip.py`
- Create: `distributions/tui/distensor_tui/widgets/log_viewer.py`
- Modify: `distributions/tui/distensor_tui/widgets/__init__.py`
- Modify: `tests/tui/test_widgets.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/tui/test_widgets.py`:
```python
from distensor_tui.widgets.health_strip import HealthStrip
from distensor_tui.widgets.log_viewer import LogViewer


class HealthStripTestApp(App):
    def compose(self) -> ComposeResult:
        yield HealthStrip(id="hs")


class TestHealthStrip(IsolatedAsyncioTestCase):

    async def test_renders_checks(self) -> None:
        app = HealthStripTestApp()
        async with app.run_test() as pilot:
            strip = app.query_one("#hs", HealthStrip)
            strip.update_checks([
                {"name": "PyTorch", "ok": True},
                {"name": "NVLink", "ok": False},
            ])
            text = strip.render().plain
            self.assertIn("PyTorch", text)
            self.assertIn("NVLink", text)

    async def test_empty_checks(self) -> None:
        app = HealthStripTestApp()
        async with app.run_test() as pilot:
            strip = app.query_one("#hs", HealthStrip)
            strip.update_checks([])
            text = strip.render().plain
            self.assertEqual(text.strip(), "")


class LogViewerTestApp(App):
    def compose(self) -> ComposeResult:
        yield LogViewer(id="lv")


class TestLogViewer(IsolatedAsyncioTestCase):

    async def test_renders_lines(self) -> None:
        app = LogViewerTestApp()
        async with app.run_test() as pilot:
            viewer = app.query_one("#lv", LogViewer)
            viewer.update_lines([
                "2026-04-13 14:22:01 INFO Supervisor started",
                "2026-04-13 14:22:02 WARN Slow heartbeat",
            ])
            text = viewer.render().plain
            self.assertIn("Supervisor started", text)
            self.assertIn("Slow heartbeat", text)

    async def test_follow_mode(self) -> None:
        app = LogViewerTestApp()
        async with app.run_test() as pilot:
            viewer = app.query_one("#lv", LogViewer)
            self.assertTrue(viewer.follow)
            viewer.toggle_follow()
            self.assertFalse(viewer.follow)
            viewer.toggle_follow()
            self.assertTrue(viewer.follow)

    async def test_clear(self) -> None:
        app = LogViewerTestApp()
        async with app.run_test() as pilot:
            viewer = app.query_one("#lv", LogViewer)
            viewer.update_lines(["line 1", "line 2"])
            viewer.clear()
            text = viewer.render().plain
            self.assertEqual(text.strip(), "")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/arash/workspace/distensor && python -m pytest tests/tui/test_widgets.py::TestHealthStrip tests/tui/test_widgets.py::TestLogViewer -v`
Expected: FAIL

- [ ] **Step 3: Implement HealthStrip**

`distributions/tui/distensor_tui/widgets/health_strip.py`:
```python
"""HealthStrip widget — inline health check summary for the dashboard."""

from __future__ import annotations

from textual.widgets import Static


class HealthStrip(Static):
    """Compact row of check/cross icons with check names."""

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self._checks: list[dict] = []

    def render(self) -> str:
        if not self._checks:
            return ""
        parts = []
        for check in self._checks:
            ok = check.get("ok", False)
            name = check.get("name", "?")
            icon = "[#22c55e]✓[/]" if ok else "[#ef4444]✗[/]"
            parts.append(f"{icon} {name}")
        return "  ".join(parts)

    def update_checks(self, checks: list[dict]) -> None:
        """Update from /health checks data."""
        self._checks = checks
        self.refresh()
```

- [ ] **Step 4: Implement LogViewer**

`distributions/tui/distensor_tui/widgets/log_viewer.py`:
```python
"""LogViewer widget — structured, color-coded log display."""

from __future__ import annotations

import re

from textual.widgets import Static

_LOG_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}\s+)?(\d{2}:\d{2}:\d{2})?\s*(DEBUG|INFO|WARN(?:ING)?|ERROR)\s+(.*)$",
    re.IGNORECASE,
)

_LEVEL_COLORS = {
    "INFO": "#6366f1",
    "WARN": "#f59e0b",
    "WARNING": "#f59e0b",
    "ERROR": "#ef4444",
    "DEBUG": "#3f3f46",
}


class LogViewer(Static):
    """Displays log lines with timestamp, level coloring, and follow mode."""

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self._lines: list[str] = []
        self.follow: bool = True

    def render(self) -> str:
        if not self._lines:
            return ""
        rendered = []
        for raw in self._lines[-200:]:
            rendered.append(self._format_line(raw))
        return "\n".join(rendered)

    def update_lines(self, lines: list[str]) -> None:
        """Replace displayed lines."""
        if self.follow:
            self._lines = lines
            self.refresh()

    def toggle_follow(self) -> None:
        """Toggle follow/pause mode."""
        self.follow = not self.follow

    def clear(self) -> None:
        """Clear all displayed lines."""
        self._lines = []
        self.refresh()

    @staticmethod
    def _format_line(raw: str) -> str:
        m = _LOG_RE.match(raw.strip())
        if not m:
            return f"[#71717a]{raw}[/]"
        _, ts, level, msg = m.groups()
        ts_str = ts or ""
        level_upper = level.upper()
        if level_upper == "WARNING":
            level_upper = "WARN"
        color = _LEVEL_COLORS.get(level.upper(), "#71717a")
        # Pad for alignment
        return (
            f"[#3f3f46]{ts_str:<9s}[/]"
            f"[bold {color}]{level_upper:<6s}[/]"
            f"[#a1a1aa]{msg}[/]"
        )
```

- [ ] **Step 5: Update widgets __init__.py**

```python
"""Reusable TUI widgets."""

from distensor_tui.widgets.health_strip import HealthStrip
from distensor_tui.widgets.log_viewer import LogViewer
from distensor_tui.widgets.metric_card import MetricCard
from distensor_tui.widgets.sidebar import Sidebar
from distensor_tui.widgets.work_table import WorkTable

__all__ = ["HealthStrip", "LogViewer", "MetricCard", "Sidebar", "WorkTable"]
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `cd /Users/arash/workspace/distensor && python -m pytest tests/tui/test_widgets.py -v`
Expected: PASS (all tests)

- [ ] **Step 7: Commit**

```bash
git add distributions/tui/distensor_tui/widgets/ tests/tui/test_widgets.py
git commit -m "feat(tui): add HealthStrip and LogViewer widgets"
```

---

### Task 6: Content panels (Dashboard, Health, Logs, Settings)

**Files:**
- Create: `distributions/tui/distensor_tui/content/__init__.py`
- Create: `distributions/tui/distensor_tui/content/dashboard.py`
- Create: `distributions/tui/distensor_tui/content/health.py`
- Create: `distributions/tui/distensor_tui/content/logs.py`
- Create: `distributions/tui/distensor_tui/content/settings.py`
- Create: `tests/tui/test_content.py`

- [ ] **Step 1: Create content package init**

`distributions/tui/distensor_tui/content/__init__.py`:
```python
"""Content panels for the TUI — one per navigation destination."""

from distensor_tui.content.dashboard import DashboardContent
from distensor_tui.content.health import HealthContent
from distensor_tui.content.logs import LogsContent
from distensor_tui.content.settings import SettingsContent

__all__ = ["DashboardContent", "HealthContent", "LogsContent", "SettingsContent"]
```

- [ ] **Step 2: Write the failing tests**

`tests/tui/test_content.py`:
```python
"""Tests for TUI content panels."""

from __future__ import annotations

from unittest import IsolatedAsyncioTestCase

from textual.app import App, ComposeResult

from distensor_tui.content.dashboard import DashboardContent
from distensor_tui.content.health import HealthContent
from distensor_tui.content.logs import LogsContent
from distensor_tui.content.settings import SettingsContent


class DashboardTestApp(App):
    def compose(self) -> ComposeResult:
        yield DashboardContent()


class TestDashboardContent(IsolatedAsyncioTestCase):

    async def test_renders_metric_cards(self) -> None:
        app = DashboardTestApp()
        async with app.run_test() as pilot:
            from distensor_tui.widgets.metric_card import MetricCard
            cards = app.query(MetricCard)
            self.assertEqual(len(cards), 3)

    async def test_update_from_status(self) -> None:
        app = DashboardTestApp()
        async with app.run_test() as pilot:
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
                    "memory": {"allocated_bytes": 6_442_450_944, "total_bytes": 8_589_934_592, "utilization": 0.75},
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
        async with app.run_test() as pilot:
            content = app.query_one(HealthContent)
            content.update_from_health({
                "checks": [
                    {"name": "PyTorch", "ok": True, "detail": "2.2.0"},
                    {"name": "NVLink", "ok": False, "detail": "not detected"},
                ]
            })


class LogsTestApp(App):
    def compose(self) -> ComposeResult:
        yield LogsContent()


class TestLogsContent(IsolatedAsyncioTestCase):

    async def test_update_from_logs(self) -> None:
        app = LogsTestApp()
        async with app.run_test() as pilot:
            content = app.query_one(LogsContent)
            content.update_from_logs({"lines": ["14:22:01 INFO hello"]})


class SettingsTestApp(App):
    def compose(self) -> ComposeResult:
        yield SettingsContent()


class TestSettingsContent(IsolatedAsyncioTestCase):

    async def test_update_from_config(self) -> None:
        app = SettingsTestApp()
        async with app.run_test() as pilot:
            content = app.query_one(SettingsContent)
            content.update_from_config(
                config={"hub_endpoint": "hub:50051", "cloud_api_endpoint": "https://api.dt.com"},
                status={"node": {"api_key_set": True}},
            )
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `cd /Users/arash/workspace/distensor && python -m pytest tests/tui/test_content.py -v`
Expected: FAIL

- [ ] **Step 4: Implement DashboardContent**

`distributions/tui/distensor_tui/content/dashboard.py`:
```python
"""Dashboard content panel — metrics, active work, and health strip."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import Label, Static

from distensor_tui.widgets.health_strip import HealthStrip
from distensor_tui.widgets.metric_card import MetricCard
from distensor_tui.widgets.work_table import WorkTable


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
            meta.update("[#ef4444]server offline[/]")
            return

        sup = status.get("supervisor", {})
        node = status.get("node", {})
        work = status.get("work", {})

        # Header metadata
        uptime = int(sup.get("uptime_seconds", 0))
        h, m = divmod(uptime // 60, 60)
        hb_text = ""
        if metrics:
            hb = metrics.get("heartbeat", {})
            age = hb.get("age_seconds")
            if age is not None:
                hb_text = f" · heartbeat [#22c55e]{age:.1f}s ago[/]"
                if not hb.get("last_ok", False) and hb.get("last_error"):
                    hb_text = f" · heartbeat [#ef4444]{hb['last_error']}[/]"
        meta.update(f"uptime [#f59e0b]{h}h{m:02d}m[/]{hb_text}")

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
```

- [ ] **Step 5: Implement HealthContent**

`distributions/tui/distensor_tui/content/health.py`:
```python
"""Health content panel — environment checks with pass/fail grid."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import Label, Static

from distensor_tui.widgets.metric_card import MetricCard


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
            grid.update("[#ef4444]Server unreachable[/]")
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

        meta.update(f"[#52525b]{len(checks)} checks[/]")

        lines = []
        for check in checks:
            ok = check.get("ok", False)
            name = check.get("name", "?")
            detail = check.get("detail", "")
            if ok:
                icon = "[#22c55e]✓[/]"
                line = f" {icon}  [#e4e4e7]{name:<20s}[/] [#52525b]{detail}[/]"
            else:
                icon = "[#ef4444]✗[/]"
                line = f" {icon}  [#ef4444]{name:<20s}[/] [#ef4444]{detail}[/]"
            lines.append(line)

        grid.update("\n".join(lines) if lines else "No checks returned.")
```

- [ ] **Step 6: Implement LogsContent**

`distributions/tui/distensor_tui/content/logs.py`:
```python
"""Logs content panel — live log tail with follow mode."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import Label, Static

from distensor_tui.widgets.log_viewer import LogViewer


class LogsContent(Widget):
    """Log viewer panel with follow/pause toggle."""

    def compose(self) -> ComposeResult:
        with Vertical():
            with Horizontal(classes="content-header"):
                yield Label("Logs", classes="content-title")
                yield Static("", id="logs-meta", classes="content-meta")
            yield LogViewer(id="log-viewer")

    def on_mount(self) -> None:
        self._update_meta()

    def update_from_logs(self, data: dict | None) -> None:
        """Refresh from /logs data."""
        viewer = self.query_one("#log-viewer", LogViewer)
        if data is None:
            return
        lines = data.get("lines", [])
        if lines:
            viewer.update_lines(lines)
        self._update_meta()

    def toggle_follow(self) -> None:
        """Toggle log follow mode."""
        self.query_one("#log-viewer", LogViewer).toggle_follow()
        self._update_meta()

    def clear_logs(self) -> None:
        """Clear displayed logs."""
        self.query_one("#log-viewer", LogViewer).clear()

    @property
    def follow(self) -> bool:
        return self.query_one("#log-viewer", LogViewer).follow

    def _update_meta(self) -> None:
        viewer = self.query_one("#log-viewer", LogViewer)
        if viewer.follow:
            badge = "[on rgba(34,197,94,0.15)][#22c55e] ● follow [/][/]"
        else:
            badge = "[on rgba(245,158,11,0.15)][#f59e0b] ● paused [/][/]"
        meta = self.query_one("#logs-meta", Static)
        meta.update(f"{badge}  [#3f3f46][f] toggle · [c] clear[/]")
```

- [ ] **Step 7: Implement SettingsContent**

`distributions/tui/distensor_tui/content/settings.py`:
```python
"""Settings content panel — read-only configuration display."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import Label, Static


def _setting_line(label: str, value: str, dim: bool = False) -> str:
    """Format a single setting row."""
    color = "#52525b" if dim else "#e4e4e7"
    return f" [#52525b]{label:<20s}[/] [{color}]{value}[/]"


def _badge(ok: bool) -> str:
    if ok:
        return "[on rgba(34,197,94,0.1)][#22c55e] ● set [/][/]"
    return "[on rgba(239,68,68,0.1)][#ef4444] ● not set [/][/]"


class SettingsContent(Widget):
    """Read-only settings organized in grouped panels."""

    def compose(self) -> ComposeResult:
        with Vertical():
            with Horizontal(classes="content-header"):
                yield Label("Settings", classes="content-title")
                yield Static("[#3f3f46]read-only[/]", classes="content-meta")
            yield Static("Loading...", id="settings-body")

    def update_from_config(self, config: dict | None, status: dict | None) -> None:
        """Refresh from /config and /status data."""
        body = self.query_one("#settings-body", Static)
        if config is None:
            body.update("[#ef4444]Server unreachable[/]")
            return

        api_key_set = False
        if status:
            api_key_set = status.get("node", {}).get("api_key_set", False)
            if not api_key_set:
                api_key_set = status.get("supervisor", {}).get("api_key_set", False)

        sections = []

        # Credentials
        sections.append("[bold #52525b]CREDENTIALS[/]")
        sections.append(f" [#52525b]{'API Key':<20s}[/] {_badge(api_key_set)}")
        sections.append("")

        # Endpoints
        sections.append("[bold #52525b]ENDPOINTS[/]")
        sections.append(_setting_line("Hub", config.get("hub_endpoint", "—")))
        sections.append(_setting_line("Cloud API", config.get("cloud_api_endpoint", "—")))
        sections.append("")

        # Node
        sections.append("[bold #52525b]NODE[/]")
        sections.append(_setting_line("Node ID", config.get("node_id", "—")))
        sections.append(_setting_line("Device", config.get("device", "—")))
        sections.append(_setting_line("Status Port", str(config.get("status_port", "—"))))
        sections.append("")

        # Paths
        sections.append("[bold #52525b]PATHS[/]")
        sections.append(_setting_line("Log File", config.get("log_file", "—"), dim=True))
        sections.append(_setting_line("Config File", config.get("config_file", "—"), dim=True))

        body.update("\n".join(sections))
```

- [ ] **Step 8: Run tests to verify they pass**

Run: `cd /Users/arash/workspace/distensor && python -m pytest tests/tui/test_content.py -v`
Expected: PASS (all tests)

- [ ] **Step 9: Commit**

```bash
git add distributions/tui/distensor_tui/content/ tests/tui/test_content.py
git commit -m "feat(tui): add content panels (dashboard, health, logs, settings)"
```

---

### Task 7: Rewrite App with sidebar + ContentSwitcher layout

**Files:**
- Modify: `distributions/tui/distensor_tui/app.py`
- Create: `tests/tui/test_app.py`

- [ ] **Step 1: Write the failing test**

`tests/tui/test_app.py`:
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/arash/workspace/distensor && python -m pytest tests/tui/test_app.py -v`
Expected: FAIL

- [ ] **Step 3: Rewrite app.py**

`distributions/tui/distensor_tui/app.py`:
```python
"""ProviderApp — the main Textual application.

Uses a persistent sidebar + ContentSwitcher layout. The sidebar and footer
are always visible; content panels swap based on navigation.
"""

from __future__ import annotations

from pathlib import Path

from textual.app import App, ComposeResult
from textual.containers import Horizontal
from textual.widgets import ContentSwitcher, Static

from distensor_tui.client import StatusClient
from distensor_tui.content.dashboard import DashboardContent
from distensor_tui.content.health import HealthContent
from distensor_tui.content.logs import LogsContent
from distensor_tui.content.settings import SettingsContent
from distensor_tui.screens.onboarding import OnboardingModal
from distensor_tui.widgets.sidebar import Sidebar

CSS_PATH = Path(__file__).parent / "styles.tcss"

POLL_INTERVAL = 0.5

FOOTER_KEYS = [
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

    BINDINGS = [
        ("d", "switch_panel('dashboard')", "Dashboard"),
        ("h", "switch_panel('health')", "Health"),
        ("l", "switch_panel('logs')", "Logs"),
        ("s", "switch_panel('settings')", "Settings"),
        ("r", "refresh", "Refresh"),
        ("f", "toggle_follow", "Follow"),
        ("c", "clear_logs", "Clear"),
        ("q", "quit", "Quit"),
    ]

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
        with Horizontal():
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
            parts.append(f"[bold #71717a on #1e1e2a] {key} [/] [#3f3f46]{label}[/]")
        return Static("  ".join(parts), id="app-footer")

    async def on_mount(self) -> None:
        needs_onboarding = not self._client.available
        if needs_onboarding:
            cloud_api = ""
            config = await self._client.get_config()
            if config:
                cloud_api = config.get("cloud_api_endpoint", "")
            self.push_screen(OnboardingModal(cloud_api=cloud_api), self._on_onboarding_done)
        else:
            self.set_interval(POLL_INTERVAL, self._poll)

    def _on_onboarding_done(self, success: bool) -> None:
        if success:
            self.set_interval(POLL_INTERVAL, self._poll)
        else:
            self.exit()

    def action_switch_panel(self, name: str) -> None:
        """Switch the active content panel."""
        self._current = name
        switcher = self.query_one("#content-switcher", ContentSwitcher)
        switcher.current = f"panel-{name}"
        self.query_one(Sidebar).set_active(name)
        self._update_footer(name)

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
            parts.append(f"[bold #71717a on #1e1e2a] {key} [/] [#3f3f46]{label}[/]")
        self.query_one("#app-footer", Static).update("  ".join(parts))

    async def _poll(self) -> None:
        """Poll status endpoint and update the active panel + sidebar."""
        # Always update sidebar connection status
        status = await self._client.get_status()
        sidebar = self.query_one(Sidebar)
        if status:
            node = status.get("node", {})
            mem = ""
            metrics = await self._client.get_metrics() if self._current == "dashboard" else None
            if metrics:
                total = metrics.get("memory", {}).get("total_bytes", 0)
                if total:
                    mem = f"{total / (1024**3):.0f} GB"
            sidebar.update_connection(
                connected=node.get("connected", False),
                node_id=node.get("node_id") or "—",
                backend=node.get("backend", "—"),
                memory=mem,
            )
        else:
            sidebar.update_connection(connected=False)

        # Update active panel
        if self._current == "dashboard":
            if not status:
                metrics = None
            elif metrics is None:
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/arash/workspace/distensor && python -m pytest tests/tui/test_app.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add distributions/tui/distensor_tui/app.py tests/tui/test_app.py
git commit -m "feat(tui): rewrite app with sidebar + ContentSwitcher layout"
```

---

### Task 8: Restyle onboarding modal and clean up old screens

**Files:**
- Modify: `distributions/tui/distensor_tui/screens/onboarding.py`
- Delete: `distributions/tui/distensor_tui/screens/dashboard.py`
- Delete: `distributions/tui/distensor_tui/screens/health.py`
- Delete: `distributions/tui/distensor_tui/screens/logs.py`
- Delete: `distributions/tui/distensor_tui/screens/settings.py`
- Modify: `distributions/tui/distensor_tui/screens/__init__.py`

- [ ] **Step 1: Update onboarding modal CSS to Warm Operator palette**

In `distributions/tui/distensor_tui/screens/onboarding.py`, replace the `CSS` class variable:

Old:
```python
    CSS = """
    OnboardingModal {
        align: center middle;
    }
    #onboarding-container {
        width: 64;
        max-height: 80%;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    #onboarding-container Label {
        width: 100%;
        margin: 0 0 1 0;
    }
    #api-key-input {
        width: 100%;
        margin: 0 0 1 0;
    }
    .error-text {
        color: red;
    }
    .success-text {
        color: green;
    }
    """
```

New:
```python
    CSS = """
    OnboardingModal {
        align: center middle;
    }
    #onboarding-container {
        width: 64;
        max-height: 80%;
        border: thick #f59e0b;
        background: #0c0c10;
        padding: 1 2;
    }
    #onboarding-container Label {
        width: 100%;
        margin: 0 0 1 0;
        color: #e4e4e7;
    }
    #onboarding-container #subtitle {
        color: #71717a;
    }
    #api-key-input {
        width: 100%;
        margin: 0 0 1 0;
        background: #18181b;
        border: solid #1e1e2a;
    }
    #onboarding-container Button.-primary {
        background: #f59e0b;
        color: #0c0c10;
    }
    .error-text {
        color: #ef4444;
    }
    .success-text {
        color: #22c55e;
    }
    """
```

- [ ] **Step 2: Delete old screen files**

```bash
rm distributions/tui/distensor_tui/screens/dashboard.py
rm distributions/tui/distensor_tui/screens/health.py
rm distributions/tui/distensor_tui/screens/logs.py
rm distributions/tui/distensor_tui/screens/settings.py
```

- [ ] **Step 3: Update screens __init__.py**

`distributions/tui/distensor_tui/screens/__init__.py`:
```python
"""TUI screens (modals only — content panels live in distensor_tui.content)."""
```

- [ ] **Step 4: Run all tests**

Run: `cd /Users/arash/workspace/distensor && python -m pytest tests/tui/ -v`
Expected: PASS (all tests)

- [ ] **Step 5: Commit**

```bash
git add -A distributions/tui/distensor_tui/screens/
git commit -m "refactor(tui): restyle onboarding, remove old screen files"
```

---

### Task 9: Manual smoke test

**Files:** None (testing only)

- [ ] **Step 1: Install TUI in development mode**

```bash
cd /Users/arash/workspace/distensor && make install-node-app
```

- [ ] **Step 2: Launch the TUI without a running server**

```bash
distensor --host http://127.0.0.1:1
```

Verify:
- Onboarding modal appears with amber border and dark background
- "disTensor" branding visible
- Continue/Quit buttons styled correctly
- Press Quit to exit

- [ ] **Step 3: Launch the TUI with a mock host (or running server if available)**

```bash
distensor
```

Verify:
- Sidebar visible on left with ASCII logo, navigation, connection status
- Dashboard is the default panel with 3 metric cards, work table, health strip
- Press `h` → Health panel shows with summary counters and check grid
- Press `l` → Logs panel shows with follow badge and log viewer
- Press `s` → Settings panel shows with grouped sections
- Press `d` → Back to Dashboard
- Footer updates with context-relevant keys per panel
- Sidebar highlights the active nav item in amber

- [ ] **Step 4: Commit any fixes from smoke testing**

```bash
git add -A && git commit -m "fix(tui): smoke test fixes"
```

(Only if changes were needed.)
