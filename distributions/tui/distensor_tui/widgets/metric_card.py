"""MetricCard widget — displays a labeled metric with optional progress bar."""

from __future__ import annotations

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
        lines = [f"[#555555]{self._label}[/]"]
        value_line = f"[bold #ececec]{self._big}[/]"
        if self._unit:
            value_line += f" [#555555]{self._unit}[/]"
        lines.append(value_line)
        if self._bar_pct is not None:
            bar_w = 18
            filled = max(0, min(bar_w, round(bar_w * self._bar_pct / 100)))
            empty = bar_w - filled
            color = "#36b5a0" if self._bar_color == "amber" else "#5ce0c8"
            lines.append(f"[{color}]{'━' * filled}[/][#242428]{'━' * empty}[/]")
        if self._detail:
            lines.append(f"[#555555]{self._detail}[/]")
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
