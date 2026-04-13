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
