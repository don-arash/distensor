"""Sync Tier 1 design token primitives from the UI design-tokens package into docs CSS.

Reads `ui/packages/design-tokens/tokens.css`, extracts the Tier 1 primitives block,
and writes it between the sync markers in `docs/_static/custom.css`.
"""

from __future__ import annotations

import pathlib
import re
import sys

TOKENS_PATH = pathlib.Path("ui/packages/design-tokens/tokens.css")
CSS_PATH = pathlib.Path("docs/_static/custom.css")
START = "/* ── BEGIN SYNCED TOKENS ── */"
END = "/* ── END SYNCED TOKENS ── */"


def main() -> int:
    tokens = TOKENS_PATH.read_text()
    m = re.search(r"/\* ── Tier 1: Primitives ──.*?(?=/\* ── Tier 2:)", tokens, re.DOTALL)
    prims = m.group(0).strip() if m else ""

    css = CSS_PATH.read_text()
    if START not in css:
        print("  WARNING: sync markers not found in custom.css, skipping.")
        return 0

    indented = "  " + prims.replace("\n", "\n  ")
    replacement = (
        f"{START}\n"
        "  /* (primitives synced from ui/packages/design-tokens/tokens.css) */\n"
        f"{indented}\n  {END}"
    )
    pattern = re.escape(START) + r".*?" + re.escape(END)
    css = re.sub(pattern, replacement, css, flags=re.DOTALL)
    CSS_PATH.write_text(css)
    print("  Tokens synced.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
