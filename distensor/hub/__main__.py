"""Entry point for running the hub as a module.

Delegates to `distensor.hub.server.main` to avoid duplicating CLI logic.
"""

from __future__ import annotations

from distensor.hub.server import main

if __name__ == "__main__":
    main()
