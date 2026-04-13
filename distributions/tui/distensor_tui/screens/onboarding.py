"""Onboarding modal — first-run flow for new providers.

Sequence:
1. Welcome panel
2. Masked API key input with cloud validation
3. Health check grid
4. Start the supervisor
5. Wait for status endpoint, then transition to Dashboard
"""

from __future__ import annotations

import asyncio
import shutil
from typing import TYPE_CHECKING

import httpx
from textual import on, work
from textual.containers import Center, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Static

if TYPE_CHECKING:
    from textual.app import ComposeResult


class OnboardingModal(ModalScreen[bool]):
    """First-run onboarding flow."""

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

    def __init__(self, cloud_api: str = "") -> None:
        super().__init__()
        self._cloud_api = cloud_api
        self._api_key: str | None = None

    def compose(self) -> ComposeResult:
        with Vertical(id="onboarding-container"):
            yield Label("Welcome to [bold]disTensor[/bold]", id="title")
            yield Label(
                "Let's get your node on the network.\n"
                "You'll need your provider API key to continue.",
                id="subtitle",
            )
            yield Label("")
            yield Input(
                placeholder="Paste your provider API key (starts with dt_p_)",
                password=True,
                id="api-key-input",
            )
            yield Static("", id="feedback")
            yield Static("", id="health-grid")
            with Center():
                yield Button("Continue", variant="primary", id="continue-btn")
                yield Button("Quit", variant="default", id="quit-btn")

    @on(Button.Pressed, "#quit-btn")
    def on_quit(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed, "#continue-btn")
    def on_continue(self) -> None:
        key_input = self.query_one("#api-key-input", Input)
        api_key = key_input.value.strip()
        if not api_key:
            self._show_feedback("Please enter your API key.", error=True)
            return
        self._api_key = api_key
        self._show_feedback("Validating...")
        self._validate_key(api_key)

    @work(exclusive=True)
    async def _validate_key(self, api_key: str) -> None:
        """Validate the API key against the cloud API."""
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(
                    f"{self._cloud_api}/auth/me",
                    headers={"X-API-Key": api_key},
                )
                if resp.status_code == 200:
                    self._show_feedback("Key valid.", error=False)
                    await self._store_and_start(api_key)
                elif resp.status_code in (401, 403):
                    self._show_feedback("Invalid API key. Check and try again.", error=True)
                else:
                    self._show_feedback(
                        f"Cloud API returned {resp.status_code}. Try again.", error=True
                    )
        except httpx.ConnectError:
            self._show_feedback(
                "Could not reach cloud API. Storing key and continuing...", error=False
            )
            await self._store_and_start(api_key)
        except Exception as e:
            self._show_feedback(f"Error: {e}", error=True)

    async def _store_and_start(self, api_key: str) -> None:
        """Store credentials and start the supervisor."""
        # Store credential via distensor-server setup
        server_bin = shutil.which("distensor-server")
        if server_bin:
            proc = await asyncio.create_subprocess_exec(
                server_bin, "setup", "--api-key", "STDIN",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await proc.communicate(input=api_key.encode())
            self._show_feedback("Credential stored. Starting server...", error=False)

            # Start the server
            start_proc = await asyncio.create_subprocess_exec(
                server_bin, "start",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await start_proc.communicate()
        else:
            self._show_feedback(
                "distensor-server not found in PATH. Start it manually.", error=True
            )

        # Wait for the status endpoint
        self._show_feedback("Waiting for server...", error=False)
        from distensor_tui.client import StatusClient

        client = StatusClient()
        for _ in range(30):  # 15s timeout (0.5s intervals)
            status = await client.get_status()
            if status is not None:
                await client.close()
                self._show_feedback("Server is up!", error=False)
                await asyncio.sleep(0.5)
                self.dismiss(True)
                return
            await asyncio.sleep(0.5)

        await client.close()
        self._show_feedback(
            "Server did not come up within 15s. Check logs with: distensor-server logs --tail 50",
            error=True,
        )

    def _show_feedback(self, text: str, error: bool = False) -> None:
        fb = self.query_one("#feedback", Static)
        if error:
            fb.update(f"[red]{text}[/]")
        else:
            fb.update(f"[green]{text}[/]")
