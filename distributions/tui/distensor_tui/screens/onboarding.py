"""Onboarding modal — first-run flow for new providers.

Sequence:
1. Welcome panel — what the node does, what happens next
2. API key input — instructions on where to get one, masked input, validation
3. Connecting — store credentials, start server, wait for status endpoint
"""

from __future__ import annotations

import asyncio
import shutil
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import httpx
from textual import on, work
from textual.containers import Center, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Static

if TYPE_CHECKING:
    from textual.app import ComposeResult


def _derive_console_url(cloud_api: str) -> str:
    """Derive the console URL from the cloud API endpoint.

    Heuristic: replace ``api.`` prefix with ``console.``, or swap
    localhost port 8000 → 5173 for local dev.
    """
    if not cloud_api:
        return ""
    parsed = urlparse(cloud_api)
    host = parsed.hostname or ""
    if host.startswith("api."):
        return f"{parsed.scheme}://console.{host[4:]}"
    if host in ("localhost", "127.0.0.1") and parsed.port == 8000:
        return f"{parsed.scheme}://{host}:5173"
    return cloud_api


class OnboardingModal(ModalScreen[bool]):
    """First-run onboarding flow with welcome, key input, and connection steps."""

    STEP_WELCOME = "welcome"
    STEP_KEY = "key"
    STEP_CONNECTING = "connecting"

    CSS = """
    OnboardingModal {
        align: center middle;
    }
    """

    def __init__(self, cloud_api: str = "") -> None:
        super().__init__()
        self._cloud_api = cloud_api
        self._console_url = _derive_console_url(cloud_api)
        self._api_key: str | None = None
        self._step = self.STEP_WELCOME

    # ── compose ─────────────────────────────────────────────

    def compose(self) -> ComposeResult:
        with Vertical(id="onboarding-container"):
            # --- Step 1: Welcome ---
            with Vertical(id="step-welcome"):
                yield Label("[bold]Welcome to disTensor[/]", id="ob-title")
                yield Label(
                    "Your machine is about to join the disTensor network "
                    "as a compute provider. Training jobs will use your "
                    "GPU and CPU to run distributed ML workloads.",
                    id="ob-intro",
                )
                yield Label(
                    "[bold #888888]What happens next[/]\n"
                    "[#888888]1.[/] Enter your provider API key\n"
                    "[#888888]2.[/] We validate it and start your node\n"
                    "[#888888]3.[/] Your node connects to the hub and waits for work",
                    id="ob-steps-preview",
                )
                with Center():
                    yield Button("Get Started", variant="primary", id="btn-get-started")
                    yield Button("Quit", variant="default", id="btn-quit-welcome")

            # --- Step 2: API Key ---
            with Vertical(id="step-key"):
                yield Label("[bold]Provider API Key[/]", id="ob-key-title")
                yield Label(self._key_instructions(), id="ob-key-instructions")
                yield Input(
                    placeholder="Paste your provider API key (starts with dt_p_)",
                    password=True,
                    id="api-key-input",
                )
                yield Static("", id="ob-feedback")
                yield Label(self._signup_hint(), id="ob-signup-hint")
                with Center():
                    yield Button("Continue", variant="primary", id="btn-continue")
                    yield Button("Back", variant="default", id="btn-back-key")

            # --- Step 3: Connecting ---
            with Vertical(id="step-connecting"):
                yield Label("[bold]Connecting[/]", id="ob-conn-title")
                yield Static("", id="ob-progress")

        # Start on welcome
        self.call_after_refresh(self._show_step, self.STEP_WELCOME)

    # ── text helpers ────────────────────────────────────────

    def _key_instructions(self) -> str:
        lines = ["[#888888]To get your key:[/]\n"]
        if self._console_url:
            lines.append(f"[#888888]1.[/] Sign in at [bold #5ce0c8]{self._console_url}[/]")
        else:
            lines.append("[#888888]1.[/] Sign in to your disTensor dashboard")
        lines.append("[#888888]2.[/] Go to [bold]Settings → API Keys[/]")
        lines.append("[#888888]3.[/] Create a [bold]provider[/] key (starts with [#5ce0c8]dt_p_[/])")
        return "\n".join(lines)

    def _signup_hint(self) -> str:
        if self._console_url:
            return (
                f"[#555555]Don't have an account? "
                f"Sign up at [#5ce0c8]{self._console_url}[/][/]"
            )
        return "[#555555]Don't have an account? Sign up at your deployment's console.[/]"

    # ── step navigation ─────────────────────────────────────

    def _show_step(self, step: str) -> None:
        self._step = step
        for name in (self.STEP_WELCOME, self.STEP_KEY, self.STEP_CONNECTING):
            container = self.query_one(f"#step-{name}", Vertical)
            container.display = name == step
        if step == self.STEP_KEY:
            self.query_one("#api-key-input", Input).focus()

    # ── button handlers ─────────────────────────────────────

    @on(Button.Pressed, "#btn-quit-welcome")
    def _quit_welcome(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed, "#btn-get-started")
    def _get_started(self) -> None:
        self._show_step(self.STEP_KEY)

    @on(Button.Pressed, "#btn-back-key")
    def _back_to_welcome(self) -> None:
        self._show_step(self.STEP_WELCOME)

    @on(Button.Pressed, "#btn-continue")
    def _on_continue(self) -> None:
        key_input = self.query_one("#api-key-input", Input)
        api_key = key_input.value.strip()
        if not api_key:
            self._set_feedback("Enter your API key to continue.", error=True)
            return
        if not api_key.startswith("dt_p_"):
            self._set_feedback(
                "Provider keys start with [bold]dt_p_[/]. "
                "Check that you copied the right key.",
                error=True,
            )
            return
        self._api_key = api_key
        self._show_step(self.STEP_CONNECTING)
        self._run_connect(api_key)

    @on(Input.Submitted, "#api-key-input")
    def _on_input_submit(self) -> None:
        self._on_continue()

    # ── connection flow ─────────────────────────────────────

    @work(exclusive=True)
    async def _run_connect(self, api_key: str) -> None:
        progress = self.query_one("#ob-progress", Static)

        def _update(text: str) -> None:
            progress.update(text)

        lines: list[str] = []

        def _line(icon: str, msg: str) -> None:
            lines.append(f"{icon} {msg}")
            _update("\n".join(lines))

        # 1. Validate key against cloud API
        _line("[#888888]○[/]", "Validating API key...")

        valid = await self._validate_key(api_key)
        if valid is True:
            lines[-1] = "[#4ade80]✓[/] API key validated"
        elif valid is False:
            lines[-1] = "[#f87171]✗[/] Invalid API key"
            _line("", "")
            _line(
                "",
                "[#f87171]The key was rejected by the server. "
                "Check that you copied it correctly.[/]",
            )
            _update("\n".join(lines))
            await asyncio.sleep(2)
            self._show_step(self.STEP_KEY)
            self._set_feedback("Invalid API key. Check and try again.", error=True)
            return
        elif valid is None:
            lines[-1] = (
                "[#fbbf24]-[/] Could not reach cloud API - storing key offline"
            )
        _update("\n".join(lines))

        # 2. Store credentials
        _line("[#888888]○[/]", "Storing credentials...")
        backend = await self._store_credentials(api_key)
        if backend:
            lines[-1] = f"[#4ade80]✓[/] Credentials stored ({backend})"
        else:
            lines[-1] = "[#f87171]✗[/] Failed to store credentials"
            _line("", "[#f87171]distensor-server not found in PATH.[/]")
            _update("\n".join(lines))
            return
        _update("\n".join(lines))

        # 3. Start server
        _line("[#888888]○[/]", "Starting server...")
        started = await self._start_server()
        if started:
            lines[-1] = "[#4ade80]✓[/] Server started"
        else:
            lines[-1] = "[#fbbf24]-[/] Could not start via LaunchAgent - start manually"
        _update("\n".join(lines))

        # 4. Wait for status endpoint
        _line("[#888888]○[/]", "Waiting for node to come up...")
        up = await self._wait_for_status()
        if up:
            lines[-1] = "[#4ade80]✓[/] Node is up"
            _update("\n".join(lines))
            await asyncio.sleep(0.8)
            self.dismiss(True)
        else:
            lines[-1] = "[#f87171]✗[/] Node did not come up within 15 s"
            _line(
                "",
                "[#888888]Check logs: [bold]distensor-server logs --tail 50[/][/]",
            )
            _update("\n".join(lines))

    async def _validate_key(self, api_key: str) -> bool | None:
        """Validate against cloud API. Returns True/False/None (unreachable)."""
        if not self._cloud_api:
            return None
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(
                    f"{self._cloud_api}/auth/me",
                    headers={"X-API-Key": api_key},
                )
                if resp.status_code == 200:
                    return True
                if resp.status_code in (401, 403):
                    return False
                return None
        except (httpx.ConnectError, httpx.TimeoutException):
            return None
        except Exception:
            return None

    async def _store_credentials(self, api_key: str) -> str | None:
        """Store via distensor-server setup. Returns backend name or None."""
        server_bin = shutil.which("distensor-server")
        if not server_bin:
            return None
        proc = await asyncio.create_subprocess_exec(
            server_bin, "setup", "--api-key", "STDIN",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await proc.communicate(input=api_key.encode())
        output = stdout.decode().strip()
        # Output is "API key stored via keychain." or "... file."
        if "keychain" in output:
            return "keychain"
        if "file" in output:
            return "file"
        return "ok" if proc.returncode == 0 else None

    async def _start_server(self) -> bool:
        """Start via distensor-server start. Returns True on success."""
        server_bin = shutil.which("distensor-server")
        if not server_bin:
            return False
        proc = await asyncio.create_subprocess_exec(
            server_bin, "start",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await proc.communicate()
        return proc.returncode == 0

    async def _wait_for_status(self) -> bool:
        """Poll status endpoint for up to 15 s."""
        from distensor_tui.client import StatusClient

        client = StatusClient()
        try:
            for _ in range(30):
                status = await client.get_status()
                if status is not None:
                    return True
                await asyncio.sleep(0.5)
            return False
        finally:
            await client.close()

    # ── feedback helpers ────────────────────────────────────

    def _set_feedback(self, text: str, *, error: bool = False) -> None:
        fb = self.query_one("#ob-feedback", Static)
        if error:
            fb.update(f"[#f87171]{text}[/]")
        else:
            fb.update(f"[#4ade80]{text}[/]")
