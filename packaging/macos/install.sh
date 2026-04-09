#!/usr/bin/env bash
# disTensor compute provider installer for Apple Silicon Macs.
#
# Quick install (curl-pipe):
#   DISTENSOR_API_KEY=dt_p_... curl -fsSL https://install.distensor.io | bash
#
# Or run locally from this repo:
#   bash packaging/macos/install.sh
#
# Environment variables:
#   DISTENSOR_API_KEY        Provider API key (required, prompted if missing)
#   DISTENSOR_HUB_ENDPOINT   Hub gRPC endpoint (default: hub.distensor.io:50051)
#   DISTENSOR_VERSION        distensor pip version spec (default: latest)

set -euo pipefail

DISTENSOR_VERSION="${DISTENSOR_VERSION:-}"
HUB_ENDPOINT="${DISTENSOR_HUB_ENDPOINT:-hub.distensor.io:50051}"
API_KEY="${DISTENSOR_API_KEY:-}"
INSTALL_DIR="$HOME/.distensor"
VENV_DIR="$INSTALL_DIR/venv"
PLIST_LABEL="com.distensor.node"
PLIST_DST="$HOME/Library/LaunchAgents/${PLIST_LABEL}.plist"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd 2>/dev/null || echo "")"

# ------------------------------------------------------------------------
# 1. Sanity checks
# ------------------------------------------------------------------------
echo "→ disTensor node installer"

arch="$(uname -m)"
if [ "$arch" != "arm64" ]; then
    echo "ERROR: This installer requires Apple Silicon (arm64). Got: $arch" >&2
    exit 1
fi

os="$(uname -s)"
if [ "$os" != "Darwin" ]; then
    echo "ERROR: This installer is macOS-only. Got: $os" >&2
    exit 1
fi

# ------------------------------------------------------------------------
# 2. Install uv if missing
# ------------------------------------------------------------------------
if ! command -v uv >/dev/null 2>&1; then
    echo "→ Installing uv (Python package manager)..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # uv installs to ~/.local/bin or ~/.cargo/bin depending on version
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv installation failed; ensure ~/.local/bin is in PATH" >&2
    exit 1
fi

# ------------------------------------------------------------------------
# 3. Create install dir + venv + install distensor[worker-mlx]
# ------------------------------------------------------------------------
mkdir -p "$INSTALL_DIR"

if [ ! -d "$VENV_DIR" ]; then
    echo "→ Creating Python venv at $VENV_DIR"
    uv venv "$VENV_DIR" --python 3.11
fi

PIP_SPEC="distensor[worker-mlx]"
if [ -n "$DISTENSOR_VERSION" ]; then
    PIP_SPEC="distensor[worker-mlx]==${DISTENSOR_VERSION}"
fi

echo "→ Installing $PIP_SPEC"
VIRTUAL_ENV="$VENV_DIR" uv pip install --upgrade "$PIP_SPEC"

# ------------------------------------------------------------------------
# 4. Prompt for API key if missing
# ------------------------------------------------------------------------
if [ -z "$API_KEY" ]; then
    echo ""
    echo "Enter your disTensor provider API key (starts with dt_p_):"
    read -r -s API_KEY
    echo ""
fi

if [ -z "$API_KEY" ]; then
    echo "ERROR: No API key provided. Aborting." >&2
    exit 1
fi

# ------------------------------------------------------------------------
# 5. Render LaunchAgent plist
# ------------------------------------------------------------------------
PLIST_TEMPLATE=""
if [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/com.distensor.node.plist" ]; then
    PLIST_TEMPLATE="$SCRIPT_DIR/com.distensor.node.plist"
else
    # Curl-pipe mode: write template inline
    PLIST_TEMPLATE="$INSTALL_DIR/com.distensor.node.plist.template"
    cat >"$PLIST_TEMPLATE" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.distensor.node</string>
    <key>ProgramArguments</key>
    <array>
        <string>__VENV_DIR__/bin/distensor-node-daemon</string>
        <string>--hub</string>
        <string>__HUB_ENDPOINT__</string>
        <string>--device</string>
        <string>auto</string>
    </array>
    <key>EnvironmentVariables</key>
    <dict>
        <key>DISTENSOR_API_KEY</key>
        <string>__API_KEY__</string>
        <key>DISTENSOR_HUB_ENDPOINT</key>
        <string>__HUB_ENDPOINT__</string>
        <key>PATH</key>
        <string>__VENV_DIR__/bin:/usr/local/bin:/usr/bin:/bin</string>
    </dict>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>ThrottleInterval</key>
    <integer>10</integer>
    <key>StandardOutPath</key>
    <string>__INSTALL_DIR__/distensor-node.log</string>
    <key>StandardErrorPath</key>
    <string>__INSTALL_DIR__/distensor-node-error.log</string>
    <key>WorkingDirectory</key>
    <string>__INSTALL_DIR__</string>
</dict>
</plist>
PLIST
fi

mkdir -p "$HOME/Library/LaunchAgents"
echo "→ Writing LaunchAgent plist to $PLIST_DST"
sed \
    -e "s|__VENV_DIR__|${VENV_DIR}|g" \
    -e "s|__HUB_ENDPOINT__|${HUB_ENDPOINT}|g" \
    -e "s|__API_KEY__|${API_KEY}|g" \
    -e "s|__INSTALL_DIR__|${INSTALL_DIR}|g" \
    "$PLIST_TEMPLATE" > "$PLIST_DST"
chmod 600 "$PLIST_DST"  # API key is in this file; lock it down.

# ------------------------------------------------------------------------
# 6. Reload LaunchAgent
# ------------------------------------------------------------------------
echo "→ Loading LaunchAgent"
launchctl unload "$PLIST_DST" 2>/dev/null || true
launchctl load "$PLIST_DST"

# ------------------------------------------------------------------------
# 7. Done
# ------------------------------------------------------------------------
cat <<DONE

✓ disTensor node installed and started.

  Logs:    tail -f $INSTALL_DIR/distensor-node.log
  Status:  launchctl list | grep $PLIST_LABEL
  Stop:    launchctl unload $PLIST_DST
  Start:   launchctl load $PLIST_DST

Your Mac is now contributing compute to the disTensor network.
DONE
