#!/usr/bin/env bash
# Uninstall disTensor node from Linux.
#
# Preserves the log file to /tmp so a provider filing a support issue
# still has their logs after uninstall.

set -euo pipefail

INSTALL_DIR="$HOME/.distensor"
UNIT_DIR="$HOME/.config/systemd/user"
LOG_FILE="$INSTALL_DIR/distensor-server.log"

echo "→ Uninstalling disTensor"

# Stop and disable all disTensor systemd units
for unit in distensor-server-update.timer distensor-server-update.service distensor-server.service; do
    dst="$UNIT_DIR/$unit"
    if [ -f "$dst" ]; then
        systemctl --user stop "$unit" 2>/dev/null || true
        systemctl --user disable "$unit" 2>/dev/null || true
        rm -f "$dst"
        echo "  Removed $unit"
    fi
done
systemctl --user daemon-reload 2>/dev/null || true

# Preserve log file before removing install dir
if [ -f "$LOG_FILE" ]; then
    BACKUP="/tmp/distensor-server-uninstall-$(date +%s).log"
    cp "$LOG_FILE" "$BACKUP"
    echo "  Log preserved to $BACKUP"
fi

# Remove install directory
if [ -d "$INSTALL_DIR" ]; then
    rm -rf "$INSTALL_DIR"
    echo "  Removed $INSTALL_DIR"
fi

# Remove credentials stored via secretstorage / libsecret (if present).
# `secret-tool` is the CLI shipped with libsecret; we try it best-effort.
if command -v secret-tool >/dev/null 2>&1; then
    secret-tool clear service distensor-server 2>/dev/null || true
fi

echo "✓ disTensor uninstalled."
echo ""
echo "  Linger (if you enabled it during install) is still set for this user."
echo "  To disable: sudo loginctl disable-linger $USER"
