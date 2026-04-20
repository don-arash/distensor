#!/usr/bin/env bash
# Uninstall disTensor node from macOS.
#
# Preserves the log file to /tmp so a provider filing a support issue
# still has their logs after uninstall.

set -euo pipefail

INSTALL_DIR="$HOME/.distensor"
PLIST_NEW="$HOME/Library/LaunchAgents/com.distensor.server.plist"
PLIST_OLD="$HOME/Library/LaunchAgents/com.distensor.node.plist"
PLIST_UPDATER="$HOME/Library/LaunchAgents/com.distensor.updater.plist"
LOG_FILE="$INSTALL_DIR/distensor-server.log"

echo "→ Uninstalling disTensor"

# Unload LaunchAgents
for plist in "$PLIST_NEW" "$PLIST_UPDATER" "$PLIST_OLD"; do
    if [ -f "$plist" ]; then
        launchctl unload "$plist" 2>/dev/null || true
        rm -f "$plist"
        echo "  Removed $(basename "$plist")"
    fi
done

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

# Remove keychain entry
security delete-generic-password -s distensor-server 2>/dev/null || true

echo "✓ disTensor uninstalled."
