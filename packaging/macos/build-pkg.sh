#!/usr/bin/env bash
# Build a macOS .pkg installer for distensor-node.
#
# Output: dist/macos/distensor-node-<version>.pkg
#
# Requires Xcode Command Line Tools (pkgbuild, productbuild).
# The resulting .pkg drops install.sh + plist template under
# /usr/local/share/distensor and runs install.sh as the invoking user
# via a postinstall script.

set -euo pipefail

PACKAGE_VERSION="${DISTENSOR_VERSION:-$(grep -E '^version' pyproject.toml | head -1 | sed 's/.*"\(.*\)".*/\1/')}"
if [ -z "$PACKAGE_VERSION" ]; then
    PACKAGE_VERSION="0.0.0"
fi

OUTPUT_DIR="dist/macos"
WORK_DIR="$(mktemp -d -t distensor-pkg.XXXXXX)"
PAYLOAD_DIR="$WORK_DIR/payload"
SCRIPTS_DIR="$WORK_DIR/scripts"

mkdir -p "$OUTPUT_DIR" "$PAYLOAD_DIR/usr/local/share/distensor" "$SCRIPTS_DIR"

# ------------------------------------------------------------------------
# 1. Stage payload
# ------------------------------------------------------------------------
cp packaging/macos/install.sh "$PAYLOAD_DIR/usr/local/share/distensor/install.sh"
cp packaging/macos/com.distensor.node.plist \
    "$PAYLOAD_DIR/usr/local/share/distensor/com.distensor.node.plist"
chmod +x "$PAYLOAD_DIR/usr/local/share/distensor/install.sh"

# ------------------------------------------------------------------------
# 2. Postinstall: run install.sh as the invoking GUI user
# ------------------------------------------------------------------------
cat >"$SCRIPTS_DIR/postinstall" <<'EOF'
#!/bin/bash
# Run as the GUI user, NOT root, so the LaunchAgent lands in their ~/Library.
set -euo pipefail

GUI_USER="$(stat -f "%Su" /dev/console)"
GUI_UID="$(id -u "$GUI_USER")"

# Pass through env vars set by the installer GUI (or by user pre-export).
DISTENSOR_HUB_ENDPOINT="${DISTENSOR_HUB_ENDPOINT:-hub.distensor.io:50051}"
DISTENSOR_API_KEY="${DISTENSOR_API_KEY:-}"

launchctl asuser "$GUI_UID" sudo -u "$GUI_USER" \
    DISTENSOR_HUB_ENDPOINT="$DISTENSOR_HUB_ENDPOINT" \
    DISTENSOR_API_KEY="$DISTENSOR_API_KEY" \
    bash /usr/local/share/distensor/install.sh
EOF
chmod +x "$SCRIPTS_DIR/postinstall"

# ------------------------------------------------------------------------
# 3. Build component package
# ------------------------------------------------------------------------
COMPONENT_PKG="$WORK_DIR/distensor-node-component.pkg"
pkgbuild \
    --root "$PAYLOAD_DIR" \
    --scripts "$SCRIPTS_DIR" \
    --identifier "io.distensor.node" \
    --version "$PACKAGE_VERSION" \
    --install-location "/" \
    "$COMPONENT_PKG"

# ------------------------------------------------------------------------
# 4. Build product package (the user-facing installer)
# ------------------------------------------------------------------------
OUT_PKG="$OUTPUT_DIR/distensor-node-${PACKAGE_VERSION}.pkg"
productbuild \
    --package "$COMPONENT_PKG" \
    --identifier "io.distensor.node" \
    --version "$PACKAGE_VERSION" \
    "$OUT_PKG"

rm -rf "$WORK_DIR"
echo "✓ Built $OUT_PKG"
