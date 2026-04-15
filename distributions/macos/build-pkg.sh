#!/usr/bin/env bash
# Build a macOS .pkg installer for disTensor node.
#
# Output: dist/macos/distensor-server-<version>.pkg
#
# Paused in v1 — the curl-pipe flow is the supported install path.
# Resuming requires a Developer ID certificate and notarization
# credentials (M5).
#
# Requires Xcode Command Line Tools (pkgbuild, productbuild).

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
cp packages/distributions/macos/install.sh.tmpl \
    "$PAYLOAD_DIR/usr/local/share/distensor/install.sh"
cp packages/distributions/macos/com.distensor.server.plist \
    "$PAYLOAD_DIR/usr/local/share/distensor/com.distensor.server.plist"
chmod +x "$PAYLOAD_DIR/usr/local/share/distensor/install.sh"

# ------------------------------------------------------------------------
# 2. Postinstall: run install.sh as the invoking GUI user
# ------------------------------------------------------------------------
cat >"$SCRIPTS_DIR/postinstall" <<'EOF'
#!/bin/bash
set -euo pipefail

GUI_USER="$(stat -f "%Su" /dev/console)"
GUI_UID="$(id -u "$GUI_USER")"

DISTENSOR_HUB_ENDPOINT="${DISTENSOR_HUB_ENDPOINT:-localhost:50051}"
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
COMPONENT_PKG="$WORK_DIR/distensor-server-component.pkg"
pkgbuild \
    --root "$PAYLOAD_DIR" \
    --scripts "$SCRIPTS_DIR" \
    --identifier "io.distensor.server" \
    --version "$PACKAGE_VERSION" \
    --install-location "/" \
    "$COMPONENT_PKG"

# ------------------------------------------------------------------------
# 4. Build product package
# ------------------------------------------------------------------------
OUT_PKG="$OUTPUT_DIR/distensor-server-${PACKAGE_VERSION}.pkg"
productbuild \
    --package "$COMPONENT_PKG" \
    --identifier "io.distensor.server" \
    --version "$PACKAGE_VERSION" \
    "$OUT_PKG"

rm -rf "$WORK_DIR"
echo "✓ Built $OUT_PKG"
