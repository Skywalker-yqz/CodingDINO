#!/usr/bin/env bash
set -euo pipefail
: "${DRAWAI_CHROMIUM_REAL:?Set the existing Chromium executable path}"
if [ "$(id -u)" = 0 ]; then
    exec "$DRAWAI_CHROMIUM_REAL" --no-sandbox "$@"
fi
exec "$DRAWAI_CHROMIUM_REAL" "$@"
