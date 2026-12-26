#!/usr/bin/env bash
set -euo pipefail

BLENDER_BIN="${BLENDER_BIN:-/Applications/Blender.app/Contents/MacOS/Blender}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== Building Arcadia Valley Blender 5.2 Assets ==="
"$BLENDER_BIN" -b -P "$SCRIPT_DIR/build_architecture.py"
"$BLENDER_BIN" -b -P "$SCRIPT_DIR/build_vineyard_flora.py"
"$BLENDER_BIN" -b -P "$SCRIPT_DIR/build_sculptures_fauna.py"
echo "=== All GLB assets and preview sheets complete ==="
