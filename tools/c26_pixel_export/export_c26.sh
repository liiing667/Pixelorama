#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON:-python3}"
PXO="${1:?usage: export_c26.sh /path/to/original.pxo [output_dir]}"
OUT="${2:-$ROOT/artifacts/pixelorama_frames}"
"$PYTHON_BIN" "$ROOT/tools/c26_pixel_export/pxo_render.py" \
  "$PXO" --output "$OUT" --prefix frame_ --digits 4 \
  --compress-level "${PNG_COMPRESS_LEVEL:-1}" --verify-decode
"$PYTHON_BIN" "$ROOT/tools/c26_pixel_export/verify_outputs.py" \
  --output "$OUT" --pxo "$PXO"
