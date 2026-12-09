#!/usr/bin/env python3
"""Independent decoder/integrity validator for a C26 PNG frame batch."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pngcodec import decode_png  # noqa: E402


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pxo", type=Path, help="optional source PXO for frame count/size")
    parser.add_argument("--manifest", type=Path, help="optional fixture manifest")
    parser.add_argument("--prefix", default="frame_")
    parser.add_argument("--digits", type=int, default=4)
    parser.add_argument("--expected-count", type=int)
    args = parser.parse_args()

    expected_count = args.expected_count
    expected_size = None
    if args.pxo:
        import zipfile
        with zipfile.ZipFile(args.pxo) as zf:
            project = json.loads(zf.read("data.json").decode("utf-8"))
        expected_count = len(project["frames"]) if expected_count is None else expected_count
        expected_size = (int(project["size_x"]), int(project["size_y"]))
    if args.manifest:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        expected_count = manifest["frame_count"]
        expected_size = tuple(manifest["size"])

    files = sorted(args.output.glob(f"{args.prefix}*.png"))
    failures: list[str] = []
    if expected_count is not None and len(files) != expected_count:
        failures.append(f"PNG count {len(files)} != expected {expected_count}")

    decoded: list[np.ndarray] = []
    hashes: list[str] = []
    for index, path in enumerate(files, start=1):
        expected_name = f"{args.prefix}{index:0{args.digits}d}.png"
        if path.name != expected_name:
            failures.append(f"order/name mismatch at {index}: {path.name} != {expected_name}")
        try:
            rgba = decode_png(path)
        except Exception as exc:  # noqa: BLE001 - report every corrupt file
            failures.append(f"{path.name}: decode failed: {type(exc).__name__}: {exc}")
            continue
        decoded.append(rgba)
        hashes.append(sha256_bytes(rgba.tobytes()))
        if expected_size and tuple(rgba.shape[1::-1]) != expected_size:
            failures.append(
                f"{path.name}: size {rgba.shape[1]}x{rgba.shape[0]} != {expected_size[0]}x{expected_size[1]}"
            )
        if rgba.ndim != 3 or rgba.shape[2] != 4:
            failures.append(f"{path.name}: not RGBA")

    if len(decoded) >= 2 and len(set(hashes)) == 1:
        failures.append("all decoded frames are identical")

    if args.manifest and decoded:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        hidden_colors = [tuple(color) for color in manifest.get("tracking_markers", {}).get("hidden_exact_colors", [])]
        corner_points = [tuple(point) for point in manifest.get("tracking_markers", {}).get("transparent_corners", [])]
        for frame_index, rgba in enumerate(decoded):
            for color in hidden_colors:
                matches = int(np.all(rgba == np.array(color, dtype=np.uint8), axis=-1).sum())
                if matches:
                    failures.append(
                        f"frame {frame_index + 1}: hidden color {color} appears {matches} pixels"
                    )
            for x, y in corner_points:
                if rgba[y, x, 3] != 0:
                    failures.append(
                        f"frame {frame_index + 1}: corner ({x},{y}) alpha={int(rgba[y, x, 3])}, expected 0"
                    )

    result = {
        "ok": not failures,
        "output_dir": str(args.output),
        "png_count": len(files),
        "decoded_count": len(decoded),
        "unique_rgba_hashes": len(set(hashes)),
        "failures": failures,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
