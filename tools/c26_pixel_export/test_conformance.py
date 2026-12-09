#!/usr/bin/env python3
"""Exact small-scenario conformance against the observed native Pixelorama run.

The reference hashes are the RGBA-byte hex SHA-256 values printed by
``client/evidence/C26-pixelorama-native-minimal.log`` in the C26 authoring
workspace.  The synthetic PXO reproduces the same 2 frames, 4 layers,
128? no: Godot's 8-bit fill stores alpha 0.5 as byte 127 in this path, so
that payload byte is used.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pngcodec import decode_png  # noqa: E402
from pxo_render import render_pxo  # noqa: E402


EXPECTED_HEX_SHA = [
    "159e9c6d90206a024c9000fa94030226294eb2d3137ba8055cef006dda416e90",
    "7c43b7490fa60319b4100640e3f44f5060001607420f535812b2709a6696302f",
]


def build_pxo(path: Path) -> None:
    width = height = 32
    layers = []
    for i in range(4):
        layers.append(
            {
                "name": f"tiny-layer-{i}",
                "type": 0,
                "visible": i != 3,
                "opacity": 0.5 if i == 2 else 1.0,
                "blend_mode": 0,
                "clipping_mask": i == 2,
                "parent": -1,
                "locked": False,
                "effects": [],
                "animated_params": {"opacity": {}},
                "metadata": {},
                "ui_color": "(0.0, 0.0, 0.0, 0.0)",
            }
        )

    frames = []
    images = []
    for frame in range(2):
        frame_images = []
        for layer in range(4):
            image = np.zeros((height, width, 4), dtype=np.uint8)
            if layer == 0:
                image[:] = (153, 153, 153, 255)  # Color(0.6, 0.6, 0.6, 1)
            elif layer == 1:
                x = 4 + frame * 12
                # Godot Image.fill(Color(1, 0, 0, 0.5)) yields the observed
                # normalized alpha path corresponding to byte 127 here.
                image[4:14, x : x + 10] = (255, 0, 0, 127)
            elif layer == 2:
                image[:] = (0, 0, 255, 255)
            else:
                image[:] = (0, 255, 0, 255)  # hidden green
            frame_images.append(image)
        images.append(frame_images)
        frames.append(
            {
                "cels": [
                    {
                        "image_size": "Vector2i(32, 32)",
                        "offset": "Vector2i(0, 0)",
                        "opacity": 1.0,
                        "z_index": 0,
                        "metadata": {},
                        "ui_color": "(0.0, 0.0, 0.0, 0.0)",
                    }
                    for _ in range(4)
                ],
                "duration": 1.0,
                "metadata": {},
            }
        )

    project = {
        "size_x": width,
        "size_y": height,
        "frames": frames,
        "layers": layers,
        "pxo_version": 8,
        "pixelorama_version": "v1.2.5-dev",
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        zf.writestr("data.json", json.dumps(project, ensure_ascii=False))
        zf.writestr("mimetype", "application/x-pixelorama")
        for frame in range(2):
            for layer in range(4):
                zf.writestr(
                    f"image_data/frames/{frame + 1}/layer_{layer + 1}",
                    images[frame][layer].tobytes(),
                )


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="c26-conformance-"))
    pxo = work / "conformance.pxo"
    out = work / "frames"
    build_pxo(pxo)
    report = render_pxo(pxo, out, compress_level=1, verify_decode=True)

    failures = []
    for index, expected in enumerate(EXPECTED_HEX_SHA):
        name = f"frame_{index + 1:04d}.png"
        rgba = decode_png(out / name)
        actual = hashlib.sha256(rgba.tobytes().hex().encode("ascii")).hexdigest()
        if actual != expected:
            failures.append(f"{name}: RGBA hex SHA {actual} != {expected}")
        if rgba[8, 8].tolist() != [153, 58 if index == 0 else 153, 121 if index == 0 else 153, 255]:
            failures.append(f"{name}: unexpected pixel (8,8) {rgba[8, 8].tolist()}")
        if rgba[8, 20].tolist() != [153, 153 if index == 0 else 58, 153 if index == 0 else 121, 255]:
            failures.append(f"{name}: unexpected pixel (20,8) {rgba[8, 20].tolist()}")
        hidden_green = int(
            ((rgba[..., 1] > 200) & (rgba[..., 0] < 100) & (rgba[..., 2] < 100)).sum()
        )
        if hidden_green:
            failures.append(f"{name}: hidden green pixels present: {hidden_green}")

    print(json.dumps({"work": str(work), "report": report, "failures": failures}, indent=2))
    shutil.rmtree(work, ignore_errors=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
