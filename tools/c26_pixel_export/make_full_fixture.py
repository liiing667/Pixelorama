#!/usr/bin/env python3
"""Generate a full-scale 64-frame x 4-layer 1024x1024 .pxo acceptance workload.

This is a local deterministic fixture for the situation in which the task's
original .pxo is not present in the agent filesystem.  It is deliberately a
valid Pixelorama v8 archive and exercises opaque background, per-frame offsets,
layer opacity, a clipping mask, blend modes and a hidden layer.

The generated project is NOT the unavailable original artwork; it is a
machine-checkable workload used to prove the exporter and measure throughput
and RSS at the required resolution/frame count.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pngcodec import encode_png  # noqa: E402


WIDTH = HEIGHT = 1024
FRAME_COUNT = 64
LAYER_COUNT = 4


def paint_mask(
    canvas: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    opacity: float = 1.0,
) -> None:
    """Source-over paint a float/bool mask onto an RGBA uint8 canvas."""
    if mask.dtype != np.float32 and mask.dtype != np.float64:
        mask_f = mask.astype(np.float32)
    else:
        mask_f = mask.astype(np.float32)
    alpha = np.clip(mask_f * np.float32(opacity), 0.0, 1.0)
    old_alpha = canvas[..., 3].astype(np.float32) / 255.0
    out_alpha = alpha + old_alpha * (1.0 - alpha)
    safe_alpha = np.maximum(out_alpha, 1e-6)
    for channel in range(3):
        new_color = (
            np.float32(color[channel]) * alpha
            + canvas[..., channel].astype(np.float32) / 255.0 * old_alpha * (1.0 - alpha) * 255.0
        ) / safe_alpha
        canvas[..., channel] = np.floor(np.clip(new_color, 0, 255) + 0.5).astype(np.uint8)
    canvas[..., 3] = np.floor(np.clip(out_alpha * 255.0, 0, 255) + 0.5).astype(np.uint8)


def circle_mask(x: np.ndarray, y: np.ndarray, cx: float, cy: float, radius: float,
                soft: float = 0.0) -> np.ndarray:
    distance = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    if soft <= 0:
        return distance <= radius
    return np.clip((radius + soft - distance) / soft, 0.0, 1.0)


def rounded_rect_sdf(x: np.ndarray, y: np.ndarray, left: int, top: int,
                     right: int, bottom: int, radius: int) -> np.ndarray:
    cx = (left + right - 1) / 2.0
    cy = (top + bottom - 1) / 2.0
    hx = (right - left) / 2.0
    hy = (bottom - top) / 2.0
    qx = np.abs(x - cx) - (hx - radius)
    qy = np.abs(y - cy) - (hy - radius)
    outside = np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2)
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside - radius


def make_base_layer(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    canvas = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
    sdf = rounded_rect_sdf(x, y, 96, 96, 928, 928, 160)
    panel = sdf <= 0
    edge = np.abs(sdf) <= 7

    t = y / (HEIGHT - 1)
    r = np.clip(34 + 72 * t + 10 * np.sin(y / 47.0), 0, 255)
    g = np.clip(62 + 118 * (0.5 + 0.5 * np.sin(y / 91.0)) + 18 * t, 0, 255)
    b = np.clip(118 + 92 * t + 20 * np.cos(x / 137.0), 0, 255)
    rgb = np.stack((r, g, b), axis=-1)
    canvas[panel, :3] = np.floor(rgb[panel] + 0.5).astype(np.uint8)
    canvas[panel, 3] = 255

    grid = ((x % 64) < 2) | ((y % 64) < 2)
    paint_mask(canvas, grid & panel, (18, 28, 58), 0.28)

    rng = np.random.default_rng(20261210)
    for k in range(14):
        cx = float(180 + (k * 173 + 47) % 664)
        cy = float(180 + (k * 251 + 91) % 664)
        radius = float(34 + (k * 37) % 92)
        color = tuple(int(v) for v in rng.integers(70, 255, size=3))
        paint_mask(canvas, circle_mask(x, y, cx, cy, radius, 18), color, 0.34)

    # Static pixel-art checker accents near the lower-left/upper-right.
    for block_y in range(8):
        for block_x in range(8):
            if (block_x + block_y) % 2 == 0:
                rect = (
                    (x >= 132 + block_x * 24)
                    & (x < 156 + block_x * 24)
                    & (y >= 760 + block_y * 24)
                    & (y < 784 + block_y * 24)
                )
                paint_mask(canvas, rect & panel, (235, 240, 255), 0.55)
    paint_mask(canvas, edge, (226, 236, 255), 0.82)
    return canvas


def make_motion_layer(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    canvas = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
    center = circle_mask(x, y, 512, 512, 300, 24)
    paint_mask(canvas, center, (255, 116, 56), 0.94)
    paint_mask(canvas, np.abs(np.sqrt((x - 512) ** 2 + (y - 512) ** 2) - 220) <= 18,
               (255, 224, 128), 0.82)
    paint_mask(canvas, np.abs(np.sqrt((x - 512) ** 2 + (y - 512) ** 2) - 150) <= 14,
               (255, 246, 210), 0.75)

    # Opaque tracking marker and four cardinal markers.
    paint_mask(canvas, (x >= 448) & (x < 576) & (y >= 448) & (y < 576),
               (255, 255, 0), 1.0)
    for cx, cy in [(512, 256), (768, 512), (512, 768), (256, 512)]:
        paint_mask(canvas, (np.abs(x - cx) < 24) & (np.abs(y - cy) < 24),
                   (255, 255, 255), 1.0)
    return canvas


def make_clip_layer(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    canvas = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
    disk = circle_mask(x, y, 512, 512, 270, 36)
    paint_mask(canvas, disk, (0, 214, 255), 0.82)

    for k in range(9):
        x0 = 210 + k * 72
        bar = (x >= x0) & (x < x0 + 34) & (y >= 170) & (y < 854)
        paint_mask(canvas, bar, (120 + k * 12, 240 - k * 8, 255), 0.72)

    # Strong center marker used by the independent frame validator.
    paint_mask(canvas, (x >= 464) & (x < 560) & (y >= 464) & (y < 560),
               (0, 255, 255), 1.0)
    return canvas


def make_hidden_layer(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    canvas = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
    checker = ((x // 64 + y // 64) % 2) == 0
    paint_mask(canvas, checker, (255, 0, 255), 1.0)
    paint_mask(canvas, ~checker, (0, 255, 0), 1.0)
    # Rare exact hidden marker color; must never survive export.
    paint_mask(canvas, (x >= 400) & (x < 624) & (y >= 400) & (y < 624),
               (255, 0, 254), 1.0)
    return canvas


def frame_offsets(frame: int) -> list[tuple[int, int]]:
    t = 2.0 * math.pi * frame / FRAME_COUNT
    ox1 = int(round(160 * math.sin(t)))
    oy1 = int(round(110 * math.cos(t)))
    ox2 = ox1 + int(round(36 * math.sin(2.0 * t)))
    oy2 = oy1 + int(round(28 * math.cos(2.0 * t)))
    return [(0, 0), (ox1, oy1), (ox2, oy2), (0, 0)]


def build_fixture(out_pxo: Path, clean: bool = False) -> dict[str, Any]:
    if out_pxo.exists() and clean:
        out_pxo.unlink()
    out_pxo.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = out_pxo.with_suffix(".manifest.json")
    if manifest_path.exists() and clean:
        manifest_path.unlink()

    y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.int32)
    layer_images = [
        make_base_layer(x, y),
        make_motion_layer(x, y),
        make_clip_layer(x, y),
        make_hidden_layer(x, y),
    ]
    layer_bytes = [image.tobytes() for image in layer_images]

    layer_defs = [
        {"name": "01_Background", "blend_mode": 0, "opacity": 1.0, "clipping_mask": False,
         "visible": True, "type": 0},
        {"name": "02_Motion_Multiply", "blend_mode": 3, "opacity": 0.92, "clipping_mask": False,
         "visible": True, "type": 0},
        {"name": "03_Clipped_Screen", "blend_mode": 7, "opacity": 0.80, "clipping_mask": True,
         "visible": True, "type": 0},
        {"name": "04_Hidden_Distraction", "blend_mode": 13, "opacity": 1.0, "clipping_mask": False,
         "visible": False, "type": 0},
    ]
    layers = []
    for index, definition in enumerate(layer_defs):
        layers.append(
            {
                **definition,
                "locked": False,
                "parent": -1,
                "new_cels_linked": False,
                "effects": [],
                "animated_params": {"opacity": {}},
                "metadata": {},
                "ui_color": "(0.0, 0.0, 0.0, 0.0)",
                "index": index,
            }
        )

    frames = []
    offsets_by_frame: list[list[list[int]]] = []
    for frame in range(FRAME_COUNT):
        offsets = frame_offsets(frame)
        offsets_by_frame.append([[ox, oy] for ox, oy in offsets])
        cels = []
        for layer_index, (ox, oy) in enumerate(offsets):
            cels.append(
                {
                    "image_size": f"Vector2i({WIDTH}, {HEIGHT})",
                    "offset": f"Vector2i({ox}, {oy})",
                    "opacity": 1.0,
                    "z_index": 0,
                    "metadata": {},
                    "ui_color": "(0.0, 0.0, 0.0, 0.0)",
                }
            )
        frames.append({"cels": cels, "duration": 1.0, "metadata": {}})

    # Make a tiny preview PNG with the local encoder; Pixelorama can ignore a
    # non-256 thumbnail in this synthetic archive.
    preview_png = encode_png(layer_images[0][::4, ::4, :], compress_level=6)

    project = {
        "author_company": "C26 acceptance fixture",
        "author_contact": "",
        "author_display_name": "c26-local-generator",
        "author_real_name": "",
        "brushes": [],
        "color_mode": 5,
        "current_frame": 0,
        "current_layer": 1,
        "export_profile": {
            "crop_mode": "0",
            "current_tab": "0",
            "direction": "0",
            "directory_path": json.dumps(str(out_pxo.parent)),
            "erase_unselected_area": "false",
            "export_json": "false",
            "export_layers": "0",
            "file_format": "0",
            "file_name": json.dumps(out_pxo.stem),
            "frame_current_tag": "0",
            "include_tag_in_filename": "false",
            "interpolation": "0",
            "lines_count": "1",
            "new_dir_for_each_frame_tag": "false",
            "number_of_digits": "4",
            "number_of_frames": str(FRAME_COUNT),
            "orientation": "0",
            "repeat_count": "0",
            "resize": "100",
            "save_quality": "0.75",
            "separator_character": "\"_\"",
            "sheet_layers_as_separate_files": "false",
            "split_layers": "false",
        },
        "fps": 16.0,
        "frames": frames,
        "guides": [],
        "layers": layers,
        "license": "",
        "metadata": {"c26_fixture": True},
        "next_keyframe_id": 0,
        "palettes": [],
        "pixelorama_version": "v1.2.5-dev",
        "pxo_version": 8,
        "project_current_palette_name": "",
        "reference_images": [],
        "size_x": WIDTH,
        "size_y": HEIGHT,
        "symmetry_points": [WIDTH - 1.0, HEIGHT - 1.0],
        "tags": [],
        "tile_mode_x_basis_x": WIDTH,
        "tile_mode_x_basis_y": 0,
        "tile_mode_y_basis_x": 0,
        "tile_mode_y_basis_y": HEIGHT,
        "tilesets": [],
        "user_data": "",
        "vanishing_points": [],
    }

    with zipfile.ZipFile(out_pxo, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1,
                        allowZip64=True) as zf:
        zf.writestr("data.json", json.dumps(project, ensure_ascii=False, separators=(",", ":")))
        zf.writestr("mimetype", "application/x-pixelorama")
        zf.writestr("preview.png", preview_png)
        for frame in range(FRAME_COUNT):
            for layer in range(LAYER_COUNT):
                zf.writestr(
                    f"image_data/frames/{frame + 1}/layer_{layer + 1}",
                    layer_bytes[layer],
                )
                # Pixelorama writes a one-byte indices payload for RGBA projects.
                zf.writestr(
                    f"image_data/frames/{frame + 1}/indices_layer_{layer + 1}",
                    b"\x00",
                )

    manifest = {
        "schema": "c26-full-fixture-manifest/v1",
        "pxo": str(out_pxo),
        "frame_count": FRAME_COUNT,
        "layer_count": LAYER_COUNT,
        "size": [WIDTH, HEIGHT],
        "offsets_by_frame": offsets_by_frame,
        "layer_semantics": layer_defs,
        "tracking_markers": {
            "motion_yellow_source_rect": [448, 448, 128, 128],
            "clip_cyan_source_rect": [464, 464, 96, 96],
            "hidden_exact_colors": [[255, 0, 255, 255], [0, 255, 0, 255], [255, 0, 254, 255]],
            "transparent_corners": [[0, 0], [1023, 0], [0, 1023], [1023, 1023]],
        },
        "note": "Synthetic local workload; not the unavailable original artwork.",
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    return manifest

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/tmp/c26-full-fixture/c26_64x4.pxo"))
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    manifest = build_fixture(args.out, clean=args.clean)
    size = args.out.stat().st_size
    print(json.dumps({"ok": True, "pxo": str(args.out), "bytes": size,
                      "manifest": str(args.out.with_suffix(".manifest.json")),
                      "frames": FRAME_COUNT, "layers": LAYER_COUNT,
                      "size": [WIDTH, HEIGHT]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
