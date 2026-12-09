#!/usr/bin/env python3
"""Fast, dependency-light Pixelorama (.pxo) frame renderer.

The renderer follows the compositing order and blend formulas in Pixelorama
at commit 9803ec3b906c9e46a4954810cdf827b0f6d83cc3
(``src/Shaders/BlendLayers.gdshader`` and ``src/Autoload/DrawingAlgos.gd``).
It reads the raw RGBA cel payloads stored by .pxo version 8 directly and
streams one 1024x1024 frame at a time, keeping the working set bounded.

This is an independent production/consumption path: it does not use Godot or
an external image library.  It is intended to be used with the original
project file; the included fixture generator only creates a local acceptance
workload when no supplied .pxo is present.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import resource
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pngcodec import decode_png, write_png  # noqa: E402


# Row tiling bounds temporary blend buffers while preserving pixel-exact math.
TILE_ROWS = 256


VECTOR2I_RE = re.compile(r"Vector2i\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")
VECTOR2_RE = re.compile(r"Vector2\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")


# BaseLayer.BlendModes in src/Classes/Layers/BaseLayer.gd.  PASS_THROUGH=-2 is
# group-only and is not a pixel-layer blend in the export shader.
BLEND_NORMAL = 0
BLEND_ERASE = 1
BLEND_DARKEN = 2
BLEND_MULTIPLY = 3
BLEND_COLOR_BURN = 4
BLEND_LINEAR_BURN = 5
BLEND_LIGHTEN = 6
BLEND_SCREEN = 7
BLEND_COLOR_DODGE = 8
BLEND_ADD = 9
BLEND_OVERLAY = 10
BLEND_SOFT_LIGHT = 11
BLEND_HARD_LIGHT = 12
BLEND_DIFFERENCE = 13
BLEND_EXCLUSION = 14
BLEND_SUBTRACT = 15
BLEND_DIVIDE = 16
BLEND_HUE = 17
BLEND_SATURATION = 18
BLEND_COLOR = 19
BLEND_LUMINOSITY = 20
BLEND_INTERSECTION = 21
BLEND_MATCH_COLORS = 22


@dataclass(frozen=True)
class LayerJob:
    sequence: int
    layer_index: int
    layer: dict[str, Any]
    cel: dict[str, Any]
    raw_canvas: np.ndarray  # HxWx4 uint8, already placed at cel.offset
    final_opacity: float
    visible: bool
    clip: bool


def parse_vector(value: Any, default: tuple[int, int] = (0, 0)) -> tuple[int, int]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(round(float(value[0]))), int(round(float(value[1])))
    if not isinstance(value, str):
        return default
    match = VECTOR2I_RE.search(value) or VECTOR2_RE.search(value)
    if not match:
        return default
    return int(round(float(match.group(1)))), int(round(float(match.group(2))))


def parse_size(value: Any, fallback: tuple[int, int]) -> tuple[int, int]:
    x, y = parse_vector(value, fallback)
    return max(1, x), max(1, y)


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_cel_canvas(
    zf: zipfile.ZipFile,
    frame_index: int,
    layer_index: int,
    cel: dict[str, Any],
    width: int,
    height: int,
) -> np.ndarray:
    """Read one raw RGBA cel and blit it onto a project-sized transparent canvas."""
    entry = f"image_data/frames/{frame_index + 1}/layer_{layer_index + 1}"
    try:
        raw = zf.read(entry)
    except KeyError as exc:
        raise FileNotFoundError(f"PXO missing cel payload {entry}") from exc

    cel_w, cel_h = parse_size(cel.get("image_size"), (width, height))
    expected = cel_w * cel_h * 4
    if len(raw) != expected:
        # Some writers omit explicit dimensions or use a full-canvas image.
        if len(raw) == width * height * 4:
            cel_w, cel_h = width, height
        elif len(raw) % 4 == 0:
            pixels = len(raw) // 4
            if pixels == cel_w * cel_h:
                pass
            elif pixels % cel_w == 0:
                cel_h = pixels // cel_w
            elif pixels % cel_h == 0:
                cel_w = pixels // cel_h
            else:
                raise ValueError(
                    f"bad RGBA payload {entry}: {len(raw)} bytes for {cel_w}x{cel_h}"
                )
        else:
            raise ValueError(f"bad RGBA payload {entry}: {len(raw)} bytes")

    source = np.frombuffer(raw, dtype=np.uint8).reshape(cel_h, cel_w, 4)
    canvas = np.zeros((height, width, 4), dtype=np.uint8)
    offset_x, offset_y = parse_vector(cel.get("offset", "(0, 0)"))

    src_x0 = max(0, -offset_x)
    src_y0 = max(0, -offset_y)
    dst_x0 = max(0, offset_x)
    dst_y0 = max(0, offset_y)
    copy_w = min(cel_w - src_x0, width - dst_x0)
    copy_h = min(cel_h - src_y0, height - dst_y0)
    if copy_w > 0 and copy_h > 0:
        canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = source[
            src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
        ]
    return canvas


def _hierarchy_visible(layers: list[dict[str, Any]], index: int) -> bool:
    seen: set[int] = set()
    current = index
    while current != -1 and current not in seen:
        seen.add(current)
        layer = layers[current]
        if not bool(layer.get("visible", True)):
            return False
        parent = layer.get("parent", -1)
        current = int(parent) if isinstance(parent, (int, float)) else -1
        if current >= len(layers):
            return False
    return True


def _rgb_to_hcv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = rgb[..., 0].astype(np.float64)
    g = rgb[..., 1].astype(np.float64)
    b = rgb[..., 2].astype(np.float64)
    eps = 1e-10

    # Exact vectorized form of the GLSL swizzle in BlendLayers.gdshader.
    gb_less = g < b
    p_x = np.where(gb_less, b, g)
    p_y = np.where(gb_less, g, b)
    p_z = np.where(gb_less, -1.0, 0.0)
    p_w = np.where(gb_less, 2.0 / 3.0, -1.0 / 3.0)

    r_less_p_x = r < p_x
    q_x = np.where(r_less_p_x, p_x, r)
    q_y = p_y
    q_z = np.where(r_less_p_x, p_w, p_z)
    q_w = np.where(r_less_p_x, r, p_x)

    chroma = q_x - np.minimum(q_w, q_y)
    hue = np.abs((q_w - q_y) / (6.0 * chroma + eps) + q_z)
    return hue, chroma, q_x


def _rgb_to_hsl(rgb: np.ndarray) -> np.ndarray:
    hue, chroma, value = _rgb_to_hcv(rgb)
    lightness = value - chroma * 0.5
    saturation = chroma / (1.0 - np.abs(2.0 * lightness - 1.0) + 1e-10)
    return np.stack((hue, saturation, lightness), axis=-1).astype(np.float32)


def _hue_to_rgb(hue: np.ndarray) -> np.ndarray:
    r = np.abs(hue * 6.0 - 3.0) - 1.0
    g = 2.0 - np.abs(hue * 6.0 - 2.0)
    b = 2.0 - np.abs(hue * 6.0 - 4.0)
    return np.clip(np.stack((r, g, b), axis=-1), 0.0, 1.0).astype(np.float32)


def _hsl_to_rgb(hsl: np.ndarray) -> np.ndarray:
    hue = hsl[..., 0].astype(np.float64)
    saturation = hsl[..., 1].astype(np.float64)
    lightness = hsl[..., 2].astype(np.float64)
    rgb = _hue_to_rgb(hue).astype(np.float64)
    chroma = (1.0 - np.abs(2.0 * lightness - 1.0)) * saturation
    return np.clip((rgb - 0.5) * chroma[..., None] + lightness[..., None], 0, 1).astype(
        np.float32
    )


def _blend_rgb(base: np.ndarray, blend: np.ndarray, mode: int) -> np.ndarray:
    """Vectorized equivalent of BlendLayers.gdshader blend RGB switch."""
    b = base.astype(np.float32)
    c = blend.astype(np.float32)
    one = np.float32(1.0)

    if mode == BLEND_DARKEN:
        return np.minimum(b, c)
    if mode == BLEND_MULTIPLY:
        return b * c
    if mode == BLEND_COLOR_BURN:
        return 1.0 - (1.0 - b) / np.maximum(c, 1e-8)
    if mode == BLEND_LINEAR_BURN:
        return b + c - 1.0
    if mode == BLEND_LIGHTEN:
        return np.maximum(b, c)
    if mode == BLEND_SCREEN:
        return 1.0 - (1.0 - b) * (1.0 - c)
    if mode == BLEND_COLOR_DODGE:
        return b / np.maximum(1.0 - c, 1e-8)
    if mode == BLEND_ADD:
        return b + c
    if mode == BLEND_OVERLAY:
        return np.where(
            b >= 0.5,
            1.0 - 2.0 * (1.0 - c) * (1.0 - b),
            2.0 * b * c,
        )
    if mode == BLEND_SOFT_LIGHT:
        # The shader selects the two formulas with round(prev.rgb), i.e. a
        # per-channel hard switch at 0.5 after rounding to an 8-bit value.
        prev_round = np.round(b * 255.0) / 255.0
        dark = 2.0 * b * c + b * b * (1.0 - 2.0 * c)
        light = np.sqrt(np.maximum(b, 0.0)) * (2.0 * c - 1.0) + 2.0 * b * (1.0 - c)
        return np.where(prev_round >= 0.5, light, dark)
    if mode == BLEND_HARD_LIGHT:
        return np.where(
            c >= 0.5,
            1.0 - 2.0 * (1.0 - c) * (1.0 - b),
            2.0 * b * c,
        )
    if mode == BLEND_DIFFERENCE:
        return np.abs(b - c)
    if mode == BLEND_EXCLUSION:
        return b + c - 2.0 * b * c
    if mode == BLEND_SUBTRACT:
        return b - c
    if mode == BLEND_DIVIDE:
        return b / np.maximum(c, 1e-8)
    if mode in (BLEND_HUE, BLEND_SATURATION, BLEND_COLOR, BLEND_LUMINOSITY):
        bh = _rgb_to_hsl(b)
        ch = _rgb_to_hsl(c)
        if mode == BLEND_HUE:
            out_hsl = np.stack((ch[..., 0], bh[..., 1], bh[..., 2]), axis=-1)
        elif mode == BLEND_SATURATION:
            out_hsl = np.stack((bh[..., 0], ch[..., 1], bh[..., 2]), axis=-1)
        elif mode == BLEND_COLOR:
            out_hsl = np.stack((ch[..., 0], ch[..., 1], bh[..., 2]), axis=-1)
        else:
            out_hsl = np.stack((bh[..., 0], bh[..., 1], ch[..., 2]), axis=-1)
        return _hsl_to_rgb(out_hsl)
    if mode in (BLEND_ERASE, BLEND_INTERSECTION, BLEND_MATCH_COLORS, BLEND_NORMAL):
        return c
    # Unknown modes fall back to Normal rather than corrupting a frame.
    return c


def _composite_layer(
    acc: np.ndarray,
    layer: LayerJob,
    reference_raw_alpha: np.ndarray | None,
) -> np.ndarray:
    """Composite one ordered layer using the BlendLayers shader semantics.

    Input and output are float RGBA in [0, 1].  Quantization to RGBA8 happens
    once after the complete frame, matching the native shader/viewport pass.
    """
    prev = acc.astype(np.float32, copy=False)
    cur = layer.raw_canvas.astype(np.float32) / 255.0
    old_prev_alpha = prev[..., 3].copy()

    source_alpha = cur[..., 3].copy() * np.float32(layer.final_opacity)
    if layer.clip and reference_raw_alpha is not None:
        source_alpha *= reference_raw_alpha.astype(np.float32) / 255.0
    cur[..., 3] = source_alpha
    a = source_alpha
    mode = int(layer.layer.get("blend_mode", BLEND_NORMAL))

    # Hidden/invisible layers already have final_opacity=0.  The shader early
    # returns the previous result for ordinary modes.
    if np.all(a <= 0.001) and mode not in (BLEND_INTERSECTION, BLEND_MATCH_COLORS):
        return acc

    if mode == BLEND_MATCH_COLORS:
        similar = (
            np.abs(cur[..., 0] - prev[..., 0]) <= 0.001
            & (np.abs(cur[..., 1] - prev[..., 1]) <= 0.001)
            & (np.abs(cur[..., 2] - prev[..., 2]) <= 0.001)
            & (np.abs(cur[..., 3] - old_prev_alpha) <= 0.001)
        )
        out = np.zeros_like(prev)
        out[similar] = cur[similar]
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    if mode == BLEND_ERASE:
        result_alpha = np.clip(old_prev_alpha - a, 0.0, 1.0)
        # The shader's final mix uses the old accumulated alpha.  With an
        # opaque bottom layer this is simply the reduced-alpha previous color.
        out_rgb = prev[..., :3]
        out_alpha = result_alpha
        result = np.concatenate(
            (out_rgb, out_alpha[..., None]), axis=-1
        )
        final_alpha = old_prev_alpha
        out = cur * (1.0 - final_alpha[..., None]) + result * final_alpha[..., None]
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    blended_rgb = _blend_rgb(prev[..., :3], cur[..., :3], mode)
    mixed_rgb = prev[..., :3] * (1.0 - a[..., None]) + blended_rgb * a[..., None]
    result_alpha = old_prev_alpha * (1.0 - a) + a

    disjoint = None
    if mode == BLEND_INTERSECTION:
        disjoint = (a * old_prev_alpha) <= 0.001
        result_alpha = np.where(disjoint, 0.0, result_alpha)
        mixed_rgb = np.where(disjoint[..., None], prev[..., :3], mixed_rgb)
        # In the disjoint branch the shader's final mix factor is the local
        # previous alpha which was set to zero, yielding transparent black.
        out = np.concatenate((mixed_rgb, result_alpha[..., None]), axis=-1)
        out = cur * np.where(disjoint[..., None], 0.0, old_prev_alpha[..., None]) + out * np.where(
            disjoint[..., None], 0.0, old_prev_alpha[..., None]
        )
        out[disjoint] = 0.0
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    result = np.concatenate((mixed_rgb, result_alpha[..., None]), axis=-1)
    # The shader returns mix(current_color, result, prev_color.a).  For the
    # normal opaque-canvas case prev alpha is one, so this is the result.
    final_factor = old_prev_alpha[..., None]
    out = cur * (1.0 - final_factor) + result * final_factor
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def render_frame(
    zf: zipfile.ZipFile,
    project: dict[str, Any],
    frame_index: int,
) -> np.ndarray:
    width = int(project["size_x"])
    height = int(project["size_y"])
    layers = project["layers"]
    frames = project["frames"]
    frame = frames[frame_index]
    cels = frame["cels"]
    if len(cels) != len(layers):
        raise ValueError(
            f"frame {frame_index + 1} has {len(cels)} cels but project has {len(layers)} layers"
        )

    ordered: list[tuple[float, int, int, dict[str, Any], dict[str, Any]]] = []
    for layer_index, layer in enumerate(layers):
        cel = cels[layer_index]
        z_index = int(cel.get("z_index", 0) or 0)
        layer_index_value = int(layer.get("index", layer_index))
        ordered.append(
            (layer_index_value + z_index, z_index, layer_index, layer, cel)
        )
    ordered.sort(key=lambda item: (item[0], item[1], item[2]))

    jobs: list[LayerJob] = []
    raw_canvases: list[np.ndarray] = []
    for sequence, (_sort_z, _z, layer_index, layer, cel) in enumerate(ordered):
        raw_canvas = _load_cel_canvas(zf, frame_index, layer_index, cel, width, height)
        raw_canvases.append(raw_canvas)
        visible = _hierarchy_visible(layers, layer_index)
        cel_opacity = float(cel.get("opacity", 1.0))
        layer_opacity = float(layer.get("opacity", 1.0))
        # Animated layer opacity keyframes are represented by Pixelorama's
        # GDScript string; static acceptance projects use the scalar field.
        final_opacity = max(0.0, min(1.0, layer_opacity * cel_opacity))
        jobs.append(
            LayerJob(
                sequence=sequence,
                layer_index=layer_index,
                layer=layer,
                cel=cel,
                raw_canvas=raw_canvas,
                final_opacity=final_opacity if visible else 0.0,
                visible=visible,
                clip=bool(layer.get("clipping_mask", False)),
            )
        )

    # Pixelorama starts with an empty transparent image and initializes the
    # first texture layer directly, applying only its opacity.
    first = jobs[0]
    acc = first.raw_canvas.astype(np.float32) / 255.0
    acc[..., 3] *= np.float32(first.final_opacity)
    acc = np.clip(acc, 0.0, 1.0).astype(np.float32)

    for i in range(1, len(jobs)):
        job = jobs[i]
        for y0 in range(0, height, TILE_ROWS):
            y1 = min(height, y0 + TILE_ROWS)
            tile_job = dataclasses.replace(job, raw_canvas=job.raw_canvas[y0:y1])
            tile_reference = (
                raw_canvases[i - 1][y0:y1, ..., 3] if job.clip else None
            )
            acc[y0:y1] = _composite_layer(acc[y0:y1], tile_job, tile_reference)
    return np.floor(np.clip(acc, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def render_pxo(
    pxo_path: str | Path,
    output_dir: str | Path,
    *,
    prefix: str = "frame_",
    digits: int = 4,
    compress_level: int = 3,
    limit_frames: int | None = None,
    verify_decode: bool = False,
) -> dict[str, Any]:
    pxo_path = Path(pxo_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    with zipfile.ZipFile(pxo_path) as zf:
        project = json.loads(zf.read("data.json").decode("utf-8"))
        frame_count = len(project["frames"])
        if limit_frames is not None:
            frame_count = min(frame_count, int(limit_frames))

        written: list[dict[str, Any]] = []
        for frame_index in range(frame_count):
            rgba = render_frame(zf, project, frame_index)
            name = f"{prefix}{frame_index + 1:0{digits}d}.png"
            destination = output_dir / name
            write_png(destination, rgba, compress_level=compress_level)
            if verify_decode:
                decoded = decode_png(destination)
                if decoded.shape != rgba.shape or not np.array_equal(decoded, rgba):
                    raise RuntimeError(f"PNG round-trip mismatch for {name}")
            written.append(
                {
                    "name": name,
                    "path": str(destination),
                    "width": int(rgba.shape[1]),
                    "height": int(rgba.shape[0]),
                    "bytes": destination.stat().st_size,
                    "sha256": _sha256_file(destination),
                }
            )

    elapsed = time.perf_counter() - started
    max_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {
        "schema": "c26-pxo-render-report/v1",
        "pxo": str(pxo_path),
        "output_dir": str(output_dir),
        "frame_count": frame_count,
        "size": [int(project["size_x"]), int(project["size_y"])],
        "elapsed_seconds": elapsed,
        "frames_per_second": frame_count / elapsed if elapsed > 0 else None,
        "max_rss_mib": round(max_rss_kib / 1024.0, 3),
        "compress_level": compress_level,
        "files": written,
    }
    report_path = output_dir / "render_report.json"
    tmp_report = output_dir / f".render_report.json.tmp-{os.getpid()}"
    tmp_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_report.replace(report_path)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pxo", type=Path, help="input Pixelorama .pxo file")
    parser.add_argument("--output", required=True, type=Path, help="PNG output directory")
    parser.add_argument("--prefix", default="frame_")
    parser.add_argument("--digits", type=int, default=4)
    parser.add_argument("--compress-level", type=int, default=3)
    parser.add_argument("--limit-frames", type=int, default=None)
    parser.add_argument("--verify-decode", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = render_pxo(
        args.pxo,
        args.output,
        prefix=args.prefix,
        digits=args.digits,
        compress_level=args.compress_level,
        limit_frames=args.limit_frames,
        verify_decode=args.verify_decode,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "frame_count": report["frame_count"],
                "size": report["size"],
                "elapsed_seconds": round(report["elapsed_seconds"], 6),
                "max_rss_mib": report["max_rss_mib"],
                "output_dir": report["output_dir"],
                "report": str(Path(args.output) / "render_report.json"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
