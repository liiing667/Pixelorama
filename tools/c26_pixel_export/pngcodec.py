"""Minimal dependency-free RGBA8 PNG writer/reader used by the C26 exporter.

The production exporter writes filter-zero scanlines and validates its own
output with :func:`decode_png`.  The reader also understands the common PNG
filters enough for local verification.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _chunk(chunk_type: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + chunk_type
        + data
        + struct.pack(">I", zlib.crc32(chunk_type + data) & 0xFFFFFFFF)
    )


def encode_png(rgba: np.ndarray, compress_level: int = 3) -> bytes:
    """Encode a contiguous HxWx4 uint8 array as an RGBA PNG."""
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError("encode_png expects an HxWx4 uint8 RGBA array")
    height, width = rgba.shape[:2]
    if width == 0 or height == 0:
        raise ValueError("cannot encode an empty image")

    scanlines = np.empty((height, width * 4 + 1), dtype=np.uint8)
    scanlines[:, 0] = 0  # None filter
    scanlines[:, 1:] = rgba.reshape(height, width * 4)

    compressor = zlib.compressobj(int(compress_level), zlib.DEFLATED, 15)
    idat = compressor.compress(scanlines.tobytes()) + compressor.flush()
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        _PNG_SIGNATURE
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def write_png(path: str | Path, rgba: np.ndarray, compress_level: int = 3) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{__import__('os').getpid()}")
    try:
        temporary.write_bytes(encode_png(rgba, compress_level))
        temporary.replace(path)
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise
    return path


def _paeth(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    p = a.astype(np.int32) + b.astype(np.int32) - c.astype(np.int32)
    pa = np.abs(p - a)
    pb = np.abs(p - b)
    pc = np.abs(p - c)
    out = np.empty_like(a, dtype=np.uint8)
    use_a = (pa <= pb) & (pa <= pc)
    use_b = (~use_a) & (pb <= pc)
    use_c = (~use_a) & (~use_b)
    out[use_a] = a[use_a]
    out[use_b] = b[use_b]
    out[use_c] = c[use_c]
    return out


def decode_png(path: str | Path) -> np.ndarray:
    """Decode an 8-bit RGBA (color type 6) PNG.

    The exporter only produces color type 6/bit depth 8.  Other common RGBA
    PNGs written by the fixture tooling are supported as well.
    """
    blob = Path(path).read_bytes()
    if blob[:8] != _PNG_SIGNATURE:
        raise ValueError(f"not a PNG file: {path}")

    pos = 8
    width = height = bit_depth = color_type = None
    idat_parts: list[bytes] = []
    while pos < len(blob):
        (length,) = struct.unpack(">I", blob[pos : pos + 4])
        chunk_type = blob[pos + 4 : pos + 8]
        data = blob[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, _compression, _filter, _interlace = (
                struct.unpack(">IIBBBBB", data)
            )
        elif chunk_type == b"IDAT":
            idat_parts.append(data)
        elif chunk_type == b"IEND":
            break

    if bit_depth != 8 or color_type != 6:
        raise ValueError(
            f"unsupported PNG {path}: bit_depth={bit_depth} color_type={color_type}"
        )
    raw = zlib.decompress(b"".join(idat_parts))
    stride = width * 4
    expected = height * (stride + 1)
    if len(raw) != expected:
        raise ValueError(f"corrupt PNG scanline data in {path}: {len(raw)} != {expected}")

    decoded = np.empty((height, width, 4), dtype=np.uint8)
    previous = np.zeros((width, 4), dtype=np.uint8)
    raw_pos = 0
    for y in range(height):
        filter_type = raw[raw_pos]
        line = np.frombuffer(
            raw[raw_pos + 1 : raw_pos + 1 + stride], dtype=np.uint8
        ).copy()
        raw_pos += stride + 1
        pixels = line.reshape(width, 4)

        if filter_type == 0:
            current = pixels
        elif filter_type == 1:  # Sub
            current = np.cumsum(pixels.astype(np.uint32), axis=0) & 0xFF
            current = current.astype(np.uint8)
        elif filter_type == 2:  # Up
            current = (pixels.astype(np.uint16) + previous.astype(np.uint16)) & 0xFF
            current = current.astype(np.uint8)
        elif filter_type == 3:  # Average
            left = np.zeros_like(pixels)
            left[1:, :] = pixels[:-1, :]  # predictor only needs reconstructed left here
            avg = (left.astype(np.uint16) + previous.astype(np.uint16)) // 2
            current = (pixels.astype(np.uint16) + avg) & 0xFF
            current = current.astype(np.uint8)
        elif filter_type == 4:  # Paeth
            # Reconstruct sequentially because the left predictor is causal.
            current = np.empty_like(pixels)
            for x in range(width):
                left = current[x - 1] if x else np.zeros(4, dtype=np.uint8)
                above = previous[x]
                upper_left = previous[x - 1] if x else np.zeros(4, dtype=np.uint8)
                current[x] = (
                    pixels[x].astype(np.int16)
                    + _paeth(left, above, upper_left).astype(np.int16)
                ) & 0xFF
        else:
            raise ValueError(f"unsupported PNG filter {filter_type} in {path}")

        decoded[y] = current
        previous = current
    return decoded
