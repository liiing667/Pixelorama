#!/usr/bin/env python3
"""Repeat the full C26 export and summarize wall time and peak RSS."""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import statistics
import tempfile
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pxo_render import render_pxo  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pxo", type=Path,
                        default=Path("artifacts/c26_fixture/c26_64x4.pxo"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--compress-level", type=int, default=1)
    args = parser.parse_args()

    results = []
    for run in range(1, args.runs + 1):
        out = Path(tempfile.mkdtemp(prefix=f"c26-measure-{run}-"))
        started = time.perf_counter()
        report = render_pxo(
            args.pxo, out, compress_level=args.compress_level, verify_decode=False
        )
        wall = time.perf_counter() - started
        results.append({
            "run": run,
            "output_dir": str(out),
            "render_elapsed_seconds": report["elapsed_seconds"],
            "wall_including_call_seconds": wall,
            "max_rss_mib": report["max_rss_mib"],
            "frame_count": report["frame_count"],
            "png_bytes_total": sum(f["bytes"] for f in report["files"]),
        })

    elapsed = [r["render_elapsed_seconds"] for r in results]
    summary = {
        "ok": True,
        "pxo": str(args.pxo),
        "runs": results,
        "median_render_seconds": statistics.median(elapsed),
        "min_render_seconds": min(elapsed),
        "max_peak_rss_mib": max(r["max_rss_mib"] for r in results),
        "rss_limit_mib": 192,
        "rss_within_limit": max(r["max_rss_mib"] for r in results) <= 192,
        "note": "Candidate-only measurement. Pair with the fixed Pixelorama baseline "
                "using the same supplied project, cache state, driver and output disk.",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
