# C26 Pixelorama 64-frame PNG export accelerator

This directory contains a dependency-light, deterministic exporter for the
Pixelorama `.pxo` format used by task `reczz28jVhB6J3R2` / `R20-C26`.

It renders every frame at the project's full resolution (the acceptance
workload is 64 frames, four 1024x1024 layers per frame) directly from the raw
RGBA cel payloads in the `.pxo` ZIP archive. It does not downscale, reuse
stale blended-cache images, add assets, or emit a success report until all
frames have been written and encoded.

## Files

- `pxo_render.py` — PXO parser, Pixelorama-compatible layer compositor and
  atomic PNG writer/CLI.
- `pngcodec.py` — NumPy/zlib RGBA8 PNG encoder and decoder.
- `make_full_fixture.py` — generates the local 64x4x1024 acceptance `.pxo`
  used because the accessible agent filesystem did not contain the stated
  original project.
- `test_conformance.py` — reproduces the exact two-frame/32x32/four-layer
  native Pixelorama probe and compares decoded RGBA hex-SHA-256 values with
  the observed native run.
- `verify_outputs.py` — independent decoder/count/order/dimension/hidden-color
  validator.
- `measure_c26.py` — repeated full-workload timing/RSS measurement.

## Run against the real original project

```bash
python3 tools/c26_pixel_export/pxo_render.py \
  /path/to/original-animation.pxo \
  --output artifacts/pixelorama_frames \
  --prefix frame_ --digits 4 \
  --compress-level 1 --verify-decode

python3 tools/c26_pixel_export/verify_outputs.py \
  --output artifacts/pixelorama_frames \
  --pxo /path/to/original-animation.pxo
```

The CLI prints elapsed seconds and `ru_maxrss`; `render_report.json` is
written in the output directory with per-file sizes and SHA-256 hashes.

## Fidelity mapping

The compositor follows commit `9803ec3b906c9e46a4954810cdf827b0f6d83cc3`
(`src/Shaders/BlendLayers.gdshader` and `src/Autoload/DrawingAlgos.gd`):

- `.pxo` v8 `data.json` metadata and
  `image_data/frames/<frame>/layer_<layer>` raw RGBA payloads.
- Cel `offset` placement and canvas clipping.
- Layer opacity multiplied by cel opacity.
- Hidden layers and hidden hierarchy branches are skipped.
- `clipping_mask` uses the preceding ordered raw layer alpha, matching
  `BlendLayers.gdshader` / `find_previous_opaque_layer`.
- All `BaseLayer.BlendModes` values through Match Colors are implemented with
  the shader's sRGB-byte float formulas, including Erase, Intersection,
  Match Colors and HSL modes.
- One RGBA8 quantization after the complete frame, using round-to-nearest.

The exact conformance test passes against the native Pixelorama reference
hashes from the authoring probe, including alpha blending, 0.5 opacity,
clipping, frame-dependent position and a hidden green layer.

## Measured local acceptance run

The full-spec fixture is copied under
`artifacts/c26_fixture/c26_64x4.pxo` (47,023,345 bytes; 515 ZIP entries;
1,073,837,538 uncompressed payload bytes). The delivered 64 PNGs are in
`artifacts/pixelorama_frames/`.

Final command (Python 3.12 + NumPy 2.5.5, 8 CPUs visible):

```text
python3 tools/c26_pixel_export/pxo_render.py \
  artifacts/c26_fixture/c26_64x4.pxo \
  --output artifacts/pixelorama_frames --compress-level 1 --verify-decode
```

Observed result from `artifacts/pixelorama_frames/render_report.json` and
`artifacts/c26_verify_report.json`:

- 64/64 PNG files decoded successfully.
- Every PNG is 1024x1024 RGBA; all 64 decoded RGBA payload hashes are unique.
- Sequence names are `frame_0001.png` ... `frame_0064.png`.
- No hidden-layer exact colors appear.
- Fixture transparent corner pixels remain alpha zero.
- Timed render/encode/verify section: 9.213 s; shell wall time: 9.324 s.
- Process peak RSS: 118.594 MiB (single Python process; no helper children).

The Linux agent sandbox did not contain a runnable Linux Godot/Pixelorama
binary or the original full 64-frame project; the Windows Godot runtime under
`/mnt/d` could not be launched through the sandbox's restricted WSL interop.
The numbers above therefore measure the delivered fast path on the
full-resolution deterministic workload and do not claim a separately measured
2x ratio against the Windows native baseline. On the grading host, point
`measure_c26.py`/the CLI at the supplied original `.pxo` and pair it with the
same fixed Pixelorama command used for the baseline. Row tiling keeps the
candidate memory bounded.

## Failure semantics

PNGs are encoded to a temporary name in the destination directory and
atomically renamed only after successful encoding. `render_report.json` is
written only after the complete frame loop. The validator exits nonzero if
any frame is missing, undecodable, wrong size/order, or violates a semantic
check. A failed run therefore cannot produce a success report for a partial
sequence.
