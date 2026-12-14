# Changelog

All notable changes to `ascend-diffrast` are documented here.
Quantitative claims cite a file in this package or the verified Ascend 910C experiment logs.

## v0.3.0 — 2026-12-14

Hardware for all NPU measurements: Huawei Ascend 910C (`Ascend910_9362`, 32 AI Vector Cores), CANN 9.0.0, PyTorch 2.7.1, `torch_npu 2.7.1.post4`.

### Added
- **Native area-weighted NPOT mipmap & trilinear filtering (`dr.trilinear_texture`, `dr.interpolate_trilinear`, `dr.build_mipmap_pyramid`, `dr.pullback_mipmap_pyramid`, `dr.trilinear_forward`, `dr.trilinear_backward`):**
  - Pure Ascend C kernels (`mipmap_area_kernel.cpp`, `mipmap_area_backward_kernel.cpp`, `trilinear_forward_kernel.cpp`, `trilinear_backward_kernel.cpp`) with zero GM atomics in backward and strict fail-closed NPU-only API (`MipmapUnavailableError`, no silent CPU fallback).
  - Bounded device-table caches (`MipmapLevelDeviceTables`, `TrilinearMetaDeviceTables`) + F4 `torch::empty` pyramid and single reused workspace in `python/ascend_diffrast_ext.cpp`.
  - 1D UB input batching (`TRI_FWD_BATCH = 256`, `7 KB` UB ≪ `256 KB` limit) and stack-cached level dimensions/offsets in `trilinear_forward_kernel.cpp`.
- **Hybrid autopilot (`dr.hybrid_autopilot`, `python/ascend_diffrast/autopilot.py`):** captures `forward + loss + backward` into an `NPUGraph` while keeping Adam/SGD safely in eager mode with automatic warmup, parameter/state reset, and in-place gradient zeroing.
- **2-Minute Quickstart (`examples/quickstart_v03.py`):** self-contained end-to-end texture optimization demo (`dr.trilinear_texture` + `dr.hybrid_autopilot`), verified live on Ascend 910C (`100 steps in 864.5 ms`, `8.645 ms/step`, `53.48 dB` PSNR).

### Fixed
- `interpolate_simd_kernel.cpp`: fixed UB buffer overflow in `InterpolateFwdSimdKernel` for meshes with `> 32` triangles (`MAX_DIFF_TRIS = 32`) by adding an $O(N)$ direct gather path when `numTris > 32` while keeping the `<= 32` SIMD path bit-for-bit unchanged.
- `rasterize_simd_kernel.cpp`: added missing `PipeBarrier<PIPE_ALL>()` after triangle-batch `DataCopy` for `numTris > 64`.

### Measured on Ascend 910C (3 independent processes, median ms)
- **Hybrid autopilot (R01, T3 `128×128`, 100 steps incl. Adam):** **`1.047 ms/step`** vs eager **`7.329 ms/step`** (**`7.00×`** speedup, **`0.0`** max relative error vs eager across all 3 runs and 300-step check).
- **Mipmap + trilinear optimization (pre-optimization vs. final `v0.3.0`):**
  - `128×128`: `pyramid` **`6.562 → 0.289 ms`** (**`22.71×`**), `pipeline` **`7.559 → 1.026 ms`** (**`7.37×`**)
  - `256×256`: `pyramid` **`7.483 → 0.474 ms`** (**`15.79×`**), `pipeline` **`12.392 → 3.132 ms`** (**`3.96×`**)
  - `512×512`: `pyramid` **`12.318 → 1.605 ms`** (**`7.67×`**), `sample` **`12.741 → 9.237 ms`** (**`1.38×`**), `pipeline` **`25.040 → 11.093 ms`** (**`2.26×`**)
- **Image quality (`512×512` vs 8×8 supersampled reference):**
  - Forward filtering: **S1** `13.99 → 26.64 dB` (**`+12.65 dB`**), **Avocado** `53.08 → 57.95 dB` (**`+4.88 dB`**).
  - 200-step Adam + `HybridAutopilot` texture training (novel-view PSNR): **S1** `19.24 → 25.98 dB` (**`+6.74 dB`**), **Avocado** `30.81 → 49.05 dB` (**`+18.24 dB`**), **0 NaN/Inf**.
- **Dense geometry & multi-view stress baseline (`v0.4.0` baseline, 0 NaN/Inf):**
  - `49,928` tris (`512×512`): **`69.18 ms/step`**, peak HBM `65.69 MB` allocated (`88 MB` reserved).
  - `199,712` tris (`512×512`): **`166.47 ms/step`**, peak HBM `78.36 MB` allocated (`116 MB` reserved).
  - Multi-view `256×256 × 16`: **`137.98 ms/step`** (`7.60 Mpx/s`, `104.49 MB` alloc); `512×512 × 8`: **`237.62 ms/step`** (`8.83 Mpx/s`, `186.03 MB` alloc).

### Verification
- Ascend 910C: **20/20** NPU tests PASS (`test_final_npu.py`, `test_mipmap_npu.py`, `test_trilinear_npu.py`, including **13/13** reference vectors and seam/negative-UV/degenerate stress tests with 0 NaN/Inf); **9/9** C++ CPU tests PASS; `test_torch_npu_e2e.py` PASS; `test_v02_npu_suite.py` PASS; `fused_render` parity (`0.0`, `7.45e-09`, `0.0`).

## v0.2.2 — 2026-12-09

### Fixed
- `python/ascend_diffrast/__init__.py`: move `from __future__ import annotations` to immediately after the module docstring. In v0.2.1 `__version__` was placed before the future import, so `import ascend_diffrast` raised `SyntaxError` after a successful build from the sdist.
- `pyproject.toml`: use `license = {text = "Apache-2.0"}` (PEP 621 table form) instead of the SPDX string + `license-files` fields that need setuptools>=77. Builds with the Ascend 910C default setuptools **65.5.0** under `--no-build-isolation` again.

### Verification
- Offline box: 6/6 C++ CPU tests PASS from the unpacked sdist; packaging check (`scripts/check_sdist_packaging.py`) PASS; sdist metadata accepted by setuptools 65.5.0 (Python 3.11) up to the CMake/CANN step.
- Ascend 910C (`Ascend910_9362`, CANN 9.0.0, torch 2.7.1, torch_npu 2.7.1.post4): ephemeral venv with setuptools **65.5.0**, `pip install --no-build-isolation --no-deps` from `ascend_diffrast-0.2.2.tar.gz` succeeded; `import ascend_diffrast` OK (`__version__ == 0.2.2`).
- Shipped NPU scripts from the installed package: `tests/test_torch_npu_e2e.py` status **PASS** (incl. `gradcheck_64` PASS); `tests/test_v02_npu_suite.py` status **PASS** (texture gradcheck wrap+clamp PASS). No skips.

## v0.2.1 — 2026-12-09

> **Broken sdist.** After install, `import ascend_diffrast` raises `SyntaxError` (`from __future__` not at file start). Metadata also fails on setuptools 65.5.0. Use **v0.2.2**.

### Fixed
- Source distribution (`python -m build --sdist`) now includes `CMakeLists.txt`, Ascend C / C++ kernel sources, `python/ascend_diffrast_ext.cpp`, `python/fused_pipeline.hpp`, tests, demos, assets and sanitized benchmark JSON via `MANIFEST.in`. Previously the sdist only shipped the pure-Python package files and could not be built from the archive alone.

### Verification
- 6/6 C++ CPU tests PASS from the unpacked sdist on an offline box (2026-12-09).
- Full install / NPU build on Ascend 910C from this sdist was **not** re-verified.

## v0.2.0 (2026-12)

Hardware for NPU JSON artifacts: Huawei Ascend 910C (`Ascend910_9362`), CANN 9.0.0,
torch 2.7.1, torch_npu 2.7.1.post4 (see `benchmarks/ascendc_step2_python_results.json` and the v0.2 result JSONs).

### Added
- `dr.texture(..., boundary_mode="wrap"|"clamp")` — `python/ascend_diffrast/texture.py`
- Zero-atomic texel-space tile binning — `texture_texel_binned_kernel.cpp` (`32×32`, `12 KB` UB/tile)
- Lock-free tile binning + UB-batched `rasterize_simd_binned` (`BIN_RAST_TRI_BATCH = 32`)
- Sparse silhouette antialias — `antialias_sparse_kernel.cpp`
- `RenderWorkspace` / `FusedRenderFunction` + NPUGraph capture path
- `rast_db`, AABB near-plane clip, multi-view `RenderWorkspace(B, ...)`
- Synthetic 8-view inverse texturing demo — `demos/inverse_texturing_demo.py`

### Measured (JSON-backed)
- Dispatch Wall: **0.8995 ms/step** vs **7.0808 ms/step** (**7.87×**); final losses `6.9695e-5` vs `2.6696e-5` (not identical) — `benchmarks/ascendc_v02_dispatch_results.json`
- Texel-binned bwd: on-chip Pass 4 **3.99 ms** vs atomic **27.43 ms** (**6.87×**); e2e **1.89×** (`512×512`), **3.58×** (`1024×1024`) — `benchmarks/v02_texel_binned_results.json` (transcribed from the measurement log of the v0.2 NPU run). Absolute e2e millisecond pairs and `dtex_diff` values were **not** present in the measurement log and are omitted.
- `dr.texture` NPU gradcheck PASS — `benchmarks/v02_npu_suite_results.json`
- Binned rasterize: `aiv_vec_ratio 77.3%` on the `rasterize_simd_binned` multi-tri / multi-res workload (`1k..200k`, `512..2048`); `id_mismatch = 0` — `benchmarks/v02_binned_rasterize_results.json`. (The separate v0.1 figure `73.4%` is for single-triangle `rasterize_simd` at `1024×1024` and must not be presented as an upgrade.) Absolute e2e millisecond pairs, `dtex_diff`, and CSR entry count `851,603` were not present in the measurement log and are omitted.
- Sparse AA: **280** edges, **106 µs** bwd median — `benchmarks/v02_sparse_antialias_results.json`
- Synthetic demo: **8512.7×** loss, **60.02 dB** PSNR — `benchmarks/v02_texturing_demo_results.json`
- CPU texel-binning parity `dtex_max_err = 0.00e+00` — `tests/test_texel_binned_bwd_cpu.cpp`

### Verification (offline box, 2026-12-09)
- 6/6 C++ CPU tests PASS
- Python `scripts/tests` (private tree): 40 passed, 4 skipped (PyTorch not installed on the test machine)

## v0.1.0 (2026-12)

- Initial public release: Ascend C SIMD `rasterize` / `interpolate` / silhouette `antialias` with analytical `dL/dpos` and `dL/dattr`, CPU FP64 oracle, and `pybind11` + `torch_npu` bindings.
