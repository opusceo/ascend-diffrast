# Changelog

All notable changes to `ascend-diffrast` are documented here.
Quantitative claims cite a file in this package.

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
