# Changelog

All notable changes to `ascend-diffrast` are documented here.
Quantitative claims cite a file in this package or the verified Ascend 910C experiment logs.

## v0.6.0 — 2026-12-15

- Multi-view PBR baking adds adjoint initialization, pull-push padding, Laplacian textures and VectorAdam for normals. See [the example](examples/pbr_bake_v06.py).
- The v05 trilinear backend supports FP16/BF16 storage and optional UV gradients. SparseAA adds in-place delta updates.
- The baker scales the adjoint learning rate by 0.15, divides it across pyramid levels and uses cosine decay. Best-state selection includes step zero and minimizes the configured objective. Novel-view PSNR can still decrease.
- The Ascend 910C preflight passed 39/39 before the optimizer fix. The updated schedule and weighted training MSE benchmark have only been checked offline.

## v0.5.0 — 2026-12-15

Hardware for all NPU measurements: Huawei Ascend 910C (`Ascend910_9362`), CANN 9.0.0, PyTorch 2.7.1, `torch_npu 2.7.1.post4`.

### Added
- **General `C`-channel textures and feature maps (`[C, H, W]` SoA):** area-weighted mipmap build and gradient pullback generalized from `C = 3` to any `C >= 1` (`mipmap_area_kernel.cpp`, `mipmap_area_backward_kernel.cpp`), plus new trilinear forward/backward kernels (`trilinear_v05_kernel.cpp`, `trilinear_v05_backward_kernel.cpp`) and host planner (`trilinear_v05_plan.h`). Swizzled `33×33` tiles are padded to 512 B per tile (`C = 3` layout identical to `v0.4.0`); the planner computes the UB budget up front (`224 KiB` safe limit) and fails closed with `TRILINEAR_V05_UB_BUDGET_EXCEEDED`.
- **Multi-pass chunked binning:** removes the `kMaxBinnedTiles = 8192` limit by binning fine tiles in passes of `<= 8192` tiles with fully static shapes (`NPUGraph` compatible), zero GM atomics and guarded 31-bit indexing; `4096×4608` atlases (`>= 3` passes) run natively.
- **`dr.interpolate` backward for `numTris > 32` (`interpolate_v05_kernel.cpp`, `interpolate_v05_plan.h`):** Triangle-Group CSR reduction (groups of 32 triangles, multi-pass group binning, deterministic atomic-free `dAttr` accumulation in UB). The `<= 32` fast path is kept.
- **`backend="v05"`** for `trilinear_texture` / `interpolate_trilinear`, reusing `create_trilinear_plan_cache` / `frozen_geometry`. `v05` is selected automatically for `C != 3` textures and when a `v04` request would exceed `8192` fine tiles; the global default remains `"v03"`.
- Tests: `tests/test_v05_plan.cpp` (host planners, FP64 reference for the interpolate backward), `tests/test_v05_offline.py` (API and dispatch), `tests/test_v05_npu.py` (live NPU).

### Changed
- `v05` backward kernels read `grad_out` through 1D UB batches of 256 pixels, skip batches without coverage, and use a channel-outer loop in the fine pass; the forward coarse-combine pass hoists per-pixel level weights out of the channel loop.

### Fixed
- Build fixes for CANN 9.0.0 (`ccec` host lambdas, `torch_npu` graph-capture detection).
- `int32` tensor pointers in the interpolate/`v05` bindings, contiguous `DataCopyPad` writes for `d_rast` UV gradients, and `[3, C]` attribute indexing consistent with the forward kernel.
- `TrilinearV05PlanCache` validity is accessed only through `is_valid()` / `mark_valid()` (enforced by `tests/check_mipmap_source.py`).

### Measured on Ascend 910C (live, median of 3 runs, `0 NaN/Inf`)
- `v05` trilinear texturing, `512² × 8` views, coherent UV, `frozen_geometry=True`, forward + backward: `C = 1` **`78.93 ms`** (**`26.57 Mpx/s`**), `C = 4` `238.41 ms`, `C = 8` `444.21 ms`, `C = 16` `862.32 ms`.

### Verification
- Ascend 910C: `tests/test_v05_npu.py` **3/3** PASS and strict preflight `tests/npu_preflight.py` **37/37** PASS (`0` skipped; `v0.3.0` + `v0.4.0` + `v0.5.0` suites).
- Offline: `test_v05_plan`, `v0.4.0` offline suites and the sdist smoke workflow on Python 3.11 / 3.12.

## v0.4.0 — 2026-12-15

Hardware for all NPU measurements: Huawei Ascend 910C (`Ascend910_9362`, 32 AI Vector Cores), CANN 9.0.0, PyTorch 2.7.1, `torch_npu 2.7.1.post4`.

### Added
- **Shared Postman CSR + Payload Packing (`trilinear_v04_postman_kernel.cpp`, `trilinear_v04_plan.h`):** single tile-centric `32×32` CSR sort shared between Forward & Backward (`bin_entries, csr_u, csr_v, csr_lod` written via 4-stream 32B write-combining bursts, `kMaxFineTilesPerPass = 1024`), eliminating duplicate sorting and 4B GM scatter.
- **Tile-Swizzled `33×33` Layout + Split-Tile Parallelism + `80 KB` Mode B:**
  - `pack_swizzled_fine_levels_kernel`: prepacks fine mip levels into `[tile_id, 3, 33, 33]` (`13.0 KiB`, 512B-aligned) with 1-texel right/bottom/corner halo for single-`DataCopy` loads.
  - Raised default Mode B UB-resident budget (`kDefaultCoarseBudgetBytes = 81920`) so `64×64` down to `1×1` (`65,568 B` on `512×512`) stays UB-resident without GM scatter.
  - Deterministic split-tile `FineTaskMeta` parallelism on fine levels with `< 32` tiles (`128×128` → 32 tasks) + atomic-free reduction and neighbor halo fold in `unpack_and_fold_halo_kernel`.
- **Temporal Plan Reuse (`create_trilinear_plan_cache`, `frozen_geometry=True`):** static `TrilinearV04PlanCache` workspace handle (`NPUGraph` / `dr.hybrid_autopilot` compatible) that skips Postman sorting completely when geometry is static.
- **Explicit backend selection:** `interpolate_trilinear(..., backend="v03"|"v04", plan_cache=..., frozen_geometry=..., coarse_budget_bytes=...)` follows the same explicit backend contract as `trilinear_texture`; the global default remains `"v03"`.
- **Testing & benchmarking:** live-NPU regression suites (`tests/test_trilinear_v04_npu.py`, `tests/test_trilinear_v04_graph_npu.py`), strict preflight (`tests/npu_preflight.py`), offline Python and host C++ tests, and a reproducible A/B runner (`benchmarks/ab_bench.py`, `benchmarks/bench_archive.py`, `benchmarks/bench_process.py`).
- **Adoption & packaging:**
  - `nvdiffrast -> ascend-diffrast` API migration guides (`docs/MIGRATION_NVDIFFRAST.md`, `docs/MIGRATION_NVDIFFRAST_zh.md`).
  - Self-contained examples: `examples/multiview_texture_v04.py` (`v0.4.0` + `frozen_geometry` + `plan_cache`) and `examples/deform_sparse_aa.py` (`SparseAA`).
  - Improved `setup.py` / `pyproject.toml` (`ASCEND_HOME_PATH` auto-detection, `MAX_JOBS`) and an offline CI workflow (`.github/workflows/ci.yml`: sdist packaging check, offline Python tests, host C++ planner tests).

### Fixed
- `PlanCacheGraphLease` gives one `TrilinearV04PlanCache` exclusively to one `NPUGraph`; eager use, invalidation, or a second graph fails closed while the graph owns the workspace until `lease.reset()`/`step.release()`.
- Graph replay validates a frozen identity/version snapshot of every captured geometry tensor before `graph.replay()`; UV, barycentric/raster, LOD/`uv_da`, or `tri_id` updates after capture raise `TRILINEAR_V04_GRAPH_GEOMETRY_CHANGED` while texture updates remain allowed.
- `TrilinearV04PlanCache` reuses Postman CSR only when UV, LOD/`uv_da`, and `tri_id` are the same versioned tensors, synchronizes cross-stream non-capture reuse (and Python-derived `tri_id`/barycentric UV caches), and always repacks the current mipmap pyramid on backward.
- `_FusedTexture.backward()` pins the reference backend to `v03`; `NPUGraph` capture reuses the pre-filled workspace via `torch.npu.is_current_stream_capturing()`; `hybrid_autopilot` uses `reset(restore_params=False)` after capture so geometry `_version` is preserved.
- A/B benchmark workers run in isolated process groups with bounded execution and atomic preservation of partial/failed results.

### Changed
- `trilinear_v04_backward`: locked default `use_pregather_go=False` after live Ascend 910C A/B testing showed `use_pregather_go=False` outperforms pre-gathering `grad_out` by `8.66 ms` (`UNIFORM_RANDOM_UV`) and `29.45 ms` (`COHERENT_MULTIVIEW_UV`) on `512²×8`.
- `trilinear_v04_fwd_coarse_combine` & `trilinear_v04_bwd_coarse_combine`: interleaved `[max_entries, 4]` CSR slots and skipped unnecessary `u/v/go` `DataCopyPad` loads on 256-pixel batches with no coarse-level hits.

### Measured on Ascend 910C (median of 3 runs, `0 NaN/Inf`)
Speedups are quoted as `v0.4.0` (`v0.4.0` with `frozen_geometry=True`) vs. `v0.3.0`.
- **`UNIFORM_RANDOM_UV` (`512² × 8`):** `705.14 ms` → `115.20 ms` (`99.54 ms` frozen): **`6.12×`** (**`7.08×`** frozen); backward alone `630.93 → 69.85 ms` (**`9.03×`**); `21.07 Mpx/s` frozen.
- **`COHERENT_MULTIVIEW_UV` (`512² × 8`, `lod=1.25`):** `364.76 ms` → `138.67 ms` (`111.29 ms` frozen): **`2.63×`** (**`3.28×`** frozen); `18.84 Mpx/s` frozen.
- **`256² × 16`:** `UNIFORM_RANDOM_UV` `318.41 → 60.50 / 52.67 ms` (**`5.26×`**, `6.05×` frozen); `COHERENT_MULTIVIEW_UV` `170.06 → 72.22 / 56.57 ms` (**`2.35×`**, `3.01×` frozen).
- **`512² × 1`:** `UNIFORM_RANDOM_UV` `91.74 → 21.41 / 17.48 ms` (**`4.28×`**, `5.25×` frozen); `COHERENT_MULTIVIEW_UV` `52.67 → 21.42 / 17.49 ms` (**`2.46×`**, `3.01×` frozen).
- **End-to-end scenes `S0–S5`:** `S0` `64×64` anchor **`0.92×`** (about 8% slower than `v0.3.0`), `S1` `1.79×` (`2.06×` frozen), `S2` `1.22×` (`1.22×` frozen), `S3` `1.57×` (`1.92×` frozen), `S4` 49,928 tris `2.24×` (`2.71×` frozen), `S5` dynamic geometry `1.37×`.
- **Memory:** `v0.4.0` allocates about `1.7×` the workspace HBM of `v0.3.0` (`~414 MB` vs. `~243 MB` on `512²×8`).

### Verification
- Ascend 910C clean build + strict preflight (`tests/npu_preflight.py`): **34/34** NPU tests PASS (`skipped = 0`), including **39/39** golden FP64 vector checks (`81920 B` / `0 B` / `128 B`), `v0.4.0` vs. `v0.3.0` parity, temporal plan reuse, `HybridAutopilot` (`NPUGraph`, `0 NaN/Inf`), graph-lease/replay tests, and **16/16** `v0.3.0` regression tests. Both new examples ran with `0 NaN/Inf`.
- Offline Python tests and host C++ planner tests (`test_trilinear_v04_plan`, `test_trilinear_v04_cache_state`) PASS.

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
