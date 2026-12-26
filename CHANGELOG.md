# Changelog

## 0.8.1 · 2026-12-26

- Breaking change for explicit v04 requests. Unsupported trilinear texture inputs now raise ValueError. Use auto for deterministic selection between v04 and v05. The default remains v03.
- Unified triangle ID handling across cached and uncached interpolation, tightened input validation, and verified upgrade from 0.8.0 on Ascend 910C.

## 0.8.0 · 2026-12-23

- Added a prebuilt CPython 3.11 wheel for Linux aarch64 on Ascend 910C A3 with CANN 9.0.0. See [release notes](RELEASE_NOTES.md) for the exact runtime and checksum.
- All 49 native tests passed on the installed wheel. The default backend remains v03.

## 0.7.1 · 2026-12-21

- The package version is `0.7.1`. The published `0.7.0` archive and its qualified native results are unchanged.
- `setup.py` reads the version from `pyproject.toml`, so the archive name, the distribution metadata and `ascend_diffrast.__version__` share one declared source. The packaging check still requires `__version__` to match that declaration.
- All 15 installation and regression scenarios passed on Ascend 910C. See [release notes](RELEASE_NOTES.md). No kernel, public signature, default backend or numerical tolerance changed.

### diagnostics (V071-03)

- New command `ascend-diffrast doctor` with a text and a JSON report (`schema ascend-diffrast.doctor/1`). It checks the Python version and architecture, `torch` and `torch_npu` and their versions, `ASCEND_HOME_PATH` and `ascendc.cmake`, `npu-smi`, the extension file, the extension load including the original error, the import origin, `RUNPATH` and `DT_NEEDED`, the `_GLIBCXX_USE_CXX11_ABI` match, the device count and name, and the package version against the metadata. Exit codes: `0` all good, `1` missing runtime, `2` ABI mismatch, `3` missing library, `4` device unavailable, `5` `self_test` failed, `64` invalid arguments. Every failing check carries a remediation.
- The doctor runs without `torch`, `torch_npu` or the compiled extension, because it lives in the separate standard-library-only package `ascend_diffrast_doctor` and probes the framework stack in a subprocess. The default run is passive and never initialises the NPU; `--device-test` and `--self-test` are the only active steps and must be requested explicitly. `--timeout` bounds every subprocess probe.
- New public function `dr.self_test()` renders a fixed 64x64 two-triangle scene with the native kernels and compares forward and backward against a float64 CPU reference, plus an independent finite-difference check of the position gradient. Tolerances follow the qualified candidate: forward `L∞ <= 1e-5`, backward relative `<= 1e-4` and absolute `<= 1e-6` near zero.
- `scripts/check_clean_install.py` now also verifies the installed doctor package, its file hashes and the `ascend-diffrast` console script. `scripts/check_sdist_packaging.py` requires the new sources.
- The public API gains exactly one symbol, `self_test`, and one module, `ascend_diffrast.selftest`. No existing signature, default backend, numerical tolerance or kernel changed.

### clean installation (V071-02)

- `setup.py` bounds the influence of third-party `egg_info.writers` plugins: a foreign writer that fails to import is skipped with a warning instead of aborting the build, a foreign writer that imports still runs, and writers shipped by setuptools are untouched. The behaviour is selected with `ASCEND_DIFFRAST_EGG_INFO_WRITERS` (`tolerate` default, `ignore`, `error`).
- `setup.py` reports a missing preinstalled `torch`, `torch_npu` or `pybind11` before CMake runs, and logs the build environment.
- The reviewed source archive is built with `ASCEND_DIFFRAST_EGG_INFO_WRITERS=ignore`, so it never depends on host plugins, and an existing archive is never overwritten silently.
- License metadata is verified in one place: table form `license = {text = "Apache-2.0"}`, one matching classifier, the Apache-2.0 `LICENSE`, `NOTICE` and a consistent `PKG-INFO`.
- Installation documentation states the preinstalled build profile, why build isolation is not used, and what a packaging-only install can and cannot do.
- Packaging checks are stricter: `scripts/check_sdist_packaging.py` parses the `PKG-INFO` headers instead of matching substrings, verifies the guard structurally, and builds with `--no-isolation` when no archive is passed. `scripts/package_diffrast.py` requires `--out`, refuses to replace any of its three outputs without `--force` and replaces each output atomically.
- No public API, default backend, numerical tolerance or kernel changed.

## 0.7.0

- Added GGX direct lighting, split-sum image-based lighting and the detached adjoint atlas initializer.
- Changed v05 boundary indexing and single-tile wrap halos. Complementary weights now use distance to the adjacent centre on bounded NPOT inputs. The earlier native texture-gradient failure is retained as a strict regression.
- Isolated v05 forward workspaces, protected sparse upstream gradients and rejected unsafe buffer shapes, unsupported fused batches and ambiguous backend selections.
- Python 3.11 or newer is required. Rebuild the native extension. The default sampling backend remains v03.
- Added synthetic reference vectors, a native test inventory, an explicit source allowlist and an isolated packaging check. Experimental material reconstruction is excluded.

Earlier measurements below describe historical workloads and builds only.

## v0.6.0 — 2026-12-15

- Multi-view PBR baking adds adjoint initialization, pull-push padding, Laplacian textures and VectorAdam for normals. See [the example](examples/pbr_bake_v06.py).
- The v05 trilinear backend supports FP16/BF16 storage and optional UV gradients. SparseAA adds in-place delta updates.
- The baker scales the adjoint learning rate by 0.15, divides it across pyramid levels and uses cosine decay. Best-state selection includes step zero and minimizes the configured objective. Novel-view PSNR can still decrease.
- The Ascend 910C preflight passed 39/39 before the optimizer fix. The updated schedule and weighted training MSE benchmark have only been checked offline.

## v0.5.0 — 2026-12-15

Hardware for all NPU measurements: Huawei Ascend 910C (`Ascend910_9362`), CANN 9.0.0, PyTorch 2.7.1, `torch_npu 2.7.1.post4`. Sources: internal V05 research records (STEP1–STEP4) in the development repository, not shipped in the sdist.

### Added
- **General `C`-channel textures and feature maps (`[C, H, W]` SoA):** area-weighted mipmap build and pullback (`mipmap_area_kernel.cpp`, `mipmap_area_backward_kernel.cpp`) and new trilinear forward/backward kernels (`trilinear_v05_kernel.cpp`, `trilinear_v05_backward_kernel.cpp`, host planner `trilinear_v05_plan.h`) for any `C >= 1`, verified for `C ∈ {1, 3, 4, 8, 16}`. Swizzled `33×33` tiles are padded to 512 B per tile (`C=3` layout identical to `v0.4.0`); the planner checks the AI Core UB budget up front (`224 KiB` safe limit) and fails closed with `TRILINEAR_V05_UB_BUDGET_EXCEEDED`.
- **Multi-pass chunked binning:** removes the `v0.4.0` `kMaxBinnedTiles = 8192` limit by splitting fine tiles into passes of `<= 8192` tiles with fully static shapes (`NPUGraph` compatible), `0` GM atomics and guarded 31-bit indexing. Large atlases such as `4096×4608` (`24,572` fine tiles, `3` passes) now run natively.
- **`dr.interpolate` backward for `numTris > 32` (`interpolate_v05_kernel.cpp`, `interpolate_v05_plan.h`):** Triangle-Group CSR reduction (groups of 32 triangles, multi-pass group binning, deterministic atomic-free `dAttr` accumulation in UB); the single-kernel fast path for `<= 32` triangles is kept.
- **`backend="v05"`** for `trilinear_texture` / `interpolate_trilinear` with `plan_cache` and `frozen_geometry` support (`create_trilinear_v05_plan_cache`). The `v05` path is selected automatically for `C != 3` textures and when a `v04` request would exceed `8192` fine tiles; the global default remains `"v03"`.
- Tests: `tests/test_v05_step1_plan.cpp` (host planners), `tests/test_v05_offline.py`, `tests/test_v05_npu.py`.

### Changed
- `v05` backward kernels: 1D UB batching of `grad_out` in 256-pixel batches (instead of scalar GM reads), early skip of batches without coverage, and a channel-outer loop in `trilinear_v05_bwd_fine_kernel`; `l0`/`l1`/`t` hoisted out of the channel loop in `trilinear_v05_fwd_coarse_combine_kernel`. `bwd_coarse_combine` dropped from `65.09 ms` to `34.55 ms` (**`1.88×`**) and the `v05` backward got **`1.26–1.28×`** faster (**`1.16–1.18×`** total) across `C = 3…16` (`512² × 8`, coherent UV, median of 3 runs).

### Fixed
- CANN 9.0.0 build: `ccec` host-lambda issue and the `torch_npu` graph-capture check.
- `int32` tensor pointers in `py_interpolate_bwd` / `py_trilinear_v05_forward` / `py_trilinear_v05_backward`; contiguous `DataCopyPad` instead of scalar `SetValue` on `d_rast_uv`; `tri_attr` indexed as `[3, C]` consistently with the forward kernel.
- `TrilinearV05PlanCache` validity is accessed through `is_valid()` / `mark_valid()` (enforced by `tests/check_mipmap_source.py`).

### Measured on Ascend 910C (live, `0 NaN/Inf`)
- **Native `4096×4608` atlas (`ROBOT-AB-02`, `70,596` triangles, `6 × 512×512`, `frozen_geometry=True`, 60 Adam steps):** **`485.9 ms/step`**, **`48.31 dB` PSNR** (vs. `46.15 dB` on the `2048×2304` atlas in `v0.4.0`).
- **`C = 8` PBR smoke test** (albedo + normal + roughness + metallic, `2048×2304` atlas, 20 Adam steps): **`469.5 ms/step`**, loss `0.024196 → 0.002071`.
- **`dr.interpolate` fwd + bwd on `70,596` triangles (`ROBOT-AB-01`, `1 × 512×512`):** `3.972 ms` forward + `9.744 ms` backward (`13.708 ms/step`).

### Verification
- Ascend 910C: `tests/test_v05_npu.py` **3/3** PASS (adjoint identity for `C ∈ {1, 3, 4, 8, 16}`, `4096×4608` multi-pass atlas, `d_u, d_v` within `1e-4` of the FP64 reference for 33 / 257 / 70,596 triangles) and strict preflight `tests/wave5_npu_preflight.py` **37/37** PASS (`0` skipped; `v0.3.0` + `v0.4.0` + `v0.5.0`).
- Offline: `test_v05_step1_plan` (`V05_STEP1_PLAN_TESTS_OK`), `v0.4.0` offline suites, and the sdist smoke workflow on Python 3.11 / 3.12.

## v0.4.0 — 2026-12-15

Hardware for all NPU measurements: Huawei Ascend 910C (`Ascend910_9362`, 32 AI Vector Cores), CANN 9.0.0, PyTorch 2.7.1, `torch_npu 2.7.1.post4`.

### Added
- **Shared Postman CSR + Payload Packing (`trilinear_v04_postman_kernel.cpp`, `trilinear_v04_plan.h`):** single tile-centric `32×32` CSR sort shared between Forward & Backward (`bin_entries, csr_u, csr_v, csr_lod` written via 4-stream 32B write-combining bursts, `kMaxFineTilesPerPass = 1024`), eliminating duplicate sorting and 4B GM scatter.
- **Tile-Swizzled `33×33` Layout + Split-Tile Parallelism + `80 KB` Mode B:**
  - `pack_swizzled_fine_levels_kernel`: prepacks fine mip levels into `[tile_id, 3, 33, 33]` (`13.0 KiB`, 512B-aligned) with 1-texel right/bottom/corner halo for single-`DataCopy` loads.
  - Raised default Mode B UB-resident budget (`kDefaultCoarseBudgetBytes = 81920`) so `64×64` down to `1×1` (`65,568 B` on `512×512`) stays UB-resident without GM scatter.
  - Deterministic split-tile `FineTaskMeta` parallelism on fine levels with `< 32` tiles (`128×128` → 32 tasks) + atomic-free reduction and neighbor halo fold in `unpack_and_fold_halo_kernel`.
- **Temporal Plan Reuse (`create_trilinear_plan_cache`, `frozen_geometry=True`):** static `TrilinearV04PlanCache` workspace handle (`NPUGraph` / `dr.hybrid_autopilot` compatible) that skips Postman sorting completely when geometry is static.
- **Explicit Backend & Hardening (Wave 5 & 5.1):**
  - `interpolate_trilinear(..., backend="v03"|"v04", plan_cache=..., frozen_geometry=..., coarse_budget_bytes=...)` selects the same explicit backend contract as `trilinear_texture`; the global default remains `"v03"`.
  - Live-NPU regression suite `tests/test_trilinear_v04_wave51_npu.py`, strict preflight `tests/wave5_npu_preflight.py`, Wave 5 A/B runner (`benchmarks/wave5_ab.py`, `benchmarks/wave5_archive.py`), and the asset fetcher `scripts/fetch_wave5_assets.py`, which lives in the development repository and is not part of this source archive.
- **Adoption & Packaging:**
  - `nvdiffrast -> ascend-diffrast` migration guides (`docs/MIGRATION_NVDIFFRAST.md`, `docs/MIGRATION_NVDIFFRAST_zh.md`).
  - Self-contained examples: `examples/multiview_texture_v04.py` (`v0.4.0` + `frozen_geometry` + `plan_cache`) and `examples/deform_sparse_aa.py` (`SparseAA`).
  - Improved `setup.py` / `pyproject.toml` (`v0.4.0`, `ASCEND_HOME_PATH` auto-detection, `MAX_JOBS`) and offline CI smoke workflow (`.github/workflows/ci-sdist.yml`).

### Fixed
- `PlanCacheGraphLease` gives one `TrilinearV04PlanCache` exclusively to one `NPUGraph`; eager use, invalidation, or a second graph fails closed while the graph owns the workspace until `lease.reset()`/`step.release()`.
- Graph replay validates a frozen identity/version snapshot of every captured geometry tensor before `graph.replay()`; UV, barycentric/raster, LOD/`uv_da`, or `tri_id` updates after capture raise `TRILINEAR_V04_GRAPH_GEOMETRY_CHANGED` while texture updates remain allowed.
- `TrilinearV04PlanCache` reuses Postman CSR only when UV, LOD/`uv_da`, and `tri_id` are the same versioned tensors, synchronizes cross-stream non-capture reuse (and Python-derived `tri_id`/barycentric UV caches), and always repacks the current mipmap pyramid on backward.
- `_FusedTexture.backward()` pins the reference backend to `v03`; `NPUGraph` capture reuses the pre-filled workspace via `torch.npu.is_current_stream_capturing()`; `hybrid_autopilot` uses `reset(restore_params=False)` after capture so geometry `_version` is preserved.
- Wave 5 benchmark workers run in isolated process groups with bounded execution and atomic preservation of partial/failed results.

### Changed
- `trilinear_v04_backward`: locked default `use_pregather_go=False` after live Ascend 910C A/B testing showed `use_pregather_go=False` outperforms pre-gathering `grad_out` by `8.66 ms` (`UNIFORM_RANDOM_UV`) and `29.45 ms` (`COHERENT_MULTIVIEW_UV`) on `512²×8`.
- `trilinear_v04_fwd_coarse_combine` & `trilinear_v04_bwd_coarse_combine`: interleaved `[max_entries, 4]` CSR slots and skipped unnecessary `u/v/go` `DataCopyPad` loads on 256-pixel batches with no coarse-level hits.

### Measured on Ascend 910C (Wave 4 & Wave 5.1 live, median of 3 runs, `0 NaN/Inf`)
- **`UNIFORM_RANDOM_UV` (`512² × 8`):** `v0.3.0` **`705.14 ms`** (`630.93 ms` Bwd) → `v0.4.0` **`115.20 ms`** (`69.85 ms` Bwd, **`6.12×`** total / **`9.03×`** Bwd) → `v0.4.0 + frozen` **`99.54 ms`** (**`7.08×`**, **`21.07 Mpx/s`**).
- **`COHERENT_MULTIVIEW_UV` (`512² × 8`, `lod=1.25`):** `v0.3.0` **`364.76 ms`** (`291.40 ms` Bwd) → `v0.4.0` **`138.67 ms`** (`81.19 ms` Bwd, **`2.63×`**) → `v0.4.0 + frozen` **`111.29 ms`** (**`3.28×`**, **`18.84 Mpx/s`**).
- **`256² × 16`:** `UNIFORM_RANDOM_UV` `318.41 → 60.50 / 52.67 ms` (**`6.05×`**); `COHERENT_MULTIVIEW_UV` `170.06 → 72.22 / 56.57 ms` (**`3.01×`**).
- **`512² × 1`:** `UNIFORM_RANDOM_UV` `91.74 → 21.41 / 17.48 ms` (**`5.25×`**); `COHERENT_MULTIVIEW_UV` `52.67 → 21.42 / 17.49 ms` (**`3.01×`**).
- **Wave 5.1 `S0–S5`:** all 6 scenes PASS (`S1` **`2.06×`**, `S3` **`1.92×`**, `S4` 49,928 tris **`2.71×`**, `S5` dynamic **`1.37×`**); `ROBOT-AB-02` (`2048×2304` atlas, `6 × 512×512`) **`131.018 ms/step`**, **`46.15 dB` PSNR**, `0 NaN/Inf`.

### Verification
- Ascend 910C clean build + strict preflight (`tests/wave5_npu_preflight.py`): **34/34** NPU tests PASS (`4.341 s`, `skipped = 0`), including **39/39** golden FP64 vector checks (`81920 B` / `0 B` / `128 B`), `v0.4.0` vs. `v0.3.0` parity, `TemporalPlanReuse`, `HybridAutopilot` (`NPUGraph`, `0 NaN/Inf`), Wave 5.1 lease/replay tests, and **16/16** `v0.3.0` regression tests.
- Offline Python & host C++ tests: **19/19** Python tests (`1.041 s`) and `test_trilinear_v04_plan` (`TRILINEAR_V04_PLAN_TESTS_OK`) PASS.
- NVIDIA CUDA `nvdiffrast` direct comparison measurements are not yet populated (`cuda_nvdiffrast_ms: null` in the internal comparison record of the development repository, not shipped in the sdist).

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
