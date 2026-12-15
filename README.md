# ascend-diffrast

![ascend-diffrast 3D opt_pos demo](assets/opt_pos_demo.gif)

**[English](#english) | [中文](#中文)** · [`README_zh.md`](README_zh.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`nvdiffrast` Migration (EN)](docs/MIGRATION_NVDIFFRAST.md) · [迁移指南 (ZH)](docs/MIGRATION_NVDIFFRAST_zh.md)

**Latest release: `v0.4.0`** — Shared Postman CSR + `33×33` tile-swizzled texture layout + `80 KB` UB-resident coarse levels, with optional plan reuse (`plan_cache` / `frozen_geometry`), verified live on **Huawei Ascend 910C (CANN 9.0.0)**: **`6.12×`** faster (`7.08×` with `frozen_geometry`) than `v0.3.0` on `512²×8` random-UV trilinear texturing, **34/34 NPU tests PASS**, **0 NaN/Inf**.

---

## English

`ascend-diffrast` is an open-source, clean-room differentiable 3D triangle rasterizer and mipmapped texture engine written from scratch in native **Ascend C** (AI Vector SIMD) for **Huawei Ascend NPU** (Ascend 910C / CANN 9.0.0) with zero Python in the hot path (contains no code derived from NVIDIA `nvdiffrast`).

### What's New in v0.4.0 (Measured on Huawei Ascend 910C)

Hardware: Huawei Ascend 910C (`Ascend910_9362`, 32 AI Vector Cores), CANN 9.0.0, PyTorch 2.7.1, `torch_npu 2.7.1.post4`, FP32, median of 3 runs.

- **Pillar 1 — Shared Postman CSR + Payload Packing (`trilinear_v04_postman_kernel.cpp`):** Single tile-centric `32×32` CSR sort shared across Forward & Backward (`32B` write-combining bursts packing `bin_entries, csr_u, csr_v, csr_lod`, `kMaxFineTilesPerPass = 1024`), plus **`80 KB` UB-resident Mode B** (`81,920 B` default, keeping `64×64` down to `1×1` inside AI Core UB) and split-tile parallelism for fine levels with `< 32` tiles.
- **Pillar 2 — `33×33` Tile-Swizzled Layout + Atomic-Free Halo Fold:** Packs fine levels into `[tile_id, 3, 33, 33]` (`13.0 KiB` / 512B-aligned) for single-DMA `DataCopy` loads and deterministic split-tile + neighbor halo reduction (`0.084 ms` on `512²×8`).
- **Pillar 3 — Temporal Plan Reuse (`create_trilinear_plan_cache`, `frozen_geometry=True`):** Static workspace handle compatible with `NPUGraph` / `dr.hybrid_autopilot` that skips Postman sorting completely (`0.000 ms`) when geometry/cameras are static.
- **Explicit backend selection & safe plan reuse:** `trilinear_texture` and `interpolate_trilinear` accept `backend="v03"|"v04"`, `plan_cache`, `frozen_geometry` and `coarse_budget_bytes`; the global default stays `"v03"` for backward compatibility. Versioned geometry keys invalidate a stale CSR when UV, LOD/`uv_da` or `tri_id` change, cross-stream reuse is host-synchronized, and a captured `NPUGraph` exclusively owns its `plan_cache` through `plan_cache.claim_for_graph(graph)` (or `hybrid_autopilot(..., plan_cache=cache)`) until `step.release()` / `lease.reset()`.

#### Trilinear Texturing: `v0.3.0` vs. `v0.4.0` on Ascend 910C (Median of 3 Runs, `512×512` Shared Texture, Forward + Backward)

| Workload | Batch (`H×W×V`) | Backend | Fwd (ms) | Bwd (ms) | Total (ms) | Speedup vs. `v0.3.0` | Throughput |
|---|---|---|---:|---:|---:|---:|---:|
| `UNIFORM_RANDOM_UV` | `256² × 16` | `v0.3.0` / `v0.4.0` / `v0.4.0+frozen` | `37.51` / `22.97` / **`13.91`** | `280.90` / **`37.54`** / `38.77` | `318.41` / `60.50` / **`52.67`** | **`5.26×`** / **`6.05×`** (`7.48×` Bwd) | **`19.91 Mpx/s`** |
| `UNIFORM_RANDOM_UV` | `512² × 8` | `v0.3.0` / `v0.4.0` / `v0.4.0+frozen` | `74.20` / `45.36` / **`27.67`** | `630.93` / **`69.85`** / `71.87` | `705.14` / `115.20` / **`99.54`** | **`6.12×`** / **`7.08×`** (**`9.03×`** Bwd) | **`21.07 Mpx/s`** |
| `UNIFORM_RANDOM_UV` | `512² × 1` | `v0.3.0` / `v0.4.0` / `v0.4.0+frozen` | `10.99` / `8.93` / **`6.50`** | `80.75` / `12.48` / **`10.98`** | `91.74` / `21.41` / **`17.48`** | **`4.28×`** / **`5.25×`** | **`14.99 Mpx/s`** |
| `COHERENT_MULTIVIEW_UV` (`lod=1.25`) | `256² × 16` | `v0.3.0` / `v0.4.0` / `v0.4.0+frozen` | `35.92` / `29.27` / **`16.51`** | `134.14` / `42.96` / **`40.06`** | `170.06` / `72.22` / **`56.57`** | **`2.35×`** / **`3.01×`** | **`18.54 Mpx/s`** |
| `COHERENT_MULTIVIEW_UV` (`lod=1.25`) | `512² × 8` | `v0.3.0` / `v0.4.0` / `v0.4.0+frozen` | `73.36` / `57.48` / **`32.35`** | `291.40` / `81.19` / **`78.93`** | `364.76` / `138.67` / **`111.29`** | **`2.63×`** / **`3.28×`** | **`18.84 Mpx/s`** |
| `COHERENT_MULTIVIEW_UV` (`lod=1.25`) | `512² × 1` | `v0.3.0` / `v0.4.0` / `v0.4.0+frozen` | `11.82` / `9.88` / **`6.52`** | `40.85` / `11.54` / **`10.97`** | `52.67` / `21.42` / **`17.49`** | **`2.46×`** / **`3.01×`** | **`14.99 Mpx/s`** |

Speedups are quoted as `v0.4.0` / `v0.4.0` with `frozen_geometry=True`. Headline: `UNIFORM_RANDOM_UV` `512²×8` **`6.12×`** (`7.08×` frozen), `COHERENT_MULTIVIEW_UV` `512²×8` **`2.63×`** (`3.28×` frozen).

#### End-to-End Scenes `S0–S5` (Ascend 910C, Median of 3 Runs, 0 NaN/Inf)

| Scene | Configuration | `v0.3.0` (ms) | `v0.4.0` (ms) | `v0.4.0` + frozen (ms) | Speedup `v0.4.0` / frozen |
|---|---|---:|---:|---:|---:|
| `S0` | `64×64` POT anchor (`interpolate_trilinear` + AA) | `5.755` | `6.287` | `6.259` | `0.92×` / `0.92×` (slightly slower) |
| `S1` | `512×512` oblique plane, UV seam, mixed LOD | `40.279` | `22.563` | **`19.580`** | `1.79×` / **`2.06×`** |
| `S2` | `128×128`, NPOT `127×193` texture, `WRAP` + `CLAMP` | `14.105` | `11.602` | **`11.563`** | `1.22×` / **`1.22×`** |
| `S3` | `256²×4` coherent views, NPOT `257×319` texture, `2,048` tris | `25.727` | `16.356` | **`13.398`** | `1.57×` / **`1.92×`** |
| `S4` | `512×512` dense mesh, `49,928` tris, `256²` texture | `36.410` | `16.283` | **`13.445`** | `2.24×` / **`2.71×`** |
| `S5` | `128×128` dynamic geometry/UV, `2,048` tris | `7.516` | **`5.468`** | n/a | **`1.37×`** |

- On the tiny `S0` (`64×64`) scene `v0.4.0` is about 8% slower than `v0.3.0` because fixed CSR setup cost dominates; for very small renders keep the default `backend="v03"`.
- `v0.4.0` uses roughly `1.7×` the workspace HBM of `v0.3.0` (about `414 MB` vs. `243 MB` allocated on `512²×8`) for its static CSR and swizzled buffers.
- **34/34** live NPU tests **PASS** (strict preflight, `0` skipped), covering **39/39** golden FP64 vector checks (`81920 B` Mode B, `0 B` Mode A, `128 B` mixed), `v0.4.0` vs. `v0.3.0` seam/POT/NPOT/WRAP/CLAMP parity, `HybridAutopilot` (`NPUGraph`, 0 NaN/Inf), graph-lease ownership checks, and **16/16** `v0.3.0` regression tests.

---

Version **`v0.3.0`** introduces native **area-weighted NPOT mipmap pyramids & trilinear filtering** (`dr.trilinear_texture`, `dr.interpolate_trilinear`), **`dr.hybrid_autopilot`** (`NPUGraph` forward+loss+backward with eager Adam, **`7.00×`** speedup at **`0.0`** error), C++ device-table caching + 1D UB batching (up to **`22.71×`** faster pyramid build and **`7.37×`** faster pipeline), and a **`> 32`-triangle `interpolate` UB fix** verified up to **200k triangles** with **0 NaN/Inf**.

### Visual Comparison on Ascend 910C (`512×512`, vs. 8×8 Supersampled Reference)

**Forward filtering (`v0.2.0` bilinear vs. `v0.3.0` trilinear mipmap):**

![S1 forward filtering comparison](assets/S1-preview.png)
![Avocado forward filtering comparison](assets/Avocado-preview.png)

**200-step inverse texture optimization from neutral gray (`HybridAutopilot` + Adam, evaluated on unseen novel views):**

![S1 200-step novel-view comparison](assets/S1-train200-preview.png)
![Avocado 200-step novel-view comparison](assets/Avocado-train200-preview.png)

### What's New in v0.3.0 (Measured on Huawei Ascend 910C)

Hardware: Huawei Ascend 910C (`Ascend910_9362`, 32 AI Vector Cores), CANN 9.0.0, PyTorch 2.7.1, `torch_npu 2.7.1.post4`, FP32, median of 3 independent processes.

- **Native Area-Weighted NPOT Mipmap & Trilinear Filtering (`dr.trilinear_texture`, `dr.interpolate_trilinear`):**
  - Pure Ascend C forward & zero-atomic texel-binned backward kernels (`mipmap_area_kernel.cpp`, `mipmap_area_backward_kernel.cpp`, `trilinear_forward_kernel.cpp`, `trilinear_backward_kernel.cpp`), strict fail-closed NPU-only API (`MipmapUnavailableError`, no silent CPU fallback).
  - **1D UB input batching** (`TRI_FWD_BATCH = 256`, `7 KB` UB ≪ `256 KB` limit), stack-cached level metadata, F4 `torch::empty` pyramid + single reused workspace, and bounded C++ device-table caching (`ascend_diffrast_ext.cpp`).
- **Hybrid Autopilot (`dr.hybrid_autopilot`):**
  - Captures `forward + loss + backward` into `NPUGraph` while keeping Adam/SGD in eager mode, with automatic warmup, state reset, and in-place gradient zeroing.
  - **`1.047 ms/step`** vs. eager **`7.329 ms/step`** on T3 (`128×128`, 100 steps incl. Adam) → **`7.00×` speedup** with **`0.0` max relative error** across all 3 runs and 300-step check.
- **Dense Mesh Fix (`> 32` triangles):**
  - Fixed UB buffer overflow in `InterpolateFwdSimdKernel` for meshes with `> 32` triangles via an $O(N)$ direct gather path (preserving the `≤ 32` SIMD path bit-for-bit) + added missing `PipeBarrier<PIPE_ALL>()` in `RasterizeSimdKernel`.

#### Mipmap & Trilinear Speedup on Ascend 910C (Before vs. Final `v0.3.0`)

| Resolution | Operation | Pre-opt Baseline | Final `v0.3.0` | Speedup |
|---|---|---:|---:|---:|
| **`128×128`** | `pyramid` / `pipeline` | `6.562` / `7.559 ms` | **`0.289`** / **`1.026 ms`** | **`22.71×`** / **`7.37×`** |
| **`256×256`** | `pyramid` / `pipeline` | `7.483` / `12.392 ms` | **`0.474`** / **`3.132 ms`** | **`15.79×`** / **`3.96×`** |
| **`512×512`** | `pyramid` / `sample` / `pipeline` | `12.318` / `12.741` / `25.040 ms` | **`1.605`** / **`9.237`** / **`11.093 ms`** | **`7.67×`** / **`1.38×`** / **`2.26×`** |

#### Image Quality & 200-Step Novel-View Training (`512×512`, 0 NaN/Inf)

| Scene | Forward PSNR (`v0.2.0` → `v0.3.0`) | 200-Step Novel-View PSNR (`v0.2.0` → `v0.3.0`) | `v0.3.0` Training Step |
|---|---:|---:|---:|
| **S1** (oblique plane + seam) | `13.99` → **`26.64 dB`** (**`+12.65 dB`**) | `19.24` → **`25.98 dB`** (**`+6.74 dB`**) | `36.23 ms/step` |
| **Avocado** (Khronos glTF CC0) | `53.08` → **`57.95 dB`** (**`+4.88 dB`**) | `30.81` → **`49.05 dB`** (**`+18.24 dB`**) | `20.85 ms/step` |

#### Dense Geometry & Multi-View Stress Baseline (`0 NaN/Inf`, Baseline for `v0.4.0`)

| Workload | Median Latency | Throughput / Peak HBM (alloc / res) | Dominant Phase |
|---|---:|---:|---|
| Dense mesh **`49,928` tris** (`512×512`, full step) | **`69.18 ms/step`** | `65.69 / 88.0 MB` | Rasterize + Trilinear |
| Dense mesh **`199,712` tris** (`512×512`, full step) | **`166.47 ms/step`** | `78.36 / 116.0 MB` | Rasterize (linear batch) |
| Multi-view **`256×256 × 16`** (`4,050` tris, shared `512²` tex) | **`137.98 ms/step`** | **`7.60 Mpx/s`** · `104.5 / 136.0 MB` | `Trilinear Bwd` (`61.5%`) |
| Multi-view **`512×512 × 8`** (`4,050` tris, shared `512²` tex) | **`237.62 ms/step`** | **`8.83 Mpx/s`** · `186.0 / 226.0 MB` | `Trilinear Bwd` (`63.8%`) |

### Quickstart & Self-Contained Examples (`examples/`)

All examples use synthetic procedural data (zero external assets):

- [`examples/multiview_texture_v04.py`](examples/multiview_texture_v04.py) — 4-view `v0.4.0` texture learning with `create_trilinear_plan_cache(..., frozen_geometry=True)` + `dr.hybrid_autopilot`.
- [`examples/deform_sparse_aa.py`](examples/deform_sparse_aa.py) — differentiable 2D/3D mesh deformation with `dr.rasterize` + `dr.interpolate` + `dr.antialias` (`SparseAA`).
- [`examples/quickstart_v03.py`](examples/quickstart_v03.py) — 2-minute single-view `v0.3.0` quickstart (`100 steps in 864.5 ms`, `53.48 dB` PSNR).

```bash
source "${ASCEND_HOME_PATH}/set_env.sh"
python examples/multiview_texture_v04.py
python examples/deform_sparse_aa.py
python examples/quickstart_v03.py
```

Minimal `v0.4.0` snippet (static geometry, texture optimization):

```python
import torch, torch_npu, ascend_diffrast as dr

dev = torch.device("npu:0")
cache = dr.create_trilinear_plan_cache((tex_h, tex_w), H * W * views, dev,
                                       boundary_mode="wrap", frozen_geometry=True)

def loss_fn():
    pred = dr.trilinear_texture(torch.sigmoid(logits), uv_soa, rast, lod=lod,
                                backend="v04", plan_cache=cache, frozen_geometry=True)
    return ((pred - target) ** 2).mean()

step = dr.hybrid_autopilot(loss_fn, torch.optim.Adam([logits], lr=0.1), warmup=3, plan_cache=cache)
try:
    for _ in range(200):
        loss = step()
finally:
    step.release()
```

Migrating from `nvdiffrast`? See the [migration guide](docs/MIGRATION_NVDIFFRAST.md) ([中文](docs/MIGRATION_NVDIFFRAST_zh.md)).

### Supported Environment Matrix & Build / Install

| Component | Supported / Verified Configuration |
|---|---|
| Architecture & OS | `aarch64` Linux (EulerOS / Ubuntu) |
| Accelerator & CANN | Huawei Ascend 910C (`Ascend910_9362`), CANN `9.0.0` |
| PyTorch & NPU | PyTorch `2.7.1`, `torch_npu 2.7.1.post4` |
| Python & Build Tools | Python `3.11` / `3.12` (min `3.10`), `setuptools >= 65.5`, CMake + BiSheng/Ascend C |

```bash
source "${ASCEND_HOME_PATH}/set_env.sh"
python -m pip install --no-build-isolation --no-deps .
python -c 'import torch_npu, ascend_diffrast as dr; print(dr.__version__)'  # 0.4.0
python tests/npu_preflight.py                                                 # strict NPU preflight: 34 tests, 0 skips
```

### Previous Releases (`v0.2.0` – `v0.2.2` & `v0.1.0`)

- **`v0.2.2`:** Fixed sdist `from __future__` ordering and `setuptools 65.5` PEP 621 metadata; added `scripts/check_sdist_packaging.py`.
- **`v0.2.0`:** Added `dr.texture` bilinear sampling (`WRAP`/`CLAMP`), zero-atomic texel-binned backward (`32×32` tiles, `6.87×` Pass 4 speedup), lock-free tile binning (`1k..200k` tris, `0` ID mismatches), sparse silhouette antialiasing (`106 µs` bwd), `RenderWorkspace` / `FusedRenderFunction`, `rast_db`, AABB near-plane clipping, and multi-view support.
- **`v0.1.0`:** Initial clean-room Ascend C SIMD `rasterize` (`43.4×` e2e vs. scalar), `interpolate`, silhouette `antialias`, CPU FP64 oracle, and zero-copy `pybind11` + `torch_npu` extension.

*Sanitized benchmark JSON artifacts are stored in [`benchmarks/`](benchmarks/); full release metrics and verification notes are summarized in [`CHANGELOG.md`](CHANGELOG.md).*

---

## 中文

`ascend-diffrast` 是一个面向 **华为昇腾 NPU（Ascend 910C / CANN 9.0.0）** 的开源、从零净室实现（clean-room，不含任何 NVIDIA `nvdiffrast` 代码）的原生 **Ascend C（AI Vector SIMD）** 可微 3D 光栅化与三线性 Mipmap 纹理引擎，热路径零 Python 开销。详细中文文档见 [`README_zh.md`](README_zh.md)。

### v0.4.0 核心亮点（华为昇腾 910C 实测）

- **Shared Postman CSR + `33×33` Tile-Swizzled 布局 + `80 KB` UB 常驻粗层级：** 前向与反向共享一次瓦片级排序，单次 `DataCopy` 加载整块瓦片，零原子 Halo Fold。
- **时序计划复用（`create_trilinear_plan_cache`, `frozen_geometry=True`）：** 几何静止时跳过排序，兼容 `NPUGraph` / `HybridAutopilot`；默认后端仍为 `"v03"`。
- **实测加速（相比 `v0.3.0`，`512²×8`）：** `UNIFORM_RANDOM_UV` **`6.12×`**（`frozen_geometry` 时 `7.08×`），`COHERENT_MULTIVIEW_UV` **`2.63×`**（frozen 时 `3.28×`）；端到端场景 `S1–S5` 提速 `1.22×–2.71×`，极小场景 `S0`（`64×64`）为 `0.92×`（略慢）。
- **验证：** 34/34 NPU 测试 PASS，0 NaN/Inf；`v0.4.0` 工作区显存约为 `v0.3.0` 的 `1.7×`。

### v0.3.0 核心亮点（华为昇腾 910C 实测）

- **原生面积加权 NPOT Mipmap 与三线性采样（`dr.trilinear_texture`、`dr.interpolate_trilinear`）：** 纯 Ascend C 前向与零原子纹理分块反向核，严格 Fail-Closed（无静默 CPU 回退）；通过 1D UB 批量加载（`TRI_FWD_BATCH=256`，`7 KB` UB ≪ `256 KB`）、F4 `torch::empty` 与 C++ 设备表缓存，实现金字塔最高 **`22.71×`**、整条流水线 **`7.37×`**（`128²`）/ **`2.26×`**（`512²`）加速。
- **混合自动驾驶仪（`dr.hybrid_autopilot`）：** `NPUGraph` 捕获 `forward + loss + backward`，Adam 保持 eager 执行，**`7.00×`** 加速（`7.329 → 1.047 ms/step`），**`0.0`** 数值偏差。
- **画质与 200 步新视角训练（`512×512`，0 NaN/Inf）：** 前向过滤 **S1 `+12.65 dB`**、**Avocado `+4.88 dB`**；200 步逆向纹理优化后新视角 PSNR **S1 `+6.74 dB`**（`19.24 → 25.98 dB`）、**Avocado `+18.24 dB`**（`30.81 → 49.05 dB`）。
- **大网格修复与压力基线：** 修复 `interpolate_simd_kernel.cpp` 在 `> 32` 三角形下的 UB 越界问题；实测 **20 万三角形**（`166.47 ms/step`，`78.36 MB` HBM）与多视角 `512²×8`（`8.83 Mpx/s`）均 **0 NaN/Inf**。
- **2 分钟快速上手：** `python examples/quickstart_v03.py`（Ascend 910C 实测 `100` 步耗时 **`864.5 ms`**，**`53.48 dB` PSNR**）。

## License

Licensed under the [Apache License 2.0](LICENSE).
