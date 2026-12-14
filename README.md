# ascend-diffrast

![ascend-diffrast 3D opt_pos demo](assets/opt_pos_demo.gif)

**[English](#english) | [中文](#中文)** · also [`README_zh.md`](README_zh.md) · [`CHANGELOG.md`](CHANGELOG.md)

**Latest release: `v0.3.0`** — Native Ascend C area-weighted NPOT trilinear mipmap filtering + `HybridAutopilot` (`NPUGraph` + eager Adam), verified live on **Huawei Ascend 910C (CANN 9.0.0)**.

---

## English

`ascend-diffrast` is an open-source, clean-room differentiable 3D triangle rasterizer and mipmapped texture engine written from scratch in native **Ascend C** (AI Vector SIMD) for **Huawei Ascend NPU** (Ascend 910C / CANN 9.0.0) with zero Python in the hot path (contains no code derived from NVIDIA `nvdiffrast`).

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

### 2-Minute Quickstart (`examples/quickstart_v03.py`)

Run the self-contained end-to-end `v0.3.0` example (zero external assets) using `dr.trilinear_texture` + `dr.hybrid_autopilot`:

```bash
source "${ASCEND_HOME_PATH}/set_env.sh"
python examples/quickstart_v03.py
# ascend_diffrast 0.3.0 | 100 steps in 864.5 ms (8.645 ms/step) | final loss=0.000005 | PSNR=53.48 dB | saved quickstart_v03_output.png
```

<p align="left"><img src="assets/quickstart_v03_output.png" alt="Quickstart v0.3.0 output" width="256" /></p>

Minimal API snippet:

```python
import torch, torch_npu, ascend_diffrast as dr

dev = torch.device("npu:0")
rast = dr.rasterize(pos, tri, (256, 256))
uv_soa = dr.interpolate(uv_attr, rast, tri, (256, 256))[:2].contiguous()

logits = torch.zeros((3, 256, 256), device=dev, requires_grad=True)
opt = torch.optim.Adam([logits], lr=0.12)

def loss_fn():
    pred = dr.trilinear_texture(torch.sigmoid(logits), uv_soa, rast, lod=lod, boundary_mode="wrap")
    return ((pred - target) ** 2).mean()

step = dr.hybrid_autopilot(loss_fn, opt, warmup=3)
for _ in range(100):
    loss = step()
```

### Build & Install

Install in the verified Ascend environment (CANN 9.0.0, PyTorch 2.7.1, `torch_npu 2.7.1.post4`, setuptools ≥ 65.5):

```bash
source "${ASCEND_HOME_PATH}/set_env.sh"
python -m pip install --no-build-isolation --no-deps .
python -c 'import torch_npu, ascend_diffrast as dr; print(dr.__version__)'  # 0.3.0
python -m unittest discover -s tests -p "test_*_npu.py" -v                  # 20/20 PASS
```

### Previous Releases (`v0.2.0` – `v0.2.2` & `v0.1.0`)

- **`v0.2.2`:** Fixed sdist `from __future__` ordering and `setuptools 65.5` PEP 621 metadata; added `scripts/check_sdist_packaging.py`.
- **`v0.2.0`:** Added `dr.texture` bilinear sampling (`WRAP`/`CLAMP`), zero-atomic texel-binned backward (`32×32` tiles, `6.87×` Pass 4 speedup), lock-free tile binning (`1k..200k` tris, `0` ID mismatches), sparse silhouette antialiasing (`106 µs` bwd), `RenderWorkspace` / `FusedRenderFunction`, `rast_db`, AABB near-plane clipping, and multi-view support.
- **`v0.1.0`:** Initial clean-room Ascend C SIMD `rasterize` (`43.4×` e2e vs. scalar), `interpolate`, silhouette `antialias`, CPU FP64 oracle, and zero-copy `pybind11` + `torch_npu` extension.

*Sanitized benchmark JSON artifacts are stored in [`benchmarks/`](benchmarks/); full `v0.3.0` release metrics and verification notes are summarized in [`CHANGELOG.md`](CHANGELOG.md).*

---

## 中文

`ascend-diffrast` 是一个面向 **华为昇腾 NPU（Ascend 910C / CANN 9.0.0）** 的开源、从零净室实现（clean-room，不含任何 NVIDIA `nvdiffrast` 代码）的原生 **Ascend C（AI Vector SIMD）** 可微 3D 光栅化与三线性 Mipmap 纹理引擎，热路径零 Python 开销。详细中文文档见 [`README_zh.md`](README_zh.md)。

### v0.3.0 核心亮点（华为昇腾 910C 实测）

- **原生面积加权 NPOT Mipmap 与三线性采样（`dr.trilinear_texture`、`dr.interpolate_trilinear`）：** 纯 Ascend C 前向与零原子纹理分块反向核，严格 Fail-Closed（无静默 CPU 回退）；通过 1D UB 批量加载（`TRI_FWD_BATCH=256`，`7 KB` UB ≪ `256 KB`）、F4 `torch::empty` 与 C++ 设备表缓存，实现金字塔最高 **`22.71×`**、整条流水线 **`7.37×`**（`128²`）/ **`2.26×`**（`512²`）加速。
- **混合自动驾驶仪（`dr.hybrid_autopilot`）：** `NPUGraph` 捕获 `forward + loss + backward`，Adam 保持 eager 执行，**`7.00×`** 加速（`7.329 → 1.047 ms/step`），**`0.0`** 数值偏差。
- **画质与 200 步新视角训练（`512×512`，0 NaN/Inf）：** 前向过滤 **S1 `+12.65 dB`**、**Avocado `+4.88 dB`**；200 步逆向纹理优化后新视角 PSNR **S1 `+6.74 dB`**（`19.24 → 25.98 dB`）、**Avocado `+18.24 dB`**（`30.81 → 49.05 dB`）。
- **大网格修复与压力基线：** 修复 `interpolate_simd_kernel.cpp` 在 `> 32` 三角形下的 UB 越界问题；实测 **20 万三角形**（`166.47 ms/step`，`78.36 MB` HBM）与多视角 `512²×8`（`8.83 Mpx/s`）均 **0 NaN/Inf**。
- **2 分钟快速上手：** `python examples/quickstart_v03.py`（Ascend 910C 实测 `100` 步耗时 **`864.5 ms`**，**`53.48 dB` PSNR**）。

## License

Licensed under the [Apache License 2.0](LICENSE).
