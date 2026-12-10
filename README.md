# ascend-diffrast

![ascend-diffrast 3D opt_pos demo](assets/opt_pos_demo.gif)

**[English](#english) | [中文](#中文)** · also [`README_zh.md`](README_zh.md)

**Recommended install: [v0.2.2 release](https://github.com/opusceo/ascend-diffrast/releases/tag/v0.2.2) · [Download the source distribution](https://github.com/opusceo/ascend-diffrast/releases/download/v0.2.2/ascend_diffrast-0.2.2.tar.gz).** Use v0.2.2 instead of v0.2.1, whose source distribution fails to import after installation.

---

## English

`ascend-diffrast` is an open-source, clean-room differentiable 3D triangle rasterizer written from scratch in native **Ascend C** (AI Vector SIMD) for **Huawei Ascend NPU** (Ascend 910C / CANN 9.0.0) with zero Python in the hot path (contains no code derived from NVIDIA `nvdiffrast`).
Version `v0.2.0` builds on the end-to-end 3D geometry differentiation of `v0.1.0` (`rasterize`, `interpolate`, silhouette `antialias`, analytical `dL/dpos` and `dL/dattr` backward passes) with `dr.texture` bilinear sampling (`WRAP`/`CLAMP`), zero-atomic texel-space binning backward, lock-free two-level tile binning, sparse silhouette antialiasing, `NPUGraph` + persistent `RenderWorkspace`, `rast_db`, AABB near-plane clipping, and multi-view `RenderWorkspace(B, ...)`.

### What's New in v0.2.0

Every number cites a file under `benchmarks/` or the source tree. Hardware for NPU JSON: Ascend 910C (`Ascend910_9362`), CANN 9.0.0, torch 2.7.1, torch_npu 2.7.1.post4.

- **New API — `dr.texture(tex, uv, rast, boundary_mode="wrap"|"clamp")`:** Bilinear sampling as a `torch.autograd.Function` (`python/ascend_diffrast/texture.py`).
- **`NPUGraph` + persistent `RenderWorkspace` (`FusedRenderFunction`, Dispatch Wall):** Median **`0.8995 ms/step`** (mode C) vs **`7.0808 ms/step`** baseline (mode A) on a `128×128` 8-tri 3D octahedron, 100 Adam steps (**`7.87×`**). Final losses: NPUGraph `6.9695e-5` vs baseline `2.6696e-5` (converges; **not** identical). Source: [`benchmarks/ascendc_v02_dispatch_results.json`](benchmarks/ascendc_v02_dispatch_results.json).
- **Zero-atomic texel-space tile binning (`texture_bwd_texel_tiled`):** `32×32` texel tiles, `12 KB` UB/tile (`texture_texel_binned_kernel.cpp`). On-chip Pass 4: **`3.99 ms`** vs atomic **`27.43 ms`** (**`6.87×`**); e2e speedups **`1.89×`** at `512×512` and **`3.58×`** at `1024×1024` ([`benchmarks/v02_texel_binned_results.json`](benchmarks/v02_texel_binned_results.json)). CPU FP64 parity vs dense oracle: **`dtex_max_err = 0.00e+00`** (`tests/test_texel_binned_bwd_cpu.cpp`).
- **`dr.texture` NPU gradcheck (`PASS`):** WRAP `dtex_max_err = 6.0005e-6`, `duv_max_err = 4.1279e-6`; CLAMP `6.7134e-6` / `4.5383e-6` ([`benchmarks/v02_npu_suite_results.json`](benchmarks/v02_npu_suite_results.json)).
- **Lock-free tile binning + UB-batched `rasterize_simd_binned` (`BIN_RAST_TRI_BATCH = 32`):** Verified `id_mismatch = 0` across **`1k..200k` triangles** and **`512×512..2048×2048`**; on this workload `aiv_vec_ratio = 77.3%` for `rasterize_simd_binned` (not comparable to the v0.1 single-tri `rasterize_simd` figure of `73.4%` at `1024×1024`) ([`benchmarks/v02_binned_rasterize_results.json`](benchmarks/v02_binned_rasterize_results.json)).
- **Sparse silhouette antialiasing:** `16×16` tile early-reject; **`280`** active edges at `128×128` octahedron; NPU backward median **`106 µs`** ([`benchmarks/v02_sparse_antialias_results.json`](benchmarks/v02_sparse_antialias_results.json)).
- **8-view inverse texturing demo — synthetic / procedural GT** ([`demos/inverse_texturing_demo.py`](demos/inverse_texturing_demo.py)): `rasterize → interpolate(UV) → texture → antialias + Adam`; no external mesh/texture assets. Result: `64×64` tex, `8` views at `128×128`, `80` Adam steps, `3.339 s`, loss drop **`8512.7×`**, **`60.02 dB` PSNR**, `PASS` ([`benchmarks/v02_texturing_demo_results.json`](benchmarks/v02_texturing_demo_results.json)).
- **Other:** `rast_db` + AABB near-plane clip; multi-view `RenderWorkspace(B=1..16)` **`6.827–9.701 ms/view`** across `128×128..512×512` ([`benchmarks/v02_npu_suite_results.json`](benchmarks/v02_npu_suite_results.json)).

### Performance Comparison (Same-Chip: Huawei Ascend 910C, 32 AI Vector Cores)

| Workload / Implementation | Latency (median) | On-chip `msprof` | `aiv_vec_ratio` | Same-Chip Speedup |
|---|---:|---:|---:|---:|
| PyTorch / `torch_npu` baseline (`32×32`, fwd / bwd) | `35.48 / 16.18 ms` | — | — | `1.0×` (PyTorch NPU baseline) |
| **Python + `ascend_diffrast` (`32×32`, full 3D fwd / bwd)** | **`3.57 / 3.77 ms`** | — | — | **`9.9×` fwd / `4.3×` bwd** |
| **Python + `ascend_diffrast` (`512×512`, full 3D fwd / bwd)** | **`4.44 / 3.76 ms`** | — | — | — |
| **Full 3D `rasterize+interpolate+antialias` (`128×128`, 8 tris)** | **`2.81 / 4.54 ms`** (Python) | **`109.2 / 155.5 µs`** (`264.7 µs` total) | `24.1–54.2 %` | ~3 777 steps/s on-chip |
| Scalar Ascend C `rasterize` (`1024×1024`, 1 tri) | `4.816 ms` | `4 795.0 µs` | `0.0 %` (`99.7 %` scalar) | `1.0×` (Ascend C scalar) |
| **SIMD Ascend C `rasterize`** (`512×512`, 1 tri) | **`0.0448 ms`** (>22 300 FPS) | **`25.68 µs`** | **`68.1 %`** | **`27.2×` vs. scalar** |
| **SIMD Ascend C `rasterize`** (`1024×1024`, 1 tri) | **`0.1110 ms`** (>9 000 FPS) | **`90.72 µs`** | **`73.4 %`** | **`43.4×` e2e / `52.9×` on-chip** |
| **SIMD Ascend C + AABB Culling** (`512×512`, **1 024 tris**) | **`1.444 ms`** (~692 FPS) | — | — | **`12.1×` vs. brute-force** (`0` mismatches) |

*Sanitized benchmark JSON artifacts are stored in [`benchmarks/`](benchmarks/).*

### Verified Environment

- **Accelerator:** Huawei Ascend 910C (`Ascend910_9362`, 32 AI Vector Cores)
- **CANN:** `9.0.0` (`ascendc.cmake`, `ccec` / BiSheng)
- **PyTorch / NPU:** `torch 2.7.1`, `torch_npu 2.7.1.post4` (`_GLIBCXX_USE_CXX11_ABI=1`)

### Quick Start (10 Lines of Python)

```python
import torch, torch_npu, ascend_diffrast as dr

device = torch.device("npu:0")
pos = torch.tensor([[-0.5, -0.5, 0.1, 1.0], [0.5, -0.5, 0.1, 1.0], [0.0, 0.6, 0.1, 1.0]], device=device, requires_grad=True)
attr = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], device=device, requires_grad=True)
tri = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)

rast = dr.rasterize(pos, tri, (128, 128))
img = dr.antialias(dr.interpolate(attr, rast, tri, (128, 128)), rast, pos, tri, (128, 128))
img.mean().backward()  # Computes analytical dL/dpos (rast + AA) and dL/dattr on NPU
```

### Build & Install

Install the published v0.2.2 source distribution in the verified Ascend environment above. It builds the native extension and requires the CANN toolchain, PyTorch, and `torch_npu` to be installed first.

```bash
source "${ASCEND_HOME_PATH}/set_env.sh"
python -m pip install --no-build-isolation --no-deps https://github.com/opusceo/ascend-diffrast/releases/download/v0.2.2/ascend_diffrast-0.2.2.tar.gz
python -c 'import torch_npu, ascend_diffrast as dr; print(dr.__version__)'  # 0.2.2
```

For development from a local checkout, after sourcing the CANN environment:

```bash
python -m pip install -e . --no-build-isolation --no-deps
python tests/test_torch_npu_e2e.py
```

### Changelog (`v0.1.0`) & Known Limitations

- **Added:** Pure Ascend C AI Vector SIMD `rasterize` (with AABB tile culling & 64-tri UB batching), `rasterize_backward`, `interpolate` fwd/bwd, silhouette `antialias` fwd/bwd, CPU FP64 reference oracle (`cpu_oracle_test.cpp`), and zero-copy `pybind11` + `torch_npu` (`PrivateUse1`, `stream(true)`, `NPUCachingAllocator`) Python extension.
- **Verified:** `0` ID mismatches vs. FP64 oracle; `0.00000000` `dL/dpos (x, y, w)` gradcheck error on the CPU FP64 reference oracle and `~0.0029` (`dL/dpos`) / `2.55e-06` (`dL/dattr`) on-chip FP32 finite-diff (`eps=2e-4`) on Ascend 910C; `320×` MSE loss reduction on 8-triangle 3D octahedron optimization directly in PyTorch on `npu:0`.
- **Known limitations in `v0.1.0`:** No texture sampler (`texture`) and no screen-space barycentric derivatives (`rast_db`) yet; `antialias` silhouette pass uses a 3-row UB window with scalar boundary stepping (SIMD edge pre-filter planned for `v0.2.0`).

---

## 中文

`ascend-diffrast` 是一个面向 **华为昇腾 NPU（Ascend 910C / CANN 9.0.0）** 的开源、从零净室实现（clean-room，不含任何 NVIDIA `nvdiffrast` 代码）的原生 **Ascend C（AI Vector SIMD）** 可微 3D 三角形光栅化器，热路径零 Python 开销。
`v0.2.0` 在 `v0.1.0` 端到端 3D 几何可微渲染（`rasterize`、`interpolate`、轮廓 `antialias`、解析 `dL/dpos` 与 `dL/dattr` 反向传播）基础上，进一步新增可微双线性纹理采样（`dr.texture` `WRAP`/`CLAMP`）、零原子纹理空间分块反向传播（`texture_bwd_texel_tiled`）、无锁两级三角形 Tile Binning、稀疏轮廓抗锯齿、`NPUGraph` + 持久 `RenderWorkspace`、`rast_db`、AABB 近裁剪面裁剪及多视角支持。

### What's New in v0.2.0（新特性）

NPU 数字均来自 `benchmarks/` JSON；硬件：Ascend 910C（`Ascend910_9362`）、CANN 9.0.0、torch 2.7.1、torch_npu 2.7.1.post4。

- **新 API — `dr.texture(..., boundary_mode="wrap"|"clamp")`：** `torch.autograd.Function`（`python/ascend_diffrast/texture.py`）。
- **`NPUGraph` + 持久 `RenderWorkspace`（Dispatch Wall）：** **`0.8995 ms/step`**（mode C）对比 **`7.0808 ms/step`**（mode A），约 **`7.87×`**。最终 loss：`6.9695e-5` vs `2.6696e-5`（可收敛，**并非** identical）。来源：[`benchmarks/ascendc_v02_dispatch_results.json`](benchmarks/ascendc_v02_dispatch_results.json)。
- **零原子纹理空间分块反向（`texture_bwd_texel_tiled`）：** `32×32` tile、`12 KB` UB/tile。片上 Pass 4：**`3.99 ms`** vs 原子 **`27.43 ms`**（**`6.87×`**）；端到端加速 **`1.89×`**（`512×512`）、**`3.58×`**（`1024×1024`）（[`benchmarks/v02_texel_binned_results.json`](benchmarks/v02_texel_binned_results.json)）。CPU FP64 对齐 dense oracle：**`dtex_max_err = 0.00e+00`**。
- **`dr.texture` NPU 梯度检查（`PASS`）：** 见 [`benchmarks/v02_npu_suite_results.json`](benchmarks/v02_npu_suite_results.json)。
- **无锁 Tile Binning + UB 批量 `rasterize_simd_binned`（`BIN_RAST_TRI_BATCH = 32`）：** `1k..200k` 三角形、`512×512..2048×2048`，`id_mismatch = 0`；该负载下 `rasterize_simd_binned` 的 `aiv_vec_ratio = 77.3%`（与 v0.1 单三角形 `rasterize_simd` 在 `1024×1024` 的 `73.4%` **不可直接对比**）（[`benchmarks/v02_binned_rasterize_results.json`](benchmarks/v02_binned_rasterize_results.json)）。
- **稀疏轮廓抗锯齿：** `128×128` 八面体 **`280`** 条有效边；NPU 反向中位 **`106 µs`**（[`benchmarks/v02_sparse_antialias_results.json`](benchmarks/v02_sparse_antialias_results.json)）。
- **8 视角逆向纹理演示 — 合成/程序化真值：** 无外部资产；`8512.7×` loss、`60.02 dB` PSNR（[`benchmarks/v02_texturing_demo_results.json`](benchmarks/v02_texturing_demo_results.json)）。
- **其他：** 多视角 `B=1..16`：`6.827–9.701 ms/view`（[`benchmarks/v02_npu_suite_results.json`](benchmarks/v02_npu_suite_results.json)）。

### 同芯片性能对比（Ascend 910C，32 个 AI Vector 核）

| 测试项 / 实现方式 | 端到端中位延迟 | `msprof` 芯片耗时 | `aiv_vec_ratio` | 同芯片加速比 |
|---|---:|---:|---:|---:|
| PyTorch / `torch_npu` 基线（`32×32`，fwd / bwd） | `35.48 / 16.18 ms` | — | — | `1.0×`（PyTorch NPU 基线） |
| **Python + `ascend_diffrast`（`32×32`，完整 3D fwd / bwd）** | **`3.57 / 3.77 ms`** | — | — | **`9.9×` fwd / `4.3×` bwd** |
| **Python + `ascend_diffrast`（`512×512`，完整 3D fwd / bwd）** | **`4.44 / 3.76 ms`** | — | — | — |
| **完整 3D 可微流水线（`128×128`，8 三角形）** | **`2.81 / 4.54 ms`**（Python） | **`109.2 / 155.5 µs`**（总计 `264.7 µs`） | `24.1–54.2 %` | 片上约 3 777 步/秒 |
| 标量 Ascend C `rasterize`（`1024×1024`，1 三角形） | `4.816 ms` | `4 795.0 µs` | `0.0 %`（`99.7 %` scalar） | `1.0×`（标量核） |
| **SIMD Ascend C `rasterize`**（`512×512`，1 三角形） | **`0.0448 ms`**（>22 300 FPS） | **`25.68 µs`** | **`68.1 %`** | **`27.2×`** |
| **SIMD Ascend C `rasterize`**（`1024×1024`，1 三角形） | **`0.1110 ms`**（>9 000 FPS） | **`90.72 µs`** | **`73.4 %`** | **`43.4×` 端到端 / `52.9×` 片上** |
| **SIMD Ascend C + AABB 剔除**（`512×512`，**1 024 三角形**） | **`1.444 ms`**（~692 FPS） | — | — | **`12.1×`**（`0` 误差） |

### 已验证环境

- **硬件：** Huawei Ascend 910C（`Ascend910_9362`，32 AI Vector 核）
- **CANN：** `9.0.0`（`ascendc.cmake`、`ccec` / BiSheng）
- **PyTorch / NPU：** `torch 2.7.1`、`torch_npu 2.7.1.post4`（`_GLIBCXX_USE_CXX11_ABI=1`）

### 10 行 Python 快速上手

```python
import torch, torch_npu, ascend_diffrast as dr

device = torch.device("npu:0")
pos = torch.tensor([[-0.5, -0.5, 0.1, 1.0], [0.5, -0.5, 0.1, 1.0], [0.0, 0.6, 0.1, 1.0]], device=device, requires_grad=True)
attr = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], device=device, requires_grad=True)
tri = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)

rast = dr.rasterize(pos, tri, (128, 128))
img = dr.antialias(dr.interpolate(attr, rast, tri, (128, 128)), rast, pos, tri, (128, 128))
img.mean().backward()  # 在 NPU 上自动计算 dL/dpos (rasterize + antialias) 与 dL/dattr
```

### 编译与安装

请在上述已验证的昇腾环境中安装 v0.2.2 源码包。安装时会编译原生扩展，请先安装 CANN 工具链、PyTorch 和 `torch_npu`。

```bash
source "${ASCEND_HOME_PATH}/set_env.sh"
python -m pip install --no-build-isolation --no-deps https://github.com/opusceo/ascend-diffrast/releases/download/v0.2.2/ascend_diffrast-0.2.2.tar.gz
python -c 'import torch_npu, ascend_diffrast as dr; print(dr.__version__)'  # 0.2.2
```

从本地检出的源码进行开发时，先加载 CANN 环境，再运行：

```bash
python -m pip install -e . --no-build-isolation --no-deps
python tests/test_torch_npu_e2e.py
```

### `v0.1.0` 更新日志与历史限制

- **新增：** 原生 Ascend C SIMD `rasterize`（支持 AABB 剔除与 64 三角形 UB 分批）、`rasterize_backward`、`interpolate` 前反向、轮廓 `antialias` 前反向、CPU FP64 数值参考测试以及零拷贝 `pybind11` + `torch_npu` 扩展。
- **已验证：** 相对 CPU FP64 参考实现 `0` 个三角形 ID 误差；CPU FP64 参考 `dL/dpos (x, y, w)` 梯度检查误差 `0.00000000`，昇腾 910C 片上 FP32 有限差分（`eps=2e-4`）误差约 `0.0029`（`dL/dpos`）与 `2.55e-06`（`dL/dattr`）；8 三角形 3D 八面体在 `npu:0` 上通过 PyTorch 直接优化 MSE 下降 `320×`。
- **`v0.1.0` 已知限制：** 暂未包含纹理采样器（`texture`）与屏幕空间偏导数（`rast_db`）；`antialias` 轮廓分支在 `v0.2.0` 中将进一步 SIMD 向量化（以上均已在 `v0.2.0` 中实现）。

## License

Licensed under the [Apache License 2.0](LICENSE).
