# ascend-diffrast (`v0.1.0`)

![ascend-diffrast 3D opt_pos demo](assets/opt_pos_demo.gif)

**[English](#english) | [中文](#中文)**

---

## English

`ascend-diffrast` is an open-source, clean-room differentiable 3D triangle rasterizer written from scratch in native **Ascend C** (AI Vector SIMD) for **Huawei Ascend NPU** (Ascend 910C / CANN 9.0.0) with zero Python in the hot path (contains no code derived from NVIDIA `nvdiffrast`).
Version `v0.1.0` provides full end-to-end 3D geometry differentiation (`rasterize`, `interpolate`, silhouette `antialias`, analytical `dL/dpos` and `dL/dattr` backward passes, AABB tile culling) together with a zero-copy `pybind11` + `torch_npu` autograd binding (`import ascend_diffrast`).
Planned for `v0.2.0`: differentiable texture sampling (`texture`), screen-space derivative output (`rast_db`), and SIMD pre-filtering for silhouette `antialias`.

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

```bash
source ${ASCEND_HOME_PATH}/set_env.sh
pip install -e . --no-build-isolation --no-deps
python tests/test_torch_npu_e2e.py
```

### Changelog (`v0.1.0`) & Known Limitations

- **Added:** Pure Ascend C AI Vector SIMD `rasterize` (with AABB tile culling & 64-tri UB batching), `rasterize_backward`, `interpolate` fwd/bwd, silhouette `antialias` fwd/bwd, CPU FP64 reference oracle (`cpu_oracle_test.cpp`), and zero-copy `pybind11` + `torch_npu` (`PrivateUse1`, `stream(true)`, `NPUCachingAllocator`) Python extension.
- **Verified:** `0` ID mismatches vs. FP64 oracle; `0.00000000` `dL/dpos (x, y, w)` gradcheck error on the CPU FP64 reference oracle and `~0.0029` (`dL/dpos`) / `2.55e-06` (`dL/dattr`) on-chip FP32 finite-diff (`eps=2e-4`) on Ascend 910C; `320×` MSE loss reduction on 8-triangle 3D octahedron optimization directly in PyTorch on `npu:0`.
- **Known limitations in `v0.1.0`:** No texture sampler (`texture`) and no screen-space barycentric derivatives (`rast_db`) yet; `antialias` silhouette pass uses a 3-row UB window with scalar boundary stepping (SIMD edge pre-filter planned for `v0.2.0`).

---

## 中文

`ascend-diffrast` 是一个面向 **华为昇腾 NPU（Ascend 910C / CANN 9.0.0）** 的开源、从零净室实现（clean-room，不含任何 NVIDIA `nvdiffrast` 代码）的原生 **Ascend C（AI Vector SIMD）** 可微 3D 三角形光栅化器，热路径零 Python 开销。
`v0.1.0` 已完整支持端到端 3D 几何可微渲染（`rasterize`、`interpolate`、轮廓 `antialias`、解析 `dL/dpos` 与 `dL/dattr` 反向传播、AABB 分块剔除），并提供零拷贝 `pybind11` + `torch_npu` 自动求导绑定（`import ascend_diffrast`）。
`v0.2.0` 计划加入可微纹理采样（`texture`）、屏幕空间导数输出（`rast_db`）以及 `antialias` 边缘预筛选 SIMD 向量化。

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

```bash
source ${ASCEND_HOME_PATH}/set_env.sh
pip install -e . --no-build-isolation --no-deps
python tests/test_torch_npu_e2e.py
```

### `v0.1.0` 更新日志与当前限制

- **新增：** 原生 Ascend C SIMD `rasterize`（支持 AABB 剔除与 64 三角形 UB 分批）、`rasterize_backward`、`interpolate` 前反向、轮廓 `antialias` 前反向、CPU FP64 数值参考测试以及零拷贝 `pybind11` + `torch_npu` 扩展。
- **已验证：** 相对 CPU FP64 参考实现 `0` 个三角形 ID 误差；CPU FP64 参考 `dL/dpos (x, y, w)` 梯度检查误差 `0.00000000`，昇腾 910C 片上 FP32 有限差分（`eps=2e-4`）误差约 `0.0029`（`dL/dpos`）与 `2.55e-06`（`dL/dattr`）；8 三角形 3D 八面体在 `npu:0` 上通过 PyTorch 直接优化 MSE 下降 `320×`。
- **已知限制：** 暂未包含纹理采样器（`texture`）与屏幕空间偏导数（`rast_db`）；`antialias` 轮廓分支在 `v0.2.0` 中将进一步 SIMD 向量化。

## License

Licensed under the [Apache License 2.0](LICENSE).
