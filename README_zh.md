# ascend-diffrast

[![CI](https://github.com/opusceo/ascend-diffrast/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/opusceo/ascend-diffrast/actions/workflows/ci.yml) [![Release](https://img.shields.io/github/v/release/opusceo/ascend-diffrast)](https://github.com/opusceo/ascend-diffrast/releases/latest) [![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE) [![AtomGit mirror](https://img.shields.io/badge/mirror-AtomGit-c71d23)](https://atomgit.com/gcw_NydHJIdP/ascend-diffrast)

![ascend-diffrast 3D opt_pos demo](assets/opt_pos_demo.gif)

**[English](README.md) | [中文](README_zh.md)** · [`CHANGELOG.md`](CHANGELOG.md) · [`nvdiffrast` 迁移指南 (ZH)](docs/MIGRATION_NVDIFFRAST_zh.md) · [Migration (EN)](docs/MIGRATION_NVDIFFRAST.md)

**最新版本：`v0.5.0`** — 在 `v0.4.0` Shared Postman / `33×33` Tile-Swizzled 三线性引擎基础上，新增通用 `C` 通道纹理与特征图（`[C, H, W]`，如 RGBA、PBR 材质、可学习特征）、面向大图集（`4096×4608` 及以上）的多轮分箱，以及 `> 32` 三角形网格的零原子 `dr.interpolate` 反向。已在 **华为昇腾 910C（CANN 9.0.0）** 实测验证：**37/37 NPU 测试 PASS**，**0 NaN/Inf**。

---

## 中文

`ascend-diffrast` 是一个面向 **华为昇腾 NPU（Ascend 910C / CANN 9.0.0）** 的开源、从零净室实现（clean-room，不含任何 NVIDIA `nvdiffrast` 代码）的原生 **Ascend C（AI Vector SIMD）** 可微 3D 三角形光栅化与 Mipmap 纹理引擎，热路径零 Python 开销。

### v0.5.0 核心亮点（华为昇腾 910C 实测）

- **通用 `C` 通道纹理与特征图（`[C, H, W]`）：** 原生 Mipmap 金字塔与三线性采样（前向 + 反向）支持任意通道数，已验证 `C ∈ {1, 3, 4, 8, 16}`，可一次调用优化完整 PBR 材质或可学习特征图；规划器预先检查 AI Core UB 预算，超限时 Fail-Closed 并给出明确错误。
- **多轮分箱支持大图集：** 取消原 `8192` 精细瓦片上限，按静态形状分轮分箱（兼容 `NPUGraph`、零 GM 原子操作、31 位索引保护），`4096×4608` 及更大图集可原生运行。
- **`> 32` 三角形的 `dr.interpolate` 反向：** 确定性、零原子的 Triangle-Group CSR 归约（每组 32 个三角形），最多 `70,596` 个三角形与 FP64 参考对齐（`<= 1e-4`，未覆盖像素严格为 0）；`<= 32` 三角形的单核快速路径保持不变。
- **优化的 `v05` 内核：** `grad_out` 以 256 像素批量读入 UB、空批次提前跳过、通道外层循环，在 `224 KiB` UB 预算内直至 `C = 16` 保持高效反向。
- **即插即用 API：** `dr.trilinear_texture` / `dr.interpolate_trilinear` 新增 `backend="v05"`，兼容现有 `plan_cache` / `frozen_geometry`；`C != 3` 或超出 `v04` 瓦片上限的图集自动启用 `v05`，默认后端仍为 `"v03"`，现有代码无需修改。

#### `v05` 多通道三线性纹理（Ascend 910C，`512² × 8` 视角，相干 UV，`frozen_geometry=True`，3 次运行中位数）

| 通道数 `C` | 典型用途 | 前向 + 反向 (ms) | 吞吐量 |
|---:|---|---:|---:|
| `1` | 灰度 / 掩码 / 单通道特征 | **`78.93`** | **`26.57 Mpx/s`** |
| `4` | RGBA | `238.41` | `8.80 Mpx/s` |
| `8` | PBR 材质（albedo + normal + roughness + metallic） | `444.21` | `4.72 Mpx/s` |
| `16` | 可学习特征图 | `862.32` | `2.43 Mpx/s` |

- **37/37** 项 NPU 实测测试 **PASS**（严格预检，`0` 跳过）：新增 `v0.5.0` 测试（`C ∈ {1, 3, 4, 8, 16}` 伴随恒等式、`4096×4608` 多轮分箱图集、33 / 257 / 70,596 三角形 `dr.interpolate` 反向）以及 `v0.3.0` 与 `v0.4.0` 全量回归，**0 NaN/Inf**。

---

### v0.4.0 核心亮点（华为昇腾 910C 实测）

- **Shared Postman CSR + 负载打包：** 前向与反向共享一次 `32×32` 瓦片级排序（32B 写合并突发写入 `bin_entries, csr_u, csr_v, csr_lod`），配合 **`80 KB` UB 常驻 Mode B** 与 `< 32` 瓦片层级的确定性 Split-Tile 并行。
- **`33×33` Tile-Swizzled + 零原子 Halo Fold：** 精细层预打包为 `[tile_id, 3, 33, 33]`（512B 对齐），单次 `DataCopy` 加载整块瓦片，反向 Halo Fold 仅耗时 **`0.084 ms`**。
- **时序计划复用（`create_trilinear_plan_cache`, `frozen_geometry=True`）：** 静态显存布局完美兼容 `NPUGraph` / `HybridAutopilot`，相机与网格静止时排序开销降为 **`0.000 ms`**。
- **显式后端选择与安全计划复用：** `trilinear_texture` 与 `interpolate_trilinear` 支持 `backend="v03"|"v04"`、`plan_cache`、`frozen_geometry` 与 `coarse_budget_bytes`（全局默认仍为 `"v03"`）。基于张量版本号与身份的几何键会在 UV、LOD/`uv_da` 或 `tri_id` 变化时自动失效旧 CSR；跨 stream 复用显式同步；捕获图通过 `plan_cache.claim_for_graph(graph)`（或 `hybrid_autopilot(..., plan_cache=cache)`）独占 `plan_cache`，直至 `step.release()` / `lease.reset()`。

#### 三线性纹理：`v0.3.0` vs `v0.4.0`（Ascend 910C，3 次运行中位数，`512×512` 共享纹理，前向 + 反向）

| 测试负载 | 批量（`H×W×V`） | 后端版本 | 前向 (ms) | 反向 (ms) | 总耗时 (ms) | 相比 `v0.3.0` 加速 | 吞吐量 |
|---|---|---|---:|---:|---:|---:|---:|
| `UNIFORM_RANDOM_UV` | `256² × 16` | `v0.3.0` / `v0.4.0` / `v0.4.0+frozen` | `37.51` / `22.97` / **`13.91`** | `280.90` / **`37.54`** / `38.77` | `318.41` / `60.50` / **`52.67`** | **`5.26×`** / **`6.05×`**（反向 `7.48×`） | **`19.91 Mpx/s`** |
| `UNIFORM_RANDOM_UV` | `512² × 8` | `v0.3.0` / `v0.4.0` / `v0.4.0+frozen` | `74.20` / `45.36` / **`27.67`** | `630.93` / **`69.85`** / `71.87` | `705.14` / `115.20` / **`99.54`** | **`6.12×`** / **`7.08×`**（反向 **`9.03×`**） | **`21.07 Mpx/s`** |
| `UNIFORM_RANDOM_UV` | `512² × 1` | `v0.3.0` / `v0.4.0` / `v0.4.0+frozen` | `10.99` / `8.93` / **`6.50`** | `80.75` / `12.48` / **`10.98`** | `91.74` / `21.41` / **`17.48`** | **`4.28×`** / **`5.25×`** | **`14.99 Mpx/s`** |
| `COHERENT_MULTIVIEW_UV` (`lod=1.25`) | `256² × 16` | `v0.3.0` / `v0.4.0` / `v0.4.0+frozen` | `35.92` / `29.27` / **`16.51`** | `134.14` / `42.96` / **`40.06`** | `170.06` / `72.22` / **`56.57`** | **`2.35×`** / **`3.01×`** | **`18.54 Mpx/s`** |
| `COHERENT_MULTIVIEW_UV` (`lod=1.25`) | `512² × 8` | `v0.3.0` / `v0.4.0` / `v0.4.0+frozen` | `73.36` / `57.48` / **`32.35`** | `291.40` / `81.19` / **`78.93`** | `364.76` / `138.67` / **`111.29`** | **`2.63×`** / **`3.28×`** | **`18.84 Mpx/s`** |
| `COHERENT_MULTIVIEW_UV` (`lod=1.25`) | `512² × 1` | `v0.3.0` / `v0.4.0` / `v0.4.0+frozen` | `11.82` / `9.88` / **`6.52`** | `40.85` / `11.54` / **`10.97`** | `52.67` / `21.42` / **`17.49`** | **`2.46×`** / **`3.01×`** | **`14.99 Mpx/s`** |

加速比格式为 `v0.4.0` / `v0.4.0`（`frozen_geometry=True`）。

#### 端到端场景 `S0–S5`（Ascend 910C，3 次运行中位数，0 NaN/Inf）

| 场景 | 配置 | `v0.3.0` (ms) | `v0.4.0` (ms) | `v0.4.0` + frozen (ms) | 加速 `v0.4.0` / frozen |
|---|---|---:|---:|---:|---:|
| `S0` | `64×64` POT 基准（`interpolate_trilinear` + AA） | `5.755` | `6.287` | `6.259` | `0.92×` / `0.92×`（略慢） |
| `S1` | `512×512` 斜面、UV 接缝、混合 LOD | `40.279` | `22.563` | **`19.580`** | `1.79×` / **`2.06×`** |
| `S2` | `128×128`，NPOT `127×193` 纹理，`WRAP` + `CLAMP` | `14.105` | `11.602` | **`11.563`** | `1.22×` / **`1.22×`** |
| `S3` | `256²×4` 连贯多视角，NPOT `257×319` 纹理，`2,048` 三角形 | `25.727` | `16.356` | **`13.398`** | `1.57×` / **`1.92×`** |
| `S4` | `512×512` 稠密网格，`49,928` 三角形，`256²` 纹理 | `36.410` | `16.283` | **`13.445`** | `2.24×` / **`2.71×`** |
| `S5` | `128×128` 动态几何/UV，`2,048` 三角形 | `7.516` | **`5.468`** | — | **`1.37×`** |

- 极小场景 `S0`（`64×64`）上 `v0.4.0` 比 `v0.3.0` 慢约 8%（固定的 CSR 构建开销占主导），小尺寸渲染建议保留默认 `backend="v03"`。
- `v0.4.0` 工作区显存约为 `v0.3.0` 的 `1.7×`（`512²×8` 上约 `414 MB` vs `243 MB`）。
- **34/34** NPU 实测测试 **PASS**（严格预检，`0` 跳过），含 **39/39** FP64 黄金向量校验、`v0.4.0` vs `v0.3.0` 一致性、`HybridAutopilot`（`NPUGraph`）与 **16/16** `v0.3.0` 回归测试。

---

**`v0.3.0`** 在 `v0.2.x` 的几何可微光栅化与双线性纹理基础上，新增原生 **NPOT 面积加权 Mipmap 金字塔与三线性过滤**（`dr.trilinear_texture`、`dr.interpolate_trilinear`）、**`dr.hybrid_autopilot`**（**`7.00×`** 加速且 **`0.0`** 数值偏差）、C++ 设备表缓存与 1D UB 批量加载（金字塔最高 **`22.71×`** 加速），并修复了 **`> 32` 三角形 `interpolate` UB 越界**，在 **20 万三角形** 与多视角压力测试中均实现 **0 NaN/Inf**。

### 昇腾 910C 画质实测对比（`512×512`，对比 8×8 超采样参考）

**前向过滤对比（`v0.2.0` 双线性 vs `v0.3.0` 三线性 Mipmap）：**

![S1 前向过滤对比](assets/S1-preview.png)
![Avocado 前向过滤对比](assets/Avocado-preview.png)

**200 步逆向纹理训练（从中性灰出发，`HybridAutopilot` + Adam，未见新视角评估）：**

![S1 200 步新视角对比](assets/S1-train200-preview.png)
![Avocado 200 步新视角对比](assets/Avocado-train200-preview.png)

### v0.3.0 新特性与实测数据（Ascend 910C）

测试环境：华为昇腾 910C（`Ascend910_9362`，32 AI Vector 核）、CANN 9.0.0、PyTorch 2.7.1、`torch_npu 2.7.1.post4`、FP32，3 个独立进程取中位数。

#### 1. Mipmap 与三线性流水线加速（优化前基线对比 `v0.3.0` 最终版）

| 分辨率 | 算子 / 路径 | 优化前基线 | `v0.3.0` 最终版 | 加速比 |
|---|---|---:|---:|---:|
| **`128×128`** | `pyramid` / `pipeline` | `6.562` / `7.559 ms` | **`0.289`** / **`1.026 ms`** | **`22.71×`** / **`7.37×`** |
| **`256×256`** | `pyramid` / `pipeline` | `7.483` / `12.392 ms` | **`0.474`** / **`3.132 ms`** | **`15.79×`** / **`3.96×`** |
| **`512×512`** | `pyramid` / `sample` / `pipeline` | `12.318` / `12.741` / `25.040 ms` | **`1.605`** / **`9.237`** / **`11.093 ms`** | **`7.67×`** / **`1.38×`** / **`2.26×`** |

#### 2. 混合自动驾驶仪（`dr.hybrid_autopilot`，T3 `128×128`，100 步含 Adam）

- **Eager 中位耗时：** `7.329 ms/step`
- **Hybrid 中位耗时：** **`1.047 ms/step`**（**`7.00×` 加速**）
- **相对误差：** **`0.0`**（3 次独立运行及 300 步验证均零误差）

#### 3. 画质与 200 步新视角 PSNR（`512×512`，0 NaN/Inf）

| 场景 | 前向 PSNR（`v0.2.0` → `v0.3.0`） | 200 步训练新视角 PSNR（`v0.2.0` → `v0.3.0`） | `v0.3.0` 单步耗时 |
|---|---:|---:|---:|
| **S1**（透视斜面含接缝） | `13.99` → **`26.64 dB`**（**`+12.65 dB`**） | `19.24` → **`25.98 dB`**（**`+6.74 dB`**） | `36.23 ms/step` |
| **Avocado**（Khronos glTF CC0） | `53.08` → **`57.95 dB`**（**`+4.88 dB`**） | `30.81` → **`49.05 dB`**（**`+18.24 dB`**） | `20.85 ms/step` |

#### 4. 大网格与多视角压力测试基线（0 NaN/Inf，`v0.4.0` 优化基线）

| 测试负载 | 单步中位耗时 | 吞吐 / 峰值显存（alloc / res） | 主要耗时阶段 |
|---|---:|---:|---|
| 稠密网格 **`49,928` 三角形**（`512×512`） | **`69.18 ms/step`** | `65.69 / 88.0 MB` | 光栅化 + 三线性 |
| 稠密网格 **`199,712` 三角形**（`512×512`） | **`166.47 ms/step`** | `78.36 / 116.0 MB` | 光栅化（线性分批） |
| 多视角 **`256×256 × 16`**（4,050 三角形） | **`137.98 ms/step`** | **`7.60 Mpx/s`** · `104.5 / 136.0 MB` | `Trilinear Bwd`（`61.5%`） |
| 多视角 **`512×512 × 8`**（4,050 三角形） | **`237.62 ms/step`** | **`8.83 Mpx/s`** · `186.0 / 226.0 MB` | `Trilinear Bwd`（`63.8%`） |

### 快速示例（`examples/`，零外部数据）

- [`examples/multiview_texture_v04.py`](examples/multiview_texture_v04.py)：4 视角 `v0.4.0` 纹理学习（`create_trilinear_plan_cache(..., frozen_geometry=True)` + `dr.hybrid_autopilot`）。
- [`examples/deform_sparse_aa.py`](examples/deform_sparse_aa.py)：基于 `dr.rasterize` + `dr.interpolate` + `dr.antialias`（`SparseAA`）的可微几何形变。
- [`examples/quickstart_v03.py`](examples/quickstart_v03.py)：2 分钟单视角纹理优化示例（Ascend 910C 实测 `100` 步耗时 **`864.5 ms`**，**`53.48 dB` PSNR**）。

```bash
source "${ASCEND_HOME_PATH}/set_env.sh"
python examples/multiview_texture_v04.py
python examples/deform_sparse_aa.py
python examples/quickstart_v03.py
```

从 `nvdiffrast` 迁移？请参阅 [迁移指南](docs/MIGRATION_NVDIFFRAST_zh.md)（[English](docs/MIGRATION_NVDIFFRAST.md)）。

### 支持环境矩阵与编译安装

| 组件 | 实测 / 支持配置 |
|---|---|
| 架构与系统 | `aarch64` Linux（EulerOS / Ubuntu） |
| 加速卡与 CANN | 华为昇腾 910C（`Ascend910_9362`），CANN `9.0.0` |
| PyTorch 与 NPU | PyTorch `2.7.1`，`torch_npu 2.7.1.post4` |
| Python 与构建工具 | Python `3.11` / `3.12`（最低 `3.10`），`setuptools >= 65.5`，CMake + BiSheng/Ascend C |

```bash
source "${ASCEND_HOME_PATH}/set_env.sh"
python -m pip install --no-build-isolation --no-deps .
python -c 'import torch_npu, ascend_diffrast as dr; print(dr.__version__)'  # 0.5.0
python tests/npu_preflight.py                                                 # 严格 NPU 预检：34 项测试，0 跳过
```

## License

Licensed under the [Apache License 2.0](LICENSE).
