# ascend-diffrast

![ascend-diffrast 3D opt_pos demo](assets/opt_pos_demo.gif)

**[English](README.md) | [中文](README_zh.md)** · [`CHANGELOG.md`](CHANGELOG.md)

**最新版本：`v0.3.0`** — 原生 Ascend C 面积加权 NPOT 三线性 Mipmap 纹理引擎 + `HybridAutopilot`（`NPUGraph` + eager Adam），已在 **华为昇腾 910C（CANN 9.0.0）** 上完整实测验证。

---

## 中文

`ascend-diffrast` 是一个面向 **华为昇腾 NPU（Ascend 910C / CANN 9.0.0）** 的开源、从零净室实现（clean-room，不含任何 NVIDIA `nvdiffrast` 代码）的原生 **Ascend C（AI Vector SIMD）** 可微 3D 三角形光栅化与 Mipmap 纹理引擎，热路径零 Python 开销。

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

#### 1. Mipmap 与三线性流水线加速（对比 `[redacted]` 基线）

| 分辨率 | 算子 / 路径 | `[redacted]` 基线 | `v0.3.0` 最终版 | 加速比 |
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

### 2 分钟快速上手（`examples/quickstart_v03.py`）

零外部依赖，直接运行即可在昇腾 NPU 上体验 `dr.trilinear_texture` + `dr.hybrid_autopilot`：

```bash
source "${ASCEND_HOME_PATH}/set_env.sh"
python examples/quickstart_v03.py
# ascend_diffrast 0.3.0 | 100 steps in 864.5 ms (8.645 ms/step) | final loss=0.000005 | PSNR=53.48 dB | saved quickstart_v03_output.png
```

<p align="left"><img src="assets/quickstart_v03_output.png" alt="Quickstart v0.3.0 输出" width="256" /></p>

### 编译、安装与验证

```bash
source "${ASCEND_HOME_PATH}/set_env.sh"
python -m pip install --no-build-isolation --no-deps .
python -c 'import torch_npu, ascend_diffrast as dr; print(dr.__version__)'  # 0.3.0
python -m unittest discover -s tests -p "test_*_npu.py" -v                  # 20/20 PASS
```

## License

Licensed under the [Apache License 2.0](LICENSE).
