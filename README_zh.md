# Ascend-DiffRast 0.7.1

[English](README.md) · [安装与兼容性](docs/INSTALL.md) · [迁移指南](docs/MIGRATION_NVDIFFRAST_zh.md) · [基准测试](docs/BENCHMARKS.md) · [版本记录](CHANGELOG.md)

面向华为昇腾的可微渲染库。Ascend C 算子实现光栅化、属性插值、抗锯齿及纹理采样，通过 PyTorch 自动微分参与优化。本版还提供 GGX 直接光照、基于图像的光照和多视角材质烘焙的伴随初始化。

**源码正式版。[下载已验证的源码包](https://github.com/opusceo/ascend-diffrast/releases/tag/v0.7.1)。** 原生算子必须在昇腾 NPU 上运行。仅成功导入 Python 包不能证明扩展已正确安装。验证环境为 Linux aarch64、Ascend 910C、CANN 9.0.0、Python 3.11.4、torch 2.7.1+cpu 和 torch_npu 2.7.1.post4。请先加载 CANN 环境并安装匹配的依赖。预装的构建依赖、不使用构建隔离的原因以及第三方 `egg_info.writers` 插件的处理方式见[安装与兼容性](docs/INSTALL.md)。在解压后的源码根目录执行以下命令。

```bash
python -m pip install --no-build-isolation --no-deps .
python tests/wave5_npu_preflight.py --output preflight.json
```

不使用构建隔离，是因为构建需要预装的 `torch`、`torch_npu`、`pybind11` 和 CANN 工具链。导入失败的第三方 `egg_info.writers` 插件不会再中断构建，导入成功的插件照常运行；详见 `ASCEND_DIFFRAST_EGG_INFO_WRITERS`。

## 检查安装

```bash
ascend-diffrast doctor            # 被动报告，退出码说明缺少什么
ascend-diffrast doctor --json     # 机器可读
ascend-diffrast doctor --self-test  # 同时在原生算子上运行 dr.self_test()
```

即使缺少 `torch`、`torch_npu` 或已编译的扩展，该命令也能运行；默认运行不会初始化 NPU。退出码：`0` 正常，`1` 缺少运行时，`2` ABI 不匹配，`3` 缺少库，`4` 设备不可用，`5` `self_test` 失败，`64` 参数错误。详见[安装与兼容性](docs/INSTALL.md)。

## 纹理采样与反向传播

```python
import torch
import torch_npu
import ascend_diffrast as dr

if not dr.NATIVE_EXTENSION_AVAILABLE:
    raise RuntimeError("请先编译 Ascend C 扩展")
torch.manual_seed(7019)
tex = torch.rand(3, 33, 65, device="npu:0", requires_grad=True)
uv = torch.rand(2, 64, device="npu:0")
rast = torch.ones(4, 64, device="npu:0")
lod = torch.full((64,), 0.25, device="npu:0")
rgb = dr.trilinear_texture(tex, uv, rast, lod=lod, backend="v05")
rgb.square().mean().backward()
print(rgb.shape, torch.isfinite(tex.grad).all().item())
```

示例使用平面 RGB 纹理和 64 个采样点。光栅结果最后一行为从 1 开始的三角形编号，0 表示背景。更多示例见[逆纹理优化](examples/quickstart_v03.py)和[材质烘焙](examples/pbr_bake_v06.py)。

默认 v03 支持 RGB FP32。v04 提供版本化缓存，大规模计划可能转入 v05。通用通道与低精度存储请显式调用 `trilinear_texture(..., backend="v05")`。v05 使用即时执行，前向和反向必须使用同一设备和流。底层打包接口及融合插值接口不接受显式 v05。实验性鲁棒重建不属于公开 API，本版不保证在噪声、离群值和曝光变化下的重建质量。

采用 Apache-2.0 许可证。参见 [LICENSE](LICENSE)、[NOTICE](NOTICE) 和[安全说明](SECURITY.md)。
