# Ascend-DiffRast 0.8.1

[English](README.md) · [安装与兼容性](docs/INSTALL.md) · [迁移指南](docs/MIGRATION_NVDIFFRAST_zh.md) · [基准测试](docs/BENCHMARKS.md) · [版本记录](CHANGELOG.md)

面向华为昇腾的可微渲染库。Ascend C 算子实现光栅化、属性插值、抗锯齿及纹理采样，通过 PyTorch 自动微分参与优化。本版还提供 GGX 直接光照、基于图像的光照和多视角材质烘焙的伴随初始化。

## 安装预编译 wheel

[GitHub 下载](https://github.com/opusceo/ascend-diffrast/releases/tag/v0.8.1) · [AtomGit 下载](https://atomgit.com/gcw_NydHJIdP/ascend-diffrast/releases/tag/v0.8.1)

适用于 Linux aarch64 和 CPython 3.11。已验证的环境为昇腾 910C A3、CANN 9.0.0、Python 3.11.4、torch 2.7.1+cpu 和 torch_npu 2.7.1.post4。请先核对[运行环境](docs/INSTALL.md)，在已安装上述依赖的干净环境中加载 CANN 的 `set_env.sh`，然后在下载目录执行以下命令。自检会使用 NPU。

```bash
set -e
wheel=ascend_diffrast-0.8.1-cp311-cp311-linux_aarch64.whl
echo "779c27ec4fca5c266ef36a01ca75cd8b0afde3ba8109779a2451d8579e9dc4a7  $wheel" | sha256sum -c -
PYTHONNOUSERSITE=1 python -m pip install --no-deps --no-index --only-binary=:all: "./$wheel"
ascend-diffrast doctor --self-test
```

验证结果及回退步骤见[发行说明](RELEASE_NOTES.md)，源码编译方法见[安装指南](docs/INSTALL.md)。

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

默认 `v03` 支持 RGB FP32。`v04` 仅支持 RGB FP32 且 `fine_tiles <= 8192`，并提供版本化缓存与 `NPUGraph` 捕获。**0.8.0 → 0.8.1 变更**：显式 `backend="v04"` 不再自动转入 `v05`，超限或不支持的配置会在调用内核前抛出 `ValueError`。通用通道、低精度存储或超大计划请显式调用 `trilinear_texture(..., backend="v05")` 或确定性的 `backend="auto"`（可通过 `ascend_diffrast.mipmap.resolve_trilinear_backend(...)` 查询实际选择的后端）。`v05` 仅支持即时执行且前向与反向必须使用同一设备和流。底层打包接口及融合插值接口拒绝 `v05` 和 `auto`。实验性鲁棒重建不属于公开 API，本版不保证在噪声、离群值和曝光变化下的重建质量。

采用 Apache-2.0 许可证。参见 [LICENSE](LICENSE)、[NOTICE](NOTICE) 和[安全说明](SECURITY.md)。
