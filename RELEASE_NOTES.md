# Ascend-DiffRast 0.7.1

## Clean installation and diagnostics

Verify the tar.gz with SHA256SUMS. Load CANN and preinstall the dependencies in [INSTALL.md](https://github.com/opusceo/ascend-diffrast/blob/v0.7.1/docs/INSTALL.md). From the extracted directory, run:

    python -m pip install --no-build-isolation --no-deps .
    ascend-diffrast doctor --json
    ascend-diffrast doctor --self-test

The first check is passive. The second runs a forward and backward test on the NPU. Python callers can use ascend_diffrast.self_test(). A third-party metadata plugin that fails to import no longer blocks installation by default.

All 15 scenarios passed on Ascend 910C, Linux aarch64, CANN 9.0.0, CPython 3.11.4, torch 2.7.1+cpu and torch_npu 2.7.1.post4, including upgrade from 0.7.0 and reinstallation. Native regression covered 49 tests, 39 reference vectors, GGX and IBL. The default backend remains v03.

This source release requires compilation. Binary builds varied across runs. Passive HBM usage rose by 1 MB within the measured 2 MB idle range. The ELF check warned about four libraries resolved at runtime. Python 3.12 was tested for packaging only.

## 源码安装与诊断

请使用 SHA256SUMS 校验 tar.gz 源码包，加载 CANN 环境，按[安装说明](https://github.com/opusceo/ascend-diffrast/blob/v0.7.1/docs/INSTALL.md)预装依赖，然后在解压目录中执行上面的命令。第一项诊断为被动检查，第二项在 NPU 上验证前向和反向计算。Python 用户也可调用 ascend_diffrast.self_test()。默认情况下，无法导入的第三方元数据插件不再阻断安装。

在昇腾 910C、Linux aarch64、CANN 9.0.0、CPython 3.11.4、torch 2.7.1+cpu 和 torch_npu 2.7.1.post4 上，全部 15 项场景通过，包括从 0.7.0 升级和重新安装。原生回归覆盖 49 项测试、39 组参考向量、GGX 和 IBL。默认后端仍为 v03。

本版需要本地编译。多次构建的二进制文件存在差异。被动检查期间 HBM 增加 1 MB，处于实测 2 MB 空闲波动范围内。ELF 检查提示的四个库在运行时成功加载。Python 3.12 仅通过打包检查。

## Downloads / 下载

[tar.gz](https://github.com/opusceo/ascend-diffrast/releases/download/v0.7.1/ascend_diffrast-0.7.1.tar.gz) · [ZIP](https://github.com/opusceo/ascend-diffrast/releases/download/v0.7.1/ascend_diffrast-0.7.1.zip) · [SHA256SUMS](https://github.com/opusceo/ascend-diffrast/releases/download/v0.7.1/SHA256SUMS)

Only the tar.gz was qualified on the NPU. Its bundled documentation retains the candidate wording. ZIP is supplementary. Automatic tag snapshots have different hashes.

仅 tar.gz 在 NPU 上完成验证，包内文档保留候选版措辞。ZIP 为补充包，平台自动生成的源码快照哈希值不同。

    0b6e438cf3396a2ad8c5b66891e99073312ed4ee37fa31bc2d8852d4752b2fd4  ascend_diffrast-0.7.1.tar.gz
    2f458458b22fb6f8ed00485391d9caa8fb3fa4ac142da385bfe6bcb4abcfe93d  ascend_diffrast-0.7.1.zip
