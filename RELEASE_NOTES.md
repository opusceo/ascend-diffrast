# Ascend-DiffRast 0.8.0 · Native wheel for Ascend 910C

Install the prebuilt extension without a compiler. The wheel was tested on one Ascend 910C A3 with Ubuntu 20.04.5 aarch64, glibc 2.31, CPython 3.11.4, CANN 9.0.0, torch 2.7.1+cpu and torch_npu 2.7.1.post4 (C++11 ABI enabled). The wheel tag does not identify the CANN or torch ABI. Other configurations remain unqualified.

Use a clean environment with this runtime already installed. Source your CANN `set_env.sh` and download the wheel from [GitHub](https://github.com/opusceo/ascend-diffrast/releases/tag/v0.8.0) or [AtomGit](https://atomgit.com/gcw_NydHJIdP/ascend-diffrast/releases/tag/v0.8.0). Run the following in the download directory. The self-test uses the NPU.

## 昇腾 910C 原生安装包

本版提供预编译 wheel，无需本地编译。已验证的环境为单卡昇腾 910C A3、Ubuntu 20.04.5 aarch64、glibc 2.31、CPython 3.11.4、CANN 9.0.0、torch 2.7.1+cpu 和 torch_npu 2.7.1.post4（启用 C++11 ABI）。wheel 标签无法区分 CANN 和 torch ABI，其他环境尚未验证。

请在已安装上述运行时的干净环境中加载 CANN 的 `set_env.sh`，从 [GitHub](https://github.com/opusceo/ascend-diffrast/releases/tag/v0.8.0) 或 [AtomGit](https://atomgit.com/gcw_NydHJIdP/ascend-diffrast/releases/tag/v0.8.0) 下载 wheel，在下载目录执行以下命令。自检会使用 NPU。

```bash
set -e
wheel=ascend_diffrast-0.8.0-cp311-cp311-linux_aarch64.whl
echo "f43f14d78df578e4e98a8c442612fa3f929fb2cb9bbffd6e89414f76b0aeabd0  $wheel" | sha256sum -c -
PYTHONNOUSERSITE=1 python -m pip install --no-deps --no-index --only-binary=:all: "./$wheel"
ascend-diffrast doctor --self-test
```

## Validation · 验证结果

All 11 qualification scenarios passed, including clean installation, forward and backward checks, 49 native tests with 39 reference combinations, direct GGX, batch IBL and reinstallation. The default backend remains v03. No unexpected compilation occurred. Python 3.12 received CPU packaging checks only.

全部 11 项验证通过，包括干净安装、前向和反向检查、49 项原生测试（含 39 组参考组合）、直接 GGX、批量 IBL 以及重新安装。默认后端仍为 v03，未发生意外编译。Python 3.12 仅通过 CPU 打包检查。

## Files · 文件

The release includes the wheel, its frozen source tarball, `compatibility.json`, CycloneDX `sbom.cdx.json` and `SHA256SUMS`. Run `sha256sum -c SHA256SUMS` with all four files present. The source tarball retains pre-release documentation. Use these notes for the released wheel. Automatic tag snapshots have different hashes. No runtime libraries are bundled. To roll back, remove the package with `python -m pip uninstall ascend-diffrast` and follow the v0.7.1 source installation instructions.

本次发布包含 wheel、冻结的源码包、兼容性配置、CycloneDX 软件物料清单和 SHA256SUMS。下载全部四个文件后可执行 `sha256sum -c SHA256SUMS`。源码包保留了发布前的文档，安装 wheel 请以本说明为准。平台自动生成的源码快照哈希值不同。运行时库需另行安装。回退时先执行 `python -m pip uninstall ascend-diffrast`，再按 v0.7.1 的源码安装说明操作。
