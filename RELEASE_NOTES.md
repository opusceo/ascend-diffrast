# Ascend-DiffRast 0.7.0 · source release

## GitHub

This release adds GGX shading, image-based lighting and adjoint initialization for material baking. It revises NPOT sampler weights, protects autograd state across forward calls and validates native buffer layouts before dispatch. The source archive includes a strict device test inventory and a reproducible direct-lighting benchmark.

Requires Python 3.11+, CANN 9.0.0 and a matching Ascend 910C framework stack. Rebuild from source and review [migration](docs/MIGRATION_NVDIFFRAST.md) and [limits](docs/INSTALL.md). No prebuilt wheel. No experimental reconstruction quality claims. Verify the archive against SHA256SUMS before installing.

## AtomGit

本版本新增 GGX 着色、基于图像的光照和材质烘焙伴随初始化，修正非二次幂纹理的互补权重，加强自动微分状态隔离和原生缓冲区检查。源码包包含完整的设备预检清单和可复现的直接光照基准。

需要 Python 3.11 及以上版本、CANN 9.0.0 和匹配的昇腾 910C 软件栈。请核对 SHA256SUMS 后从源码重新编译，阅读[迁移指南](docs/MIGRATION_NVDIFFRAST_zh.md)和[限制](docs/INSTALL.md)。不提供预编译 wheel，不包含实验性鲁棒重建算法。

## Ascend 910C · CANN 9.0.0 · Python 3.11.4

The published tarball passed all 49 native tests without skips, 39 reference-vector checks (13 inputs across three budgets), direct GGX and batched IBL. The archive retains its original candidate labels to preserve the tested bytes. Rebuild the extension after upgrading. Default sampler: v03.

发布的 tar.gz 源码包通过全部 49 项原生测试（无跳过）、39 项参考向量检查、GGX 直接光照和批量 IBL 测试。为保持校验值不变，压缩包内保留候选版标记。升级后请重新编译扩展。默认采样后端为 v03。

[Download the tested source archive](https://github.com/opusceo/ascend-diffrast/releases/download/v0.7.0/ascend_diffrast-0.7.0.tar.gz) · [SHA256SUMS](https://github.com/opusceo/ascend-diffrast/releases/download/v0.7.0/SHA256SUMS)

```text
17d084b5bd76f0dd5982303f8731b411548a4515ed3f88c91e0903ede2854649  ascend_diffrast-0.7.0.tar.gz
```
