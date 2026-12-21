# Ascend-DiffRast 0.7.1

[中文](README_zh.md) · [Installation](docs/INSTALL.md) · [Migration](docs/MIGRATION_NVDIFFRAST.md) · [Benchmarks](docs/BENCHMARKS.md) · [Changes](CHANGELOG.md)

Differentiable rendering for Huawei Ascend. Ascend C kernels implement rasterization, attribute interpolation, antialiasing and texture sampling. PyTorch autograd connects these operations to optimization. The package also provides direct GGX shading, image-based lighting and an adjoint initializer for multi-view baking.

**Source release. [Verified archives](https://github.com/opusceo/ascend-diffrast/releases/tag/v0.7.1) · Ascend 910C, CANN 9.0.0, CPython 3.11.4.** Native operators require an Ascend NPU. Import alone does not test the extension. See [validation and limitations](docs/INSTALL.md) before upgrading. No CUDA code or third-party renderer binaries are bundled.

## Installing

Install from the hash-verified source archive with the preinstalled stack listed in [docs/INSTALL.md](docs/INSTALL.md):

```bash
python -m pip install --no-build-isolation --no-deps .
```

Build isolation is not used, because the build needs the preinstalled `torch`, `torch_npu`, `pybind11` and CANN toolkit. A third-party `egg_info.writers` plugin that fails to import no longer aborts the build; a plugin that imports still runs. See `ASCEND_DIFFRAST_EGG_INFO_WRITERS` in [docs/INSTALL.md](docs/INSTALL.md).

## Checking the installation

```bash
ascend-diffrast doctor            # passive report, exit code says what is missing
ascend-diffrast doctor --json     # machine readable
ascend-diffrast doctor --self-test  # also run dr.self_test() on the native kernels
```

The command works even without `torch`, `torch_npu` or the compiled extension, and the default run never initialises the NPU. Exit codes: `0` all good, `1` missing runtime, `2` ABI mismatch, `3` missing library, `4` device unavailable, `5` `self_test` failed, `64` invalid arguments. See [docs/INSTALL.md](docs/INSTALL.md).

## Sample a texture and differentiate it

After installing from source, run this example on the target device.

```python
import torch
import torch_npu
import ascend_diffrast as dr

if not dr.NATIVE_EXTENSION_AVAILABLE:
    raise RuntimeError("Build the Ascend C extension first")
torch.manual_seed(7019)
tex = torch.rand(3, 33, 65, device="npu:0", requires_grad=True)
uv = torch.rand(2, 64, device="npu:0")
rast = torch.ones(4, 64, device="npu:0")
lod = torch.full((64,), 0.25, device="npu:0")
rgb = dr.trilinear_texture(tex, uv, rast, lod=lod, backend="v05")
rgb.square().mean().backward()
print(rgb.shape, torch.isfinite(tex.grad).all().item())
```

The example uses a planar RGB texture and 64 covered samples. The last raster row contains one-based triangle IDs. Zero means background. For a full application, see [inverse texturing](examples/quickstart_v03.py) and [material baking](examples/pbr_bake_v06.py).

## Choosing a backend

| Path | Intended use |
|---|---|
| v03 (default) | RGB FP32, including existing applications |
| v04 | RGB sampling with a versioned cache. Large plans may select v05 internally |
| v05 | Explicit eager `trilinear_texture` for general channels and reduced storage precision |

Use finite tensors on one NPU. Use the same stream for a v05 forward and its backward. Packed low-level and fused interpolation calls reject explicit v05. The experimental robust material fitting study is outside the public API. The candidate does not promise robustness to exposure shifts, noise or outliers.

Apache-2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [security guidance](SECURITY.md).
