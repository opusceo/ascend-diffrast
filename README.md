# Ascend-DiffRast 0.8.1

[中文](README_zh.md) · [Installation](docs/INSTALL.md) · [Migration](docs/MIGRATION_NVDIFFRAST.md) · [Benchmarks](docs/BENCHMARKS.md) · [Changes](CHANGELOG.md)

Differentiable rendering for Huawei Ascend. Ascend C kernels implement rasterization, attribute interpolation, antialiasing and texture sampling. PyTorch autograd connects these operations to optimization. The package also provides direct GGX shading, image-based lighting and an adjoint initializer for multi-view baking.

## Install the native wheel

[GitHub release](https://github.com/opusceo/ascend-diffrast/releases/tag/v0.8.1) · [AtomGit release](https://atomgit.com/gcw_NydHJIdP/ascend-diffrast/releases/tag/v0.8.1)

Download the wheel for Linux aarch64 and CPython 3.11. The tested stack is Ascend 910C A3, CANN 9.0.0, Python 3.11.4, torch 2.7.1+cpu and torch_npu 2.7.1.post4. Check the [runtime profile](docs/INSTALL.md) first. Load CANN's `set_env.sh` in a clean environment with these dependencies installed, then run in the download directory. The self-test uses the NPU.

```bash
set -e
wheel=ascend_diffrast-0.8.1-cp311-cp311-linux_aarch64.whl
echo "779c27ec4fca5c266ef36a01ca75cd8b0afde3ba8109779a2451d8579e9dc4a7  $wheel" | sha256sum -c -
PYTHONNOUSERSITE=1 python -m pip install --no-deps --no-index --only-binary=:all: "./$wheel"
ascend-diffrast doctor --self-test
```

See [release notes](RELEASE_NOTES.md) for validation and rollback, or [build from source](docs/INSTALL.md#preinstalled-build-requirements).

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

| Backend | Operators | Supported configuration | `NPUGraph` capture |
|---|---|---|---|
| `v03` (default) | `trilinear_texture`, `trilinear_forward`, `trilinear_backward`, `interpolate_trilinear` | `channels == 3`, `storage_dtype="fp32"` | Not supported |
| `v04` | `trilinear_texture`, `trilinear_forward`, `trilinear_backward`, `interpolate_trilinear` | `channels == 3`, `storage_dtype="fp32"`, `fine_tiles <= 8192` | Supported with `TrilinearV04PlanCache` |
| `v05` | `trilinear_texture` only | General `channels >= 1`, `fp32`/`bf16`/`fp16`, any `fine_tiles` | Rejected (`RuntimeError`) |
| `auto` | `trilinear_texture` only | Deterministic selection between `v04` and `v05` (no sync, no tuning) | Rejected if resolved to `v05` |

**Breaking change (0.8.0 → 0.8.1):** explicit `backend="v04"` no longer redirects unsupported inputs (`channels != 3`, non-`fp32` `storage_dtype`, or `fine_tiles > 8192`) to `v05`. It raises `ValueError` with the concrete reasons before any native call. Low-level `trilinear_forward`, `trilinear_backward`, and `interpolate_trilinear` reject `v05` and `auto` (use `trilinear_texture`).

To inspect which backend `auto` chooses without changing return types or global state:

```python
from ascend_diffrast.mipmap import resolve_trilinear_backend

chosen = resolve_trilinear_backend(
    h=tex.shape[1], w=tex.shape[2], channels=tex.shape[0],
    coarse_budget_bytes=81920, backend="auto", storage_dtype_id=0,
)
# -> "v04" or "v05"
```

Migration from 0.8.0:

```python
# 0.8.0 (silently redirected v04 -> v05):
rgb = dr.trilinear_texture(tex_4ch, uv, rast, lod=lod, backend="v04")

# 0.8.1 (explicit v05 or deterministic auto):
rgb = dr.trilinear_texture(tex_4ch, uv, rast, lod=lod, backend="v05")
rgb = dr.trilinear_texture(tex_4ch, uv, rast, lod=lod, backend="auto")
```

`set_trilinear_backend(...)` accepts only concrete backends (`"v03"`, `"v04"`, `"v05"`). Use finite tensors on one NPU and the same stream for a `v05` forward and its backward. The experimental robust material fitting study is outside the public API. This release does not promise robustness to exposure shifts, noise or outliers.

Apache-2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [security guidance](SECURITY.md).
