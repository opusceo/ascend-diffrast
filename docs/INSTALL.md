# Installation and support envelope / 安装与支持范围

| Component | Qualification target | Evidence scope |
|---|---|---|
| Hardware | Ascend 910C A3, Ascend910_9362 | One card exposing two logical devices. Single-device operation |
| Operating system | Ubuntu 20.04.5 LTS, Linux aarch64 | Observed host image, npu-smi 25.5.5 |
| Runtime | CANN 9.0.0, Python 3.11.4 | Source build, CPython 3.11 ABI |
| Framework | torch 2.7.1+cpu with torch_npu 2.7.1.post4 | NPU execution through torch_npu |
| Build | CMake 3.20.5, pybind11 3.1.0, setuptools 65.5.0, wheel 0.48.0 | Preinstall with the matching framework |
| Other hosts | Python 3.12 packaging checks | No native support claim for another ABI, accelerator or OS |

Use a trusted source archive and verify SHA-256 against the independently supplied release manifest. Extract it into an empty directory. Use a clean Python installation with the vendor stack above. Install NumPy for reference tests, Pillow for previews and trimesh for mesh export. Set CANN_ROOT to your local toolkit directory. From the extracted root run

```bash
source "$CANN_ROOT/set_env.sh"
export ASCEND_HOME_PATH="$CANN_ROOT" SOC_VERSION=Ascend910_9362 MAX_JOBS=4
unset ASCEND_DIFFRAST_SKIP_NATIVE_BUILD
python -m pip install --no-build-isolation --no-deps .
python -m pip check
python -c 'import torch, torch_npu, ascend_diffrast as dr; from ascend_diffrast import _ascend_diffrast_c as ext; print(dr.__version__, ext.__file__, torch.npu.get_device_name(0))'
python tests/wave5_npu_preflight.py --output preflight.json
```

The build imports the preinstalled framework to determine C++ ABI and library paths. Do not copy a compiled extension from another Python, toolkit or device. A packaging-only install with native compilation disabled cannot execute kernels. Use an unoptimized Python interpreter for tests. The native suite includes a large atlas and needs adequate free HBM.

## Limits

- Python 3.10 is no longer supported. Rebuild and rerun boundary-sensitive fits after upgrading. Intermediate values can change at NPOT texel centres and wrap seams. UV derivatives at exactly discontinuous points are one-sided.
- Rasterization and interpolation require positive H×W divisible by 64. Rasterizer backward and dense AA accept at most 32 triangles. Dense AA requires width divisible by 64 and at most 1024. Fused workspaces support one image and one outstanding forward. Use a separate workspace for interleaved calls.
- Bilinear texture kernels require sample counts divisible by eight and 32 blocks. Sparse AA also uses 32 blocks. Its edge capacity scales with image size. Account for extra memory before increasing resolution.
- v05 allocates a private workspace per forward. Graph capture is unsupported for this path. Reusing the user-visible cache does not guarantee reuse of v05 scratch memory.
- A previous native build failed the extended NPOT texture-gradient gate. This source changes complementary weights. Require a passing strict report for the exact build. Two outstanding experimental reconstruction replays provide no evidence of production parity.

中文说明：请在全新的目录中校验并解压源码包，使用与上表匹配的工具链。Python 3.10 不再受支持。升级后必须重新编译并复测边界输入。预检不允许跳过测试。融合工作区一次仅支持一张图像以及一个待反传的前向结果。v05 每次前向独立分配工作区，不支持图捕获。旧版在非二次幂纹理的梯度测试中出现失败，必须以当前构建的原生测试报告为准。
