# Installation and support envelope / 安装与支持范围

## Native wheel / 原生 wheel

[Download and verify the wheel / 下载并校验 wheel](../RELEASE_NOTES.md). Use the runtime below with glibc 2.31 and the C++11 ABI enabled. The source-build instructions are optional. 请使用下表中的运行环境、glibc 2.31 和启用 C++11 ABI 的框架。安装 wheel 无需编译。

| Component | Qualification target | Evidence scope |
|---|---|---|
| Hardware | Ascend 910C A3, Ascend910_9362 | One card, single-device operation verified in 0.8.0 |
| Operating system | Ubuntu 20.04.5 LTS, Linux aarch64 | Observed host image, npu-smi 25.5.5 |
| Runtime | CANN 9.0.0, Python 3.11.4 | Native wheel, CPython 3.11 ABI |
| Framework | torch 2.7.1+cpu with torch_npu 2.7.1.post4 | NPU execution through torch_npu |
| Source build only | CMake 3.20.5, pybind11 3.1.0, setuptools 65.5.0, wheel 0.48.0 | Observed tools, not needed to install the wheel |
| Installer | pip 26.3 | Observed on the qualified host |
| Other hosts | Python 3.12 packaging checks | No native support claim for another ABI, accelerator or OS |

## Preinstalled build requirements

The native build queries the framework that is already installed and links against
the CANN toolkit of the host. These packages are **not** declared in
`[build-system].requires`, because an isolated build environment cannot provide
them:

- `torch` and `torch_npu` of the supported versions,
- `pybind11`,
- CMake and a C++17 compiler,
- the CANN toolkit, with `ASCEND_HOME_PATH` pointing at it.

`setup.py` checks that the three Python packages are importable before CMake
starts and names the missing ones. Runtime dependencies (`torch`, `torch-npu`)
are declared in `[project].dependencies`; test and baking extras are declared
in `[project].optional-dependencies]`. `tqdm` is not a dependency of this
project in any phase.

## Build isolation is not used

Install from the unpacked, hash-verified archive with:

```bash
source "$CANN_ROOT/set_env.sh"
export ASCEND_HOME_PATH="$CANN_ROOT" SOC_VERSION=Ascend910_9362 MAX_JOBS=4
unset ASCEND_DIFFRAST_SKIP_NATIVE_BUILD
python -m pip install --no-build-isolation --no-deps .
python -m pip check
python -c 'import torch, torch_npu, ascend_diffrast as dr; from ascend_diffrast import _ascend_diffrast_c as ext; print(dr.__version__, ext.__file__, torch.npu.get_device_name(0))'
python tests/wave5_npu_preflight.py --output preflight.json
```

`--no-build-isolation` is required: with isolation pip would build in a fresh
environment that has no `torch`, `torch_npu`, `pybind11` or CANN, and the
native extension could not be produced. The build then runs inside your
environment, which is why no user-site packages, no account-specific paths and
no symlinks into a home directory are used; `PYTHONNOUSERSITE=1` is
recommended. A packaging-only install with
`ASCEND_DIFFRAST_SKIP_NATIVE_BUILD=1` produces metadata and pure-Python
modules only and cannot execute kernels.

Use a trusted source archive and verify SHA-256 against the independently
supplied release manifest. Extract it into an empty directory and install from
there, not from a development checkout. Install NumPy for reference tests,
Pillow for previews and trimesh for mesh export.

## Third-party egg_info plugins

While preparing metadata, setuptools loads every installed
`egg_info.writers` entry point. A third-party plugin whose own imports fail
(for example because one of its dependencies is missing) would otherwise abort
this build, even though this project registers no writers. `setup.py` therefore
runs `egg_info` through a guarded command:

| `ASCEND_DIFFRAST_EGG_INFO_WRITERS` | Behaviour |
|---|---|
| `tolerate` (default) | A foreign writer that fails to import is skipped with a warning on stderr. A foreign writer that imports still runs. Writers shipped by setuptools are never touched |
| `ignore` | Every foreign writer is skipped and listed on stderr. Used when building the reviewed source archive, so the archive never depends on host plugins |
| `error` | No guard. A broken foreign plugin fails the build, as it did before |

The substitution applies only while this project's `egg_info` command runs and
only to the `egg_info.writers` group; nothing else in the process is changed.
The reviewed source archive is built with `ignore`, so its members never depend
on the plugins of the build host.

## Diagnosing an installation

`ascend-diffrast doctor` reports what is missing and what to do about it. It
works even when `torch`, `torch_npu` or the compiled extension are absent,
because the command itself imports nothing but the standard library; every
check that needs `torch` or the extension runs in a separate interpreter.

```bash
ascend-diffrast doctor            # human readable report
ascend-diffrast doctor --json     # machine readable, schema ascend-diffrast.doctor/1
```

By default the command is **passive**. It reads installed distribution
metadata, the ELF headers of the extension and the output of `npu-smi info`.
It never creates an NPU context, never allocates a device tensor and never
launches a kernel. Two active steps exist and must be requested explicitly:

| Option | Effect |
|---|---|
| `--device-test` | Allocates a tensor on `npu:0` and launches a trivial kernel |
| `--self-test` | Runs `ascend_diffrast.self_test()` against the native kernels |
| `--timeout SECONDS` | Time limit of every subprocess probe (default 120; must be a positive finite number) |

Exit codes:

| Code | Meaning |
|---|---|
| 0 | Everything is in order |
| 1 | Missing runtime: `torch`, `torch_npu`, CANN, `npu-smi`, or a version mismatch |
| 2 | ABI mismatch |
| 3 | Missing library |
| 4 | Device unavailable |
| 5 | `self_test` failed |
| 64 | Invalid arguments |

An unfinished import probe also returns 3. The summary then says that the probe
timed out, so this code is not by itself a proof that a library is missing.

The command reports every check, and the exit code is the code of the first
failing check in a fixed causal order, so it points at the deepest cause rather
than at the last symptom. A check that cannot run because a dependency is
missing is reported as `SKIP`; a check whose tool is unavailable, for example
`readelf`, is reported as `UNKNOWN`. Neither changes the exit code. Warnings, for
example a `torch` version that differs from the declared pin, do not change it
either: the extension load and ABI checks are authoritative for a given
installation. The text report prints the original error of a check on its own
line, for example the original `ImportError` of the compiled extension, so the
human readable output is actionable without the JSON document.

## Verifying the native kernels

`dr.self_test()` renders a small fixed scene with the compiled kernels and
compares the forward and the backward pass against a float64 CPU reference that
mirrors the semantics of `cpu_oracle_test.cpp`. The position gradient is
additionally compared with central finite differences of the reference loss.

```python
import ascend_diffrast as dr

report = dr.self_test()
print(report["ok"], report["forward"], report["backward"])
```

Tolerances follow the qualified release candidate: forward `L∞ <= 1e-5`,
backward relative `<= 1e-4` and absolute `<= 1e-6` where the reference is close
to zero. The function raises `NativeExtensionUnavailable` when the extension is
not installed and returns a report with `ok == False` on a numerical failure, so
that `ascend-diffrast doctor --self-test` can map it to exit code 5. It accepts
`device`, `block_dim`, `seed` and `check_finite_difference` as keyword arguments.
## Limits

- Python 3.10 is no longer supported. Rebuild and rerun boundary-sensitive fits after upgrading. Intermediate values can change at NPOT texel centres and wrap seams. UV derivatives at exactly discontinuous points are one-sided.
- Rasterization and interpolation require positive H×W divisible by 64. Rasterizer backward and dense AA accept at most 32 triangles. Dense AA requires width divisible by 64 and at most 1024. Fused workspaces support one image and one outstanding forward. Use a separate workspace for interleaved calls.
- Bilinear texture kernels require sample counts divisible by eight and 32 blocks. Sparse AA also uses 32 blocks. Its edge capacity scales with image size. Account for extra memory before increasing resolution.
- v05 allocates a private workspace per forward. Graph capture is unsupported for this path. Reusing the user-visible cache does not guarantee reuse of v05 scratch memory.
- A previous native build failed the extended NPOT texture-gradient gate. This source changes complementary weights. Require a passing strict report for the exact build. Two outstanding experimental reconstruction replays provide no evidence of production parity.
- Importing the package successfully does not prove that the native extension works. Check `dr.NATIVE_EXTENSION_AVAILABLE`, run `ascend-diffrast doctor` and run the native preflight on the device.

## 中文说明

本节与上面的英文说明逐项对应；如有歧义，以英文为准。使用与上表匹配的工具链。

**预装的构建依赖。** 原生构建会查询已安装的框架并链接宿主机的 CANN 工具链，因此
`torch`、`torch_npu`、`pybind11`、CMake、C++17 编译器和 CANN 工具链必须预先安装，
并且**不**写入 `[build-system].requires`：隔离构建环境无法提供它们。`setup.py` 会在
CMake 启动前检查这三个 Python 包，并指出缺少哪一个。运行时依赖声明在
`[project].dependencies`，测试与烘焙可选依赖声明在 `[project].optional-dependencies]`。
本项目在任何阶段都不依赖 `tqdm`。

**不使用构建隔离。** 请在全新的目录中校验并解压源码包，并从解压目录安装，不要在开发
检出目录中安装。使用与上表匹配的工具链，并执行：

```bash
source "$CANN_ROOT/set_env.sh"
export ASCEND_HOME_PATH="$CANN_ROOT" SOC_VERSION=Ascend910_9362 MAX_JOBS=4
unset ASCEND_DIFFRAST_SKIP_NATIVE_BUILD
python -m pip install --no-build-isolation --no-deps .
python -m pip check
python -c 'import torch, torch_npu, ascend_diffrast as dr; from ascend_diffrast import _ascend_diffrast_c as ext; print(dr.__version__, ext.__file__, torch.npu.get_device_name(0))'
python tests/wave5_npu_preflight.py --output preflight.json
```

必须使用 `--no-build-isolation`：启用隔离时 pip 会在一个没有 `torch`、`torch_npu`、
`pybind11` 和 CANN 的全新环境中构建，原生扩展无法生成。构建因此在当前环境中进行，
不使用 user-site、不使用特定账户路径，也不创建指向主目录的符号链接；建议设置
`PYTHONNOUSERSITE=1`。设置 `ASCEND_DIFFRAST_SKIP_NATIVE_BUILD=1` 只能得到元数据和纯
Python 模块的打包安装，不能执行算子。

请使用可信的源码包，并根据独立提供的发布清单校验 SHA-256。将其解压到空目录并从该目录
安装。参考测试需要 NumPy，预览需要 Pillow，网格导出需要 trimesh。

**第三方 egg_info 插件。** setuptools 在生成元数据时会加载环境中所有
`egg_info.writers` 入口点。第三方插件如果自身导入失败（例如缺少其依赖），会导致本项目
构建失败，而本项目并不注册任何 writer。`setup.py` 因此使用受保护的 `egg_info` 命令：

| `ASCEND_DIFFRAST_EGG_INFO_WRITERS` | 行为 |
|---|---|
| `tolerate`（默认） | 导入失败的第三方 writer 被跳过，并在标准错误输出警告；导入成功的第三方 writer 照常运行；setuptools 自带的 writer 完全不受影响 |
| `ignore` | 跳过全部第三方 writer 并在标准错误输出列出。构建受控源码包时使用，保证归档内容不依赖宿主机插件 |
| `error` | 不启用保护，行为与修复前一致，损坏的插件会使构建失败 |

该替换仅在本项目的 `egg_info` 命令运行期间生效，且只影响 `egg_info.writers` 组，不改变
进程中的其他任何状态。

**诊断安装。** `ascend-diffrast doctor` 会报告缺少什么以及如何修复。即使缺少 `torch`、
`torch_npu` 或已编译的扩展，该命令也能运行，因为命令本身只导入标准库；所有需要 `torch`
或扩展的检查都在独立的解释器进程中执行。

```bash
ascend-diffrast doctor            # 人类可读的报告
ascend-diffrast doctor --json     # 机器可读，schema 为 ascend-diffrast.doctor/1
```

默认情况下该命令是**被动的**：它只读取已安装的分发元数据、扩展的 ELF 头以及 `npu-smi info`
的输出，从不创建 NPU 上下文、从不在设备上分配张量，也从不启动算子。两个主动步骤必须显式
请求：

| 选项 | 作用 |
|---|---|
| `--device-test` | 在 `npu:0` 上分配张量并启动一个简单算子 |
| `--self-test` | 针对原生算子运行 `ascend_diffrast.self_test()` |
| `--timeout SECONDS` | 每个子进程探测的超时时间（默认 120；必须是正的有限数） |

退出码：

| 码 | 含义 |
|---|---|
| 0 | 一切正常 |
| 1 | 缺少运行时：`torch`、`torch_npu`、CANN、`npu-smi` 或版本不一致 |
| 2 | ABI 不匹配 |
| 3 | 缺少库 |
| 4 | 设备不可用 |
| 5 | `self_test` 失败 |
| 64 | 参数错误 |

未完成的导入探测同样返回 3。此时摘要会写明探测超时，因此该退出码本身并不证明缺少库。

命令会报告每一项检查，退出码取固定因果顺序中第一个失败检查的码，因此指向最深层的原因，
而不是最后出现的症状。因依赖缺失而无法运行的检查标记为 `SKIP`；因工具不可用（例如
`readelf`）而无法运行的检查标记为 `UNKNOWN`；两者都不影响退出码。警告（例如 `torch` 版本与
声明的 pin 不一致）同样不影响退出码：对某个具体安装而言，扩展加载与 ABI 检查才是权威。
文本报告会单独打印检查的原始错误（例如已编译扩展的原始 `ImportError`），因此不查看 JSON
文档也能直接定位问题。

**验证原生算子。** `dr.self_test()` 用已编译的算子渲染一个固定的小场景，并把前向与反向
结果与一份 float64 CPU 参考实现比较，该参考实现与 `cpu_oracle_test.cpp` 的语义一致。位置
梯度还会额外与参考损失的中心有限差分比较。

```python
import ascend_diffrast as dr

report = dr.self_test()
print(report["ok"], report["forward"], report["backward"])
```

容差沿用已通过验证的候选版本：前向 `L∞ <= 1e-5`；反向在参考值接近零处使用绝对容差
`<= 1e-6`，其余使用相对容差 `<= 1e-4`。扩展未安装时该函数抛出
`NativeExtensionUnavailable`；数值失败时返回 `ok == False` 的报告，因此
`ascend-diffrast doctor --self-test` 可以把它映射为退出码 5。该函数接受 `device`、
`block_dim`、`seed` 和 `check_finite_difference` 作为关键字参数。
**限制。**

- Python 3.10 不再受支持。升级后必须重新编译，并重新运行对边界敏感的拟合测试。在非二次幂
  （NPOT）纹素中心以及环绕接缝处，中间值可能发生变化。恰好位于不连续点上的 UV 导数是单侧的。
- 光栅化与插值要求 H×W 为正且能被 64 整除。光栅化器反向与稠密抗锯齿最多接受 32 个三角形。
  稠密抗锯齿要求宽度能被 64 整除且不超过 1024。融合工作区一次仅支持一张图像以及一个待反传的
  前向结果。交错调用请使用独立的工作区。
- 双线性纹理算子要求采样数能被 8 整除且为 32 个块。稀疏抗锯齿同样使用 32 个块，其边缘容量
  随图像尺寸增长。提高分辨率前请先核算额外显存。
- v05 每次前向都会分配私有工作区，不支持图捕获。复用用户可见的缓存并不保证复用 v05 的临时内存。
- 此前的一次原生构建在扩展的 NPOT 纹理梯度门控中失败。本源码改动了互补权重。要求针对该确切
  构建提供通过的严格报告。两次仍在进行的实验性重建回放不能作为生产一致性的证据。
- 仅成功导入 Python 包不能证明原生扩展可用。请检查 `dr.NATIVE_EXTENSION_AVAILABLE`，运行
  `ascend-diffrast doctor`，并在设备上运行原生预检。
