"""Setuptools + CMake build script for ascend_diffrast (Ascend C + pybind11 + torch_npu).

Build isolation is intentionally not supported for the native build: the CMake
step queries the preinstalled torch, torch_npu and pybind11 packages and links
against the CANN toolkit of the host. Because the build therefore runs inside
the caller's environment, any third-party distribution that registers an
``egg_info.writers`` entry point is loaded while setuptools prepares metadata.
A foreign writer whose own imports fail would abort this project's build even
though this project declares no writers of its own.

``GuardedEggInfo`` bounds that exposure without touching process-wide state:

* the substitution of the metadata module happens only while this project's
  ``egg_info`` command runs, and is undone afterwards;
* only the ``egg_info.writers`` group is affected, every other group is passed
  through unchanged;
* writers shipped by setuptools are never wrapped, so generated metadata is
  unchanged;
* a foreign writer that imports successfully still runs, a foreign writer that
  fails to import is skipped with a warning on stderr.

The policy is selected with ``ASCEND_DIFFRAST_EGG_INFO_WRITERS``:

``tolerate`` (default)
    Skip a foreign writer only when loading it raises; run everything else.
``ignore``
    Skip every foreign writer. Used when building the reviewed source archive
    so that the archive never depends on host plugins.
``error``
    No guard at all: nothing is substituted, so foreign writers are loaded
    exactly as setuptools loads them and a broken foreign plugin fails the
    build. Legacy behaviour, useful to reproduce the original failure on purpose.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.egg_info import egg_info as _egg_info


SKIP_NATIVE_ENV = "ASCEND_DIFFRAST_SKIP_NATIVE_BUILD"
WRITER_POLICY_ENV = "ASCEND_DIFFRAST_EGG_INFO_WRITERS"
WRITER_POLICIES = ("tolerate", "ignore", "error")
WRITER_GROUP = "egg_info.writers"
PREINSTALLED_MODULES = ("torch", "torch_npu", "pybind11")
PREINSTALLED_DISTRIBUTIONS = ("setuptools", "wheel", "pip", "torch", "torch_npu", "pybind11")

_reported_policy = False


def project_version() -> str:
    """Single source of the package version: ``pyproject.toml``."""
    data = tomllib.loads(Path(__file__).with_name("pyproject.toml").read_text(encoding="utf-8"))
    version = data["project"]["version"]
    if not isinstance(version, str) or not version:
        raise RuntimeError("pyproject.toml does not declare project.version")
    return version


def _skip_native_build() -> bool:
    value = os.environ.get(SKIP_NATIVE_ENV, "").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _warn(message: str) -> None:
    print(f"ascend_diffrast build: {message}", file=sys.stderr)


def _distribution_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except Exception:  # noqa: BLE001 - a missing distribution must not break the build
        return "unknown"


def _writer_policy() -> str:
    value = os.environ.get(WRITER_POLICY_ENV, "tolerate").strip().lower()
    if value not in WRITER_POLICIES:
        raise RuntimeError(
            f"{WRITER_POLICY_ENV}={value!r} is not supported; "
            f"use one of: {', '.join(WRITER_POLICIES)}"
        )
    return value


def _distribution_name(entry_point) -> str:
    """Best-effort distribution name that provides an entry point."""
    dist = getattr(entry_point, "dist", None)
    if dist is None:
        return ""
    try:
        name = dist.metadata["Name"]
    except Exception:  # noqa: BLE001 - metadata shape varies across versions
        name = getattr(dist, "name", None)
    return (name or "").strip().lower().replace("_", "-")


def _is_foreign(entry_point) -> bool:
    """A writer is foreign unless setuptools itself provides it."""
    return _distribution_name(entry_point) != "setuptools"


def _skip_writer(cmd, basename, filename) -> None:
    """Stand-in for a foreign writer that could not be loaded."""
    return None


class _ForeignWriter:
    """Foreign entry point that survives a failing import under ``tolerate``."""

    def __init__(self, entry_point) -> None:
        self._entry_point = entry_point

    def __getattr__(self, item):
        return getattr(self._entry_point, item)

    def load(self):
        try:
            return self._entry_point.load()
        except Exception as exc:  # noqa: BLE001 - a foreign plugin decides what it raises
            _warn(
                f"skipping foreign {WRITER_GROUP} entry point "
                f"{self._entry_point.name}={self._entry_point.value} "
                f"because loading it failed: {type(exc).__name__}: {exc}"
            )
            return _skip_writer


class _MetadataProxy:
    """Delegating view of the metadata module with a filtered writers group."""

    def __init__(self, module, policy: str, state: "_GuardState") -> None:
        self._module = module
        self._policy = policy
        self._state = state

    def __getattr__(self, item):
        return getattr(self._module, item)

    def entry_points(self, *args, **kwargs):
        # Positional calls are delegated untouched; the behavioural self-check
        # in GuardedEggInfo reports when setuptools never asked for the group.
        entry_points = self._module.entry_points(*args, **kwargs)
        if kwargs.get("group") != WRITER_GROUP or self._policy == "error":
            return entry_points
        self._state.queried = True
        kept = []
        dropped = []
        for entry_point in entry_points:
            if not _is_foreign(entry_point):
                kept.append(entry_point)
            elif self._policy == "ignore":
                dropped.append(entry_point)
            else:
                kept.append(_ForeignWriter(entry_point))
        if dropped:
            _warn(
                f"ignoring foreign {WRITER_GROUP} entry points: "
                + ", ".join(sorted(f"{ep.name}={ep.value}" for ep in dropped))
            )
        return kept


class _GuardState:
    """Records what the guard actually did during one egg_info run."""

    def __init__(self) -> None:
        self.installed = False
        self.queried = False


@contextlib.contextmanager
def _guarded_metadata(policy: str):
    """Apply the writer policy only while the caller's egg_info command runs."""
    state = _GuardState()
    if policy == "error":
        # Legacy behaviour: nothing is substituted, so setuptools loads foreign
        # writers exactly as it does by default and a broken one fails the build.
        yield state
        return
    module = importlib.import_module("setuptools.command.egg_info")
    original = getattr(module, "metadata", None)
    if original is None or not hasattr(original, "entry_points"):
        message = (
            "cannot install the foreign egg_info writer guard: "
            "setuptools.command.egg_info exposes no metadata module"
        )
        if policy == "ignore":
            raise RuntimeError(message)
        _warn(message + "; foreign writers are unguarded")
        yield state
        return
    module.metadata = _MetadataProxy(original, policy, state)
    state.installed = True
    try:
        yield state
    finally:
        module.metadata = original


class GuardedEggInfo(_egg_info):
    """egg_info command that bounds the influence of foreign writers."""

    def run(self) -> None:
        global _reported_policy
        policy = _writer_policy()
        with _guarded_metadata(policy) as state:
            if not _reported_policy:
                _reported_policy = True
                _warn(
                    f"foreign {WRITER_GROUP} policy={policy} "
                    f"(guard {'installed' if state.installed else 'INACTIVE'}, "
                    f"setuptools {_distribution_version('setuptools')})"
                )
            super().run()
            if policy != "error" and state.installed and not state.queried:
                _warn(
                    f"setuptools never queried {WRITER_GROUP} during this run; "
                    "foreign writers were not filtered"
                )


def _missing_preinstalled() -> list[str]:
    missing = []
    for name in PREINSTALLED_MODULES:
        try:
            found = importlib.util.find_spec(name) is not None
        except Exception:  # noqa: BLE001 - a broken install must not hide the reason
            found = False
        if not found:
            missing.append(name)
    return missing


def _report_build_environment() -> None:
    versions = [
        f"{distribution}={_distribution_version(distribution)}"
        for distribution in PREINSTALLED_DISTRIBUTIONS
    ]
    _warn(
        "build environment: "
        f"python={sys.version.split()[0]} executable={sys.executable} "
        f"prefix={sys.prefix} base_prefix={sys.base_prefix} "
        + " ".join(versions)
    )


def _require_preinstalled() -> None:
    missing = _missing_preinstalled()
    if missing:
        raise RuntimeError(
            "The native build needs a preinstalled framework stack, but these "
            f"modules are not importable: {', '.join(missing)}. Install the "
            "supported torch, torch_npu and pybind11 versions into the build "
            "environment first, and build with --no-build-isolation. A "
            "packaging-only install can be requested with "
            f"{SKIP_NATIVE_ENV}=1."
        )


class CMakeBuildExt(build_ext):
    def build_extension(self, ext: Extension) -> None:
        if _skip_native_build():
            print(
                f"WARNING: {SKIP_NATIVE_ENV} is set; skipping CMake/Ascend C build. "
                "This install is for packaging/CI smoke checks only and cannot "
                "execute native ascend_diffrast operators.",
                file=sys.stderr,
            )
            return
        src_dir = Path(__file__).resolve().parent
        build_dir = src_dir / "build_py"
        build_dir.mkdir(parents=True, exist_ok=True)

        cann_path = os.environ.get("ASCEND_HOME_PATH")
        if not cann_path:
            for candidate in (
                "/usr/local/Ascend/ascend-toolkit/latest",
            ):
                if Path(candidate).exists():
                    cann_path = candidate
                    break
        if not cann_path or not Path(cann_path).exists():
            raise RuntimeError(
                "ASCEND_HOME_PATH is not set and no CANN toolkit was found. "
                "Please run: source /path/to/cann-9.0.0/set_env.sh"
            )

        _require_preinstalled()
        _report_build_environment()

        soc_version = os.environ.get("SOC_VERSION", "Ascend910_9362")
        jobs = os.environ.get("MAX_JOBS") or os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or "8"

        cmake_args = [
            "cmake",
            str(src_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DRUN_MODE=npu",
            f"-DSOC_VERSION={soc_version}",
            f"-DASCEND_CANN_PACKAGE_PATH={cann_path}",
            "-DBUILD_PYTHON_EXT=ON",
            f"-DPython3_EXECUTABLE={sys.executable}",
        ]
        subprocess.check_call(cmake_args, cwd=str(build_dir))
        subprocess.check_call(
            ["cmake", "--build", ".", "--target", "_ascend_diffrast_c", f"-j{jobs}"],
            cwd=str(build_dir),
        )
        # Copy built .so to setuptools' expected build_lib path for PEP 660 editable installs
        ext_fullpath = Path(self.get_ext_fullpath(ext.name))
        ext_fullpath.parent.mkdir(parents=True, exist_ok=True)
        built = src_dir / "python" / "ascend_diffrast" / ext_fullpath.name
        if not built.is_file() or built.is_symlink() or built.stat().st_size == 0:
            raise RuntimeError(f"Missing native module for the current ABI: {built.name}")
        if built.resolve() != ext_fullpath.resolve():
            shutil.copy2(built, ext_fullpath)


setup(
    name="ascend_diffrast",
    version=project_version(),
    description="Pure Ascend C AI Vector SIMD differentiable rasterization and trilinear mipmap engine for Ascend 910C + torch_npu",
    package_dir={"": "python"},
    packages=find_packages(where="python"),
    ext_modules=[Extension("ascend_diffrast._ascend_diffrast_c", sources=[])],
    cmdclass={"build_ext": CMakeBuildExt, "egg_info": GuardedEggInfo},
    python_requires=">=3.11",
    zip_safe=False,
)
