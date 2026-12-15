"""Setuptools + CMake build script for ascend_diffrast (Ascend C + pybind11 + torch_npu)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext


class CMakeBuildExt(build_ext):
    def build_extension(self, ext: Extension) -> None:
        src_dir = Path(__file__).resolve().parent
        build_dir = src_dir / "build_py"
        build_dir.mkdir(parents=True, exist_ok=True)

        cann_path = os.environ.get("ASCEND_HOME_PATH")
        if not cann_path:
            for candidate in (
                "/usr/local/Ascend/ascend-toolkit/latest",
                "/home/developer/Ascend/cann-9.0.0",
            ):
                if Path(candidate).exists():
                    cann_path = candidate
                    break
        if not cann_path or not Path(cann_path).exists():
            raise RuntimeError(
                "ASCEND_HOME_PATH is not set and no CANN toolkit was found. "
                "Please run: source /path/to/cann-9.0.0/set_env.sh"
            )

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
        built_candidates = sorted((src_dir / "python" / "ascend_diffrast").glob("_ascend_diffrast_c*.so"))
        if built_candidates and built_candidates[0].resolve() != ext_fullpath.resolve():
            shutil.copy2(built_candidates[0], ext_fullpath)


setup(
    name="ascend_diffrast",
    version="0.5.0",
    description="Pure Ascend C AI Vector SIMD differentiable rasterization and trilinear mipmap engine for Ascend 910C + torch_npu",
    package_dir={"": "python"},
    packages=find_packages(where="python"),
    ext_modules=[Extension("ascend_diffrast._ascend_diffrast_c", sources=[])],
    cmdclass={"build_ext": CMakeBuildExt},
    python_requires=">=3.10",
    zip_safe=False,
)
