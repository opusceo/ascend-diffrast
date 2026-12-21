#!/usr/bin/env python3
"""Install the built sdist into a clean target directory and verify the result.

The clean install intentionally uses ASCEND_DIFFRAST_SKIP_NATIVE_BUILD=1 so
the packaging path can be exercised on a CPU host without CANN. The installed
package must still expose its metadata and import the pure-Python modules;
every native operator access must fail loudly through the lazy extension
proxy. The script compares installed package files with the sdist contents and
derives the expected version from the sdist pyproject.toml (never hardcoded).
Python 3.11 or newer is required, matching the declared requires-python.

Usage:
  python scripts/check_clean_install.py --sdist dist/ascend_diffrast-<version>.tar.gz
  python scripts/check_clean_install.py --sdist dist/ascend_diffrast-<version>.tar.gz --offline
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_PYTHON = (3, 11)

PROBE = r'''
import hashlib
import importlib.metadata as md
import importlib.util
import json
import pathlib
import sys
import types

expected_path = pathlib.Path(sys.argv[1])
expected = json.loads(expected_path.read_text(encoding="utf-8"))
spec = importlib.util.find_spec("ascend_diffrast")
assert spec is not None and spec.origin, "installed package not importable"
package_dir = pathlib.Path(spec.origin).resolve().parent
assert package_dir.is_relative_to(pathlib.Path(sys.argv[2]).resolve()), package_dir
assert not list(package_dir.glob("_ascend_diffrast_c*.so")), "unexpected native .so in packaging-only install"

doctor_spec = importlib.util.find_spec("ascend_diffrast_doctor")
assert doctor_spec is not None and doctor_spec.origin, "installed doctor package not importable"
doctor_dir = pathlib.Path(doctor_spec.origin).resolve().parent
assert doctor_dir.is_relative_to(pathlib.Path(sys.argv[2]).resolve()), doctor_dir

version = md.version("ascend_diffrast")
assert version == expected["version"], (version, expected["version"])

hashes = {}
for path in sorted(package_dir.glob("*.py")):
    hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
assert hashes == expected["package_hashes"], (hashes, expected["package_hashes"])

doctor_hashes = {}
for path in sorted(doctor_dir.glob("*.py")):
    doctor_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
assert doctor_hashes == expected["doctor_hashes"], (doctor_hashes, expected["doctor_hashes"])

console = {ep.name for ep in md.distribution("ascend_diffrast").entry_points
           if ep.group == "console_scripts"}
assert "ascend-diffrast" in console, console

# Minimal torch dependency shim: import-time modules only need these classes.
torch = types.ModuleType("torch")
class _Function:
    pass
autograd = types.ModuleType("torch.autograd")
autograd.Function = _Function
nn = types.ModuleType("torch.nn")
nn.Module = object
nn.functional = types.ModuleType("torch.nn.functional")
optim = types.ModuleType("torch.optim")
optim.Optimizer = object
torch.autograd = autograd
torch.nn = nn
torch.optim = optim
torch.Tensor = object
torch.device = object
torch.dtype = object
torch.Size = tuple
class _GradMode:
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def __call__(self, fn): return fn
torch.no_grad = lambda: _GradMode()
torch.enable_grad = lambda: _GradMode()
torch.inference_mode = lambda: _GradMode()
for name in ("float32", "float64", "float16", "bfloat16", "int32", "int64", "int8", "uint8", "bool"):
    setattr(torch, name, name)
sys.modules["torch"] = torch
sys.modules["torch.autograd"] = autograd
sys.modules["torch.nn"] = nn
sys.modules["torch.nn.functional"] = nn.functional
sys.modules["torch.optim"] = optim

import ascend_diffrast as dr
assert dr.__version__ == expected["version"]
assert dr.NATIVE_EXTENSION_AVAILABLE is False
assert callable(dr.self_test)
assert "self_test" in dr.__all__

import ascend_diffrast_doctor as doctor
assert doctor.SCHEMA == "ascend-diffrast.doctor/1"
assert callable(doctor.main)
assert "self_test" in doctor.CHECK_ORDER
try:
    dr._C.rasterize_fwd
except dr.NativeExtensionUnavailable as exc:
    assert "_ascend_diffrast_c" in str(exc)
else:
    raise AssertionError("missing native extension did not fail loudly")

import ascend_diffrast.mipmap as mm
try:
    mm._load_extension("trilinear_forward")
except mm.MipmapUnavailableError as exc:
    assert "MIPMAP_NPU_UNAVAILABLE" in str(exc)
else:
    raise AssertionError("mipmap fallback did not fail loudly")

print(json.dumps({"version": version, "package_dir": str(package_dir),
                  "python_files": len(hashes), "doctor_files": len(doctor_hashes),
                  "native_available": False}))
'''


def _run(cmd, *, cwd=None, env=None):
    result = subprocess.run(cmd, cwd=cwd, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed ({result.returncode}): {' '.join(map(str, cmd))}\n"
            f"{result.stdout[-8000:]}"
        )
    return result.stdout


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sdist", type=Path, required=True)
    ap.add_argument("--offline", action="store_true",
                    help="Reuse system setuptools/wheel and disable build isolation "
                         "(for local verification without network).")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    if sys.version_info < MIN_PYTHON:
        print(f"ERROR: Python >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]} is required", file=sys.stderr)
        return 2

    sdist = args.sdist.resolve()
    if not sdist.is_file():
        print(f"ERROR: sdist not found: {sdist}", file=sys.stderr)
        return 2

    tmp = Path(tempfile.mkdtemp(prefix="ascend-diffrast-clean-install-"))
    try:
        unpack = tmp / "unpack"
        unpack.mkdir()
        with tarfile.open(sdist, "r:gz") as tf:
            from safe_sdist import unpack as extract
            extract(tf, unpack)
        roots = [p for p in unpack.iterdir() if p.is_dir()]
        if len(roots) != 1:
            raise RuntimeError(f"expected one sdist root, got {roots}")
        sdist_root = roots[0]
        package_files = sorted((sdist_root / "python" / "ascend_diffrast").glob("*.py"))
        if not package_files:
            raise RuntimeError("sdist contains no python/ascend_diffrast/*.py files")
        doctor_files = sorted((sdist_root / "python" / "ascend_diffrast_doctor").glob("*.py"))
        if not doctor_files:
            raise RuntimeError("sdist contains no python/ascend_diffrast_doctor/*.py files")
        pyproject = sdist_root / "pyproject.toml"
        if not pyproject.is_file():
            raise RuntimeError("sdist contains no pyproject.toml")
        project = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("project", {})
        version = project.get("version")
        if not isinstance(version, str) or not version:
            raise RuntimeError("pyproject.toml declares no project version")
        expected_name = f"ascend_diffrast-{version}.tar.gz"
        if sdist.name != expected_name:
            raise RuntimeError(f"sdist filename {sdist.name!r} does not match declared version {version!r}")
        expected = {
            "version": version,
            "package_hashes": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in package_files
            },
            "doctor_hashes": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in doctor_files
            },
        }
        expected_path = tmp / "expected.json"
        expected_path.write_text(json.dumps(expected, sort_keys=True), encoding="utf-8")

        env_dir = tmp / "target"
        clean_python = sys.executable
        env = dict(os.environ)
        env.pop("PYTHONOPTIMIZE", None)
        env["ASCEND_DIFFRAST_SKIP_NATIVE_BUILD"] = "1"
        env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
        env["PIP_NO_CACHE_DIR"] = "1"
        env["PYTHONNOUSERSITE"] = "1"
        env.pop("PYTHONPATH", None)
        install_cmd = [str(clean_python), "-m", "pip", "install", "--no-deps", "--target", str(env_dir)]
        if args.offline:
            install_cmd.extend(["--no-build-isolation", "--no-index"])
        install_cmd.append(str(sdist))
        _run(install_cmd, cwd=str(tmp), env=env)
        probe_env = dict(env)
        probe_env["PYTHONNOUSERSITE"] = "1"
        probe_env["PYTHONPATH"] = str(env_dir)
        output = _run(
            [str(clean_python), "-S", "-c", PROBE, str(expected_path), str(env_dir)],
            cwd=str(tmp), env=probe_env,
        )
        report = json.loads(output.strip().splitlines()[-1])
        report.update(sdist=str(sdist), offline=bool(args.offline),
                      clean_install=True, native_build=False)
        print(json.dumps(report, indent=2, sort_keys=True))
        print("PASS clean install check")
        return 0
    finally:
        if args.keep:
            print(f"TMPDIR {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
