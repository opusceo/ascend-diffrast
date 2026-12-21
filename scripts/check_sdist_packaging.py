#!/usr/bin/env python3
"""Offline packaging sanity check for ascend-diffrast sdists.

Checks that every shipped .py file parses and compiles (including misplaced
``from __future__`` imports), that the project metadata is complete and
consistent, that the license metadata uses the single supported form, and
that the reviewed sources required for a native build are present.

The supported license form is a TOML table ``license = {text = "Apache-2.0"}``
with exactly one matching license classifier, the Apache-2.0 ``LICENSE`` file
and ``NOTICE``. The SPDX string form requires setuptools>=77 and is rejected
because the declared build floor is setuptools 65.5; see research/V071-02.md.

Uses the version declared in pyproject.toml; packaging scripts never hardcode
a release archive version. Python 3.11 or newer is required.

Without --sdist the script builds an sdist itself with
python -m build --sdist --no-isolation and the ignore writer policy; the
supported path is to pass an archive built by scripts/package_diffrast.py.

Usage:
  python scripts/check_sdist_packaging.py
  python scripts/check_sdist_packaging.py --sdist dist/ascend_diffrast-<version>.tar.gz
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import os
import py_compile
import shutil
import subprocess
import sys
import tarfile
import tempfile
from email.parser import BytesParser
from email.policy import compat32
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
LICENSE_CLASSIFIER = "License :: OSI Approved :: Apache Software License"
WRITER_POLICY_ENV = "ASCEND_DIFFRAST_EGG_INFO_WRITERS"


def _future_ok(path: Path, source: str) -> None:
    """Fail if a future import is not among the first non-docstring statements."""
    tree = ast.parse(source, filename=str(path))
    body = list(tree.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(getattr(body[0], "value", None), ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    for node in body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            continue
        # Any non-future statement before a later future import is illegal;
        # ast.parse already rejects that, so reaching here means futures (if
        # any) were at the top. Extra guard: scan source lines for a late future.
        break
    # Explicit scan: first non-comment/non-blank/non-docstring line group.
    # ast.parse already raised on illegal order; this is belt-and-suspenders.
    if "from __future__ import" in source:
        mod = ast.parse(source, filename=str(path))
        saw_non_future = False
        for node in mod.body:
            is_doc = (
                isinstance(node, ast.Expr)
                and isinstance(getattr(node, "value", None), ast.Constant)
                and isinstance(node.value.value, str)
            )
            if is_doc:
                continue
            is_future = isinstance(node, ast.ImportFrom) and node.module == "__future__"
            if is_future and saw_non_future:
                raise SyntaxError(
                    f"{path}: from __future__ import must come before other statements"
                )
            if not is_future:
                saw_non_future = True


def check_python_tree(root: Path) -> int:
    py_files = sorted(root.rglob("*.py"))
    if not py_files:
        print(f"ERROR: no .py files under {root}", file=sys.stderr)
        return 1
    errors = 0
    for path in py_files:
        try:
            source = path.read_text(encoding="utf-8")
            ast.parse(source, filename=str(path))
            _future_ok(path, source)
            py_compile.compile(str(path), doraise=True)
        except Exception as exc:  # noqa: BLE001 - report and continue
            errors += 1
            print(f"FAIL {path.relative_to(root)}: {exc}", file=sys.stderr)
        else:
            print(f"OK   {path.relative_to(root)}")
    return errors


def build_sdist(out_dir: Path) -> Path:
    # Fallback build with the reviewed writer policy and no build isolation:
    # isolation would hide the preinstalled framework stack and would let host
    # plugins decide what ends up in the archive. Passing --sdist with an
    # archive built by scripts/package_diffrast.py is the supported path and
    # needs no build frontend at all.
    if importlib.util.find_spec("build") is None:
        raise RuntimeError(
            "the build frontend is not importable in this environment; pass --sdist "
            "with an archive produced by scripts/package_diffrast.py instead"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env[WRITER_POLICY_ENV] = "ignore"
    subprocess.check_call(
        [sys.executable, "-m", "build", "--sdist", "--no-isolation",
         "--outdir", str(out_dir)],
        cwd=str(ROOT),
        env=env,
    )
    tarballs = sorted(out_dir.glob("ascend_diffrast-*.tar.gz"))
    if not tarballs:
        raise RuntimeError("sdist build produced no ascend_diffrast-*.tar.gz")
    return tarballs[-1]


def _load_pyproject(unpacked: Path) -> dict:
    pyproject = unpacked / "pyproject.toml"
    if not pyproject.is_file():
        raise RuntimeError("missing pyproject.toml in sdist")
    try:
        import tomllib
    except ImportError:  # pragma: no cover - Python 3.11+ always has tomllib
        import tomli as tomllib  # type: ignore
    return tomllib.loads(pyproject.read_text(encoding="utf-8"))


def check_license_metadata(unpacked: Path, data: dict) -> None:
    """Single supported license form, checked against files and PKG-INFO."""
    project = data.get("project", {})
    license_field = project.get("license")
    if isinstance(license_field, str):
        raise RuntimeError(
            "pyproject project.license is a bare SPDX string; the supported form is "
            'license = {text = "Apache-2.0"}'+" so that setuptools 65.5 can load it"
        )
    if "license-files" in project:
        raise RuntimeError(
            "pyproject project.license-files requires setuptools>=77 and is not part "
            "of the supported metadata"
        )
    if not isinstance(license_field, dict) or license_field.get("text") != "Apache-2.0":
        raise RuntimeError(f"Unsupported project.license form: {license_field!r}")
    if set(license_field) != {"text"}:
        raise RuntimeError(
            "project.license must be a table with the single key text: "
            f"{sorted(license_field)}"
        )
    classifiers = [c for c in project.get("classifiers", []) if c.startswith("License ::")]
    if classifiers != [LICENSE_CLASSIFIER]:
        raise RuntimeError(
            f"Expected exactly one license classifier {LICENSE_CLASSIFIER!r}, got {classifiers!r}"
        )
    license_path = unpacked / "LICENSE"
    if not license_path.is_file():
        raise RuntimeError("missing LICENSE in sdist")
    digest = hashlib.sha256(license_path.read_bytes()).hexdigest()
    if digest != LICENSE_SHA256:
        raise RuntimeError(f"LICENSE is not the expected Apache-2.0 text: {digest}")
    if not (unpacked / "NOTICE").is_file():
        raise RuntimeError("missing NOTICE in sdist")
    pkg_info_path = unpacked / "PKG-INFO"
    if not pkg_info_path.is_file():
        raise RuntimeError("missing PKG-INFO in sdist")
    # Parse the headers instead of matching substrings: a description that
    # merely mentions the license must not satisfy the check.
    message = BytesParser(policy=compat32).parsebytes(pkg_info_path.read_bytes())
    expected_headers = (
        ("Name", project.get("name")),
        ("Version", project.get("version")),
        ("License", "Apache-2.0"),
    )
    for header, value in expected_headers:
        if message.get(header) != value:
            raise RuntimeError(
                f"PKG-INFO {header} is {message.get(header)!r}, expected {value!r}"
            )
    if message.get("License-Expression") is not None:
        raise RuntimeError(
            "PKG-INFO declares License-Expression; the supported form is the "
            "License header written by the license table"
        )
    pkg_classifiers = [
        c for c in (message.get_all("Classifier") or []) if c.startswith("License ::")
    ]
    if pkg_classifiers != [LICENSE_CLASSIFIER]:
        raise RuntimeError(
            f"PKG-INFO license classifiers are {pkg_classifiers!r}, "
            f"expected {[LICENSE_CLASSIFIER]!r}"
        )
    print("OK   license metadata: table form, Apache-2.0, LICENSE, NOTICE, PKG-INFO")


def check_writer_guard(unpacked: Path) -> None:
    """The archive must ship the guard that keeps foreign writers from breaking it.

    The check is structural, not textual: setup.py must define the
    GuardedEggInfo command class, register it for the egg_info command and
    read the policy from the documented environment variable.
    """
    source = (unpacked / "setup.py").read_text(encoding="utf-8")
    if WRITER_POLICY_ENV not in source:
        raise RuntimeError(
            f"setup.py does not ship the foreign egg_info writer guard ({WRITER_POLICY_ENV})"
        )
    tree = ast.parse(source, filename=str(unpacked / "setup.py"))
    classes = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    if "GuardedEggInfo" not in classes:
        raise RuntimeError("setup.py does not define the GuardedEggInfo command class")
    registered = False
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "setup"):
            continue
        for keyword in node.keywords:
            if keyword.arg != "cmdclass" or not isinstance(keyword.value, ast.Dict):
                continue
            for key, value in zip(keyword.value.keys, keyword.value.values):
                if not (isinstance(key, ast.Constant) and key.value == "egg_info"):
                    continue
                if isinstance(value, ast.Name) and value.id == "GuardedEggInfo":
                    registered = True
                    continue
                try:
                    shown = ast.unparse(value)
                except Exception:  # noqa: BLE001 - only used for the message
                    shown = type(value).__name__
                raise RuntimeError(
                    "setup.py registers the egg_info command with "
                    f"{shown}, expected GuardedEggInfo"
                )
    if not registered:
        raise RuntimeError(
            "setup.py does not register cmdclass for the egg_info command"
        )
    print(f"OK   setup.py ships the foreign egg_info writer guard ({WRITER_POLICY_ENV})")


def check_project_metadata(unpacked: Path) -> None:
    """Project metadata: identity, single version, license and build guard."""
    data = _load_pyproject(unpacked)
    project = data.get("project", {})
    if project.get("name") != "ascend_diffrast" or not project.get("version"):
        raise RuntimeError("pyproject project.name/version are incomplete")
    check_license_metadata(unpacked, data)
    check_writer_guard(unpacked)

    init_tree = ast.parse((unpacked / "python/ascend_diffrast/__init__.py").read_text(encoding="utf-8"))
    init_versions = []
    for node in init_tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__version__" and isinstance(node.value, ast.Constant):
                    init_versions.append(node.value.value)
    setup_source = (unpacked / "setup.py").read_text(encoding="utf-8")
    setup_tree = ast.parse(setup_source)
    setup_versions = []
    setup_reads_pyproject = False
    for node in ast.walk(setup_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setup":
            for keyword in node.keywords:
                if keyword.arg != "version":
                    continue
                if isinstance(keyword.value, ast.Constant):
                    setup_versions.append(keyword.value.value)
                elif (
                    isinstance(keyword.value, ast.Call)
                    and isinstance(keyword.value.func, ast.Name)
                    and keyword.value.func.id == "project_version"
                ):
                    setup_reads_pyproject = True
    if setup_reads_pyproject:
        if "pyproject.toml" not in setup_source or "project_version" not in setup_source:
            raise RuntimeError("setup.py claims to read pyproject.toml but the reader is incomplete")
        setup_versions.append(project["version"])
    versions = {project["version"], *init_versions, *setup_versions}
    if len(versions) != 1 or not init_versions or not setup_versions:
        raise RuntimeError(
            f"package version mismatch: pyproject={project['version']!r}, "
            f"__init__={init_versions!r}, setup.py={setup_versions!r}"
        )
    print(f"OK   package metadata name=ascend_diffrast version={project['version']}")


def report_toolchain() -> None:
    try:
        import setuptools
    except Exception as exc:  # noqa: BLE001 - reported, never fatal
        print(f"NOTE setuptools not importable: {exc}")
    else:
        print(f"OK   setuptools {setuptools.__version__}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sdist", type=Path, help="Existing sdist tarball to check")
    ap.add_argument(
        "--keep-tmpdir",
        action="store_true",
        help="Print and keep the unpack directory",
    )
    args = ap.parse_args()
    if sys.version_info < (3, 11):
        print("ERROR: Python >= 3.11 is required", file=sys.stderr)
        return 2

    tmp = Path(tempfile.mkdtemp(prefix="ascend-diffrast-sdist-check-"))
    try:
        if args.sdist:
            sdist = args.sdist.resolve()
            if not sdist.is_file():
                print(f"ERROR: sdist not found: {sdist}", file=sys.stderr)
                return 2
        else:
            sdist = build_sdist(tmp / "dist")
        print(f"SDIST {sdist}")

        with tarfile.open(sdist, "r:gz") as tf:
            from safe_sdist import unpack
            unpack(tf, tmp / "unpack")
        roots = [p for p in (tmp / "unpack").iterdir() if p.is_dir()]
        if len(roots) != 1:
            print(f"ERROR: expected one top-level dir, got {roots}", file=sys.stderr)
            return 2
        root = roots[0]
        print(f"UNPACK {root}")

        report_toolchain()
        check_project_metadata(root)
        errors = check_python_tree(root)
        # Critical sources present
        required = [
            "CMakeLists.txt",
            "setup.py",
            "pyproject.toml",
            "python/ascend_diffrast/__init__.py",
            "python/ascend_diffrast/_native.py",
            "python/ascend_diffrast/selftest.py",
            "python/ascend_diffrast_doctor/__init__.py",
            "python/ascend_diffrast_doctor/__main__.py",
            "python/ascend_diffrast_doctor/checks.py",
            "python/ascend_diffrast_doctor/cli.py",
            "python/ascend_diffrast_doctor/probe.py",
            "python/ascend_diffrast_doctor/report.py",
            "python/ascend_diffrast/mipmap.py",
            "python/ascend_diffrast/baking.py",
            "scripts/check_clean_install.py",
            "python/ascend_diffrast_ext.cpp",
            "python/fused_pipeline.hpp",
            "trilinear_v04_plan.h",
            "trilinear_v04_cache_state.h",
            "trilinear_v04_forward_kernel.cpp",
            "trilinear_v04_backward_kernel.cpp",
            "trilinear_v04_postman_kernel.cpp",
            "benchmarks/wave5_ab.py",
            "benchmarks/wave5_archive.py",
            "benchmarks/wave5_process.py",
            "tests/test_trilinear_v04_offline.py",
            "tests/test_v071_doctor_offline.py",
            "tests/test_v071_selftest_offline.py",
            "tests/test_trilinear_v04_cache_state.cpp",
            "tests/test_wave5_safety_offline.py",
            "tests/test_trilinear_v04_wave51_npu.py",
            "tests/wave5_npu_preflight.py",
        ]
        missing = [r for r in required if not (root / r).is_file()]
        if missing:
            print(f"ERROR: missing required sdist members: {missing}", file=sys.stderr)
            errors += 1
        else:
            print("OK   required build sources present")

        if errors:
            print(f"FAILED with {errors} error(s)", file=sys.stderr)
            return 1
        print("PASS packaging check")
        return 0
    finally:
        if args.keep_tmpdir:
            print(f"TMPDIR {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
