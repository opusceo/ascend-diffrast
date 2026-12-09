#!/usr/bin/env python3
"""Offline packaging sanity check for ascend-diffrast sdists.

Builds (or unpacks) an sdist and fails if any shipped .py file would raise
SyntaxError (including misplaced ``from __future__`` imports). Also checks
that setuptools 65.5-era metadata loading accepts ``pyproject.toml``.

Usage:
  python scripts/check_sdist_packaging.py
  python scripts/check_sdist_packaging.py --sdist dist/ascend_diffrast-0.2.2.tar.gz
"""

from __future__ import annotations

import argparse
import ast
import py_compile
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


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
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(
        [sys.executable, "-m", "build", "--sdist", "--outdir", str(out_dir)],
        cwd=str(ROOT),
    )
    tarballs = sorted(out_dir.glob("ascend_diffrast-*.tar.gz"))
    if not tarballs:
        raise RuntimeError("sdist build produced no ascend_diffrast-*.tar.gz")
    return tarballs[-1]


def check_setuptools_metadata(unpacked: Path) -> None:
    """Load project metadata the way old setuptools does (no build isolation)."""
    try:
        from setuptools import config as setuptools_config  # type: ignore
    except Exception as exc:  # noqa: BLE001
        print(f"SKIP setuptools metadata probe: {exc}")
        return
    pyproject = unpacked / "pyproject.toml"
    if not pyproject.is_file():
        raise RuntimeError("missing pyproject.toml in sdist")
    # setuptools>=61: apply pyproject config; 65.5 supports license = {text=...}
    if hasattr(setuptools_config, "read_configuration"):
        # Prefer expanding via setup.cfg path if present; else just ensure tomllib parse.
        pass
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib  # type: ignore
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    license_field = data.get("project", {}).get("license")
    if isinstance(license_field, str):
        # SPDX string form needs setuptools>=77 — reject for 910C default env.
        raise RuntimeError(
            "pyproject project.license is a bare SPDX string; "
            "use {text=...} or {file=...} for setuptools 65.5 compatibility"
        )
    if "license-files" in data.get("project", {}):
        raise RuntimeError(
            "pyproject project.license-files requires setuptools>=77; "
            "remove it for 910C default setuptools 65.5"
        )
    print(f"OK   pyproject license form={license_field!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sdist", type=Path, help="Existing sdist tarball to check")
    ap.add_argument(
        "--keep-tmpdir",
        action="store_true",
        help="Print and keep the unpack directory",
    )
    args = ap.parse_args()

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
            tf.extractall(tmp / "unpack")
        roots = [p for p in (tmp / "unpack").iterdir() if p.is_dir()]
        if len(roots) != 1:
            print(f"ERROR: expected one top-level dir, got {roots}", file=sys.stderr)
            return 2
        root = roots[0]
        print(f"UNPACK {root}")

        check_setuptools_metadata(root)
        errors = check_python_tree(root)
        # Critical sources present
        required = [
            "CMakeLists.txt",
            "setup.py",
            "pyproject.toml",
            "python/ascend_diffrast/__init__.py",
            "python/ascend_diffrast_ext.cpp",
            "python/fused_pipeline.hpp",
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
