#!/usr/bin/env python3
"""Offline regression tests for the foreign egg_info writer guard (V071-02).

The guard lives in ``setup.py``. These tests load that module with the
``setuptools.setup`` call neutralised, then run the real ``egg_info`` command
in a subprocess with a foreign plugin on ``PYTHONPATH``. Nothing is installed,
no network is used and nothing outside a temporary directory is written.

The fixtures are deliberately self-contained so that this file also works when
it is executed from an unpacked source archive.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICY_ENV = "ASCEND_DIFFRAST_EGG_INFO_WRITERS"
STANDARD_METADATA = (
    "ascend_diffrast.egg-info/PKG-INFO",
    "ascend_diffrast.egg-info/requires.txt",
    "ascend_diffrast.egg-info/top_level.txt",
    "ascend_diffrast.egg-info/dependency_links.txt",
)

BROKEN_PLUGIN = '''"""Foreign distribution whose writer import reaches tqdm."""
from brokenwriter._internals.deps import get_kernel_dep


def lock(cmd, basename, filename):
    from pathlib import Path

    Path(filename).write_text("foreign-writer-ran\\n", encoding="utf-8")
    return get_kernel_dep
'''

BROKEN_DEPS = '''"""Same import chain as the observed failure: huggingface_hub -> tqdm."""
from huggingface_hub.hf_api import HfApi


def get_kernel_dep():
    return HfApi
'''

HF_STUB_INIT = '''"""Local stand-in for huggingface_hub.

The broken fixture reaches tqdm through huggingface_hub. A real
huggingface_hub is not installed in a clean CI environment, so the fixture
ships its own stand-in and the failure stays caused by the missing tqdm.
"""
'''

HF_STUB_API = '''"""Same import chain as the observed failure: huggingface_hub -> tqdm."""
from tqdm.auto import tqdm as _tqdm


class HfApi:
    progress = _tqdm
'''

LEGIT_PLUGIN = '''"""Foreign distribution whose writer imports and runs cleanly."""


def provenance(cmd, basename, filename):
    from pathlib import Path

    Path(filename).write_text("legit-foreign-writer\\n", encoding="utf-8")
'''

BLOCK_TQDM = '''import sys


class _BlockTqdm:
    def find_spec(self, name, path=None, target=None):
        if name == "tqdm" or name.startswith("tqdm."):
            raise ModuleNotFoundError("No module named %r" % name)
        return None


sys.meta_path.insert(0, _BlockTqdm())
'''

DRIVER = '''
import hashlib
import json
import pathlib
import runpy
import sys

import setuptools
from setuptools.dist import Distribution

root = pathlib.Path(sys.argv[1])
egg_base = pathlib.Path(sys.argv[2])
captured = {}
real_setup = setuptools.setup
setuptools.setup = lambda **kwargs: captured.update(kwargs)
try:
    module = runpy.run_path(str(root / "setup.py"), run_name="setup_under_test")
finally:
    setuptools.setup = real_setup

guard_cls = module["GuardedEggInfo"]
import tomllib
project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
distribution = Distribution({
    "name": project["name"],
    "version": project["version"],
    "install_requires": project.get("dependencies", []),
    "script_name": "setup.py",
    "cmdclass": {"egg_info": guard_cls},
})
command = distribution.get_command_obj("egg_info")
command.egg_base = str(egg_base)
command.ensure_finalized()
command.run()

files = {}
for path in sorted(egg_base.rglob("*")):
    if path.is_file():
        files[str(path.relative_to(egg_base))] = hashlib.sha256(path.read_bytes()).hexdigest()
print("EGG_INFO_RESULT " + json.dumps(files, sort_keys=True))
'''

IDENTITY_DRIVER = '''
import importlib.metadata
import json
import pathlib
import runpy
import sys
import tempfile
import tomllib

import setuptools
import setuptools.command.egg_info as egg_info_module
from setuptools.dist import Distribution

root = pathlib.Path(sys.argv[1])
mode = sys.argv[2]
captured = {}
real_setup = setuptools.setup
setuptools.setup = lambda **kwargs: captured.update(kwargs)
try:
    module = runpy.run_path(str(root / "setup.py"), run_name="setup_under_test")
finally:
    setuptools.setup = real_setup

before_entry_points = importlib.metadata.entry_points
before_module_metadata = egg_info_module.metadata

if mode == "raise":
    def _boom(self):
        raise RuntimeError("injected failure inside egg_info.run")

    egg_info_module.egg_info.run = _boom

project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
work = pathlib.Path(tempfile.mkdtemp(prefix="v071-identity-"))
distribution = Distribution({
    "name": project["name"],
    "version": project["version"],
    "install_requires": project.get("dependencies", []),
    "script_name": "setup.py",
    "cmdclass": {"egg_info": module["GuardedEggInfo"]},
})
command = distribution.get_command_obj("egg_info")
command.egg_base = str(work)
command.ensure_finalized()
error = None
try:
    command.run()
except Exception as exc:
    error = type(exc).__name__

print("IDENTITY " + json.dumps({
    "entry_points_unchanged": importlib.metadata.entry_points is before_entry_points,
    "module_metadata_restored": egg_info_module.metadata is before_module_metadata,
    "module_metadata_is_stdlib": egg_info_module.metadata is importlib.metadata,
    "error": error,
}, sort_keys=True))
'''


def _write_distribution(root: Path, name: str, version: str, entry: str) -> None:
    dist = root / f"{name}-{version}.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        encoding="utf-8",
    )
    (dist / "entry_points.txt").write_text(f"[egg_info.writers]\n{entry}\n", encoding="utf-8")
    (dist / "RECORD").write_text("", encoding="utf-8")


def build_broken_plugin(root: Path) -> Path:
    plugin = root / "broken"
    (plugin / "brokenwriter" / "_internals").mkdir(parents=True)
    (plugin / "brokenwriter" / "__init__.py").write_text(BROKEN_PLUGIN, encoding="utf-8")
    (plugin / "brokenwriter" / "_internals" / "__init__.py").write_text("", encoding="utf-8")
    (plugin / "brokenwriter" / "_internals" / "deps.py").write_text(BROKEN_DEPS, encoding="utf-8")
    _write_distribution(plugin, "brokenwriter", "0.19.1", "broken.lock = brokenwriter:lock")
    return plugin


def build_legit_plugin(root: Path) -> Path:
    plugin = root / "legit"
    plugin.mkdir(parents=True)
    (plugin / "legitwriter.py").write_text(LEGIT_PLUGIN, encoding="utf-8")
    _write_distribution(plugin, "legitwriter", "1.0.0",
                        "legit.provenance = legitwriter:provenance")
    return plugin


def build_tqdm_block(root: Path) -> Path:
    block = root / "block"
    block.mkdir(parents=True)
    (block / "sitecustomize.py").write_text(BLOCK_TQDM, encoding="utf-8")
    return block


def build_hf_stub(root: Path) -> Path:
    """Host-independent stand-in for the huggingface_hub package.

    It is placed first on PYTHONPATH so that it shadows any real
    huggingface_hub of the host, and it imports tqdm exactly like the real
    hf_api module does.
    """
    stub = root / "hf_stub"
    package = stub / "huggingface_hub"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(HF_STUB_INIT, encoding="utf-8")
    (package / "hf_api.py").write_text(HF_STUB_API, encoding="utf-8")
    return stub


def source_entries(egg_base: Path) -> set[str]:
    """SOURCES.txt entries that describe the project, not the egg-info dir."""
    manifest = (egg_base / "ascend_diffrast.egg-info" / "SOURCES.txt").read_text(encoding="utf-8")
    return {line for line in manifest.splitlines() if ".egg-info/" not in line}


class ForeignWriterGuardTests(unittest.TestCase):
    """The guard must survive broken plugins and keep working ones."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="v071-guard-test-")
        root = Path(cls._tmp.name)
        cls.broken = build_broken_plugin(root)
        cls.legit = build_legit_plugin(root)
        cls.block = build_tqdm_block(root)
        cls.hf_stub = build_hf_stub(root)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def run_egg_info(self, policy, plugins=(), block_tqdm=False) -> dict:
        work = Path(tempfile.mkdtemp(prefix="v071-guard-run-", dir=self._tmp.name))
        egg_base = work / "egg"
        egg_base.mkdir()
        env = dict(os.environ)
        for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "PYTHONPATH",
                    "PYTHONOPTIMIZE"):
            env.pop(key, None)
        env["PYTHONNOUSERSITE"] = "1"
        env[POLICY_ENV] = policy
        path_entries = [str(p) for p in plugins]
        if self.broken in plugins:
            # The broken plugin reaches tqdm through huggingface_hub; the
            # stand-in keeps the failure caused by tqdm alone on every host.
            path_entries.insert(0, str(self.hf_stub))
        if block_tqdm:
            path_entries.append(str(self.block))
        if path_entries:
            env["PYTHONPATH"] = os.pathsep.join(path_entries)
        proc = subprocess.run(
            [sys.executable, "-c", DRIVER, str(ROOT), str(egg_base)],
            cwd=str(ROOT), env=env, text=True, capture_output=True, timeout=180,
        )
        files = {}
        for line in proc.stdout.splitlines():
            if line.startswith("EGG_INFO_RESULT "):
                files = json.loads(line[len("EGG_INFO_RESULT "):])
        return {"code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr,
                "files": files, "egg_base": egg_base}

    def test_baseline_metadata(self):
        result = self.run_egg_info("tolerate")
        self.assertEqual(result["code"], 0, result["stderr"])
        for name in STANDARD_METADATA:
            self.assertIn(name, result["files"])
        self.assertIn("ascend_diffrast.egg-info/SOURCES.txt", result["files"])

    def test_broken_foreign_writer_is_skipped(self):
        result = self.run_egg_info("tolerate", plugins=(self.broken,), block_tqdm=True)
        self.assertEqual(result["code"], 0, result["stderr"])
        self.assertIn("skipping foreign egg_info.writers entry point", result["stderr"])
        self.assertNotIn("ascend_diffrast.egg-info/broken.lock", result["files"])

    def test_error_policy_reproduces_the_failure(self):
        result = self.run_egg_info("error", plugins=(self.broken,), block_tqdm=True)
        self.assertNotEqual(result["code"], 0)
        self.assertIn("tqdm", result["stderr"])

    def test_legitimate_foreign_writer_still_runs(self):
        result = self.run_egg_info("tolerate", plugins=(self.legit,))
        self.assertEqual(result["code"], 0, result["stderr"])
        self.assertIn("ascend_diffrast.egg-info/legit.provenance", result["files"])

    def test_ignore_policy_drops_foreign_writers(self):
        result = self.run_egg_info("ignore", plugins=(self.legit,))
        self.assertEqual(result["code"], 0, result["stderr"])
        self.assertIn("ignoring foreign egg_info.writers entry points", result["stderr"])
        self.assertNotIn("ascend_diffrast.egg-info/legit.provenance", result["files"])

    def test_ignore_policy_never_loads_a_broken_writer(self):
        """The archive build must not even try to import a foreign writer."""
        result = self.run_egg_info("ignore", plugins=(self.broken,), block_tqdm=True)
        self.assertEqual(result["code"], 0, result["stderr"])
        self.assertIn("ignoring foreign egg_info.writers entry points", result["stderr"])
        self.assertNotIn("skipping foreign egg_info.writers entry point", result["stderr"])
        self.assertNotIn("tqdm", result["stderr"])
        self.assertNotIn("ascend_diffrast.egg-info/broken.lock", result["files"])

    def test_metadata_is_unchanged_by_a_working_plugin(self):
        baseline = self.run_egg_info("tolerate")
        with_plugin = self.run_egg_info("tolerate", plugins=(self.legit,))
        for name in STANDARD_METADATA:
            self.assertEqual(baseline["files"][name], with_plugin["files"][name], name)
        self.assertEqual(source_entries(baseline["egg_base"]),
                         source_entries(with_plugin["egg_base"]))

    def test_unknown_policy_is_rejected(self):
        result = self.run_egg_info("sometimes")
        self.assertNotEqual(result["code"], 0)
        self.assertIn(POLICY_ENV, result["stderr"])

    def run_identity(self, mode):
        """Run the real command and report the state of the metadata module."""
        env = dict(os.environ)
        for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "PYTHONPATH",
                    "PYTHONOPTIMIZE"):
            env.pop(key, None)
        env["PYTHONNOUSERSITE"] = "1"
        env.pop(POLICY_ENV, None)
        return subprocess.run(
            [sys.executable, "-c", IDENTITY_DRIVER, str(ROOT), mode],
            cwd=str(ROOT), env=env, text=True, capture_output=True, timeout=180,
        )

    def test_guard_does_not_patch_the_standard_library(self):
        """The proxy must not outlive the command it protects, even on failure."""
        for mode, expected_error in (("run", None), ("raise", "RuntimeError")):
            with self.subTest(mode=mode):
                proc = self.run_identity(mode)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                # The guard must really have been installed, otherwise the
                # identity assertions below would be vacuous.
                self.assertIn("guard installed", proc.stderr)
                payload = json.loads(proc.stdout.split("IDENTITY ", 1)[1].splitlines()[0])
                self.assertTrue(payload["entry_points_unchanged"], payload)
                self.assertTrue(payload["module_metadata_restored"], payload)
                self.assertTrue(payload["module_metadata_is_stdlib"], payload)
                self.assertEqual(payload["error"], expected_error)


if __name__ == "__main__":
    unittest.main(verbosity=2)
