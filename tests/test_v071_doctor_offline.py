"""Offline checks of ``ascend-diffrast doctor``.

The real Ascend stack is not available on a CPU host, so the tests build a
small fake installation in a temporary directory: a stand-in ``ascend_diffrast``
package that controls how the compiled extension imports, a stand-in
``torch_npu`` module, a stand-in CANN tree and a stand-in ``npu-smi``. That is
enough to drive every exit code of the contract end to end.

Two checks do not need the fake installation: the structural check that the
passive probe contains no active NPU call, and the run in an interpreter where
``torch`` and ``torch_npu`` cannot be imported at all.
"""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from ascend_diffrast_doctor import checks as dc  # noqa: E402
from ascend_diffrast_doctor import cli as dcli  # noqa: E402
from ascend_diffrast_doctor import probe as dprobe  # noqa: E402
from ascend_diffrast_doctor import report as dreport  # noqa: E402

# Locked to the preregistered causal order in research/V071-03.md § 4.
EXPECTED_CHECK_ORDER = (
    "python.version",
    "python.architecture",
    "package.present",
    "torch.present",
    "torch.version",
    "torch_npu.present",
    "torch_npu.version",
    "cann.ascend_home_path",
    "cann.ascendc_cmake",
    "npu_smi.present",
    "package.version",
    "package.import_origin",
    "extension.file",
    "extension.load",
    "extension.elf",
    "extension.abi",
    "device.count_name",
    "device.active_test",
    "self_test",
)

FAKE_INIT = '''
"""Stand-in ascend_diffrast package used by the offline doctor tests."""
import importlib.util
import os
import sys

__version__ = "0.7.1"
_MODE = os.environ.get("FAKE_NATIVE_MODE", "error")
_ERROR = os.environ.get("FAKE_NATIVE_ERROR", "")
_SELF_TEST_OK = os.environ.get("FAKE_SELF_TEST_OK", "0") == "1"

NATIVE_EXTENSION_AVAILABLE = _MODE == "ok"


class _ExtensionBlocker:
    def find_spec(self, name, path=None, target=None):
        if name != "ascend_diffrast._ascend_diffrast_c":
            return None
        if _MODE == "ok":
            here = os.path.dirname(os.path.abspath(__file__))
            return importlib.util.spec_from_file_location(
                name, os.path.join(here, "_fake_native.py")
            )
        raise ImportError(_ERROR)


sys.meta_path.insert(0, _ExtensionBlocker())


def self_test(**kwargs):
    if _SELF_TEST_OK:
        return {"ok": True, "failures": []}
    return {"ok": False, "failures": ["simulated self test failure"]}
'''

FAKE_NATIVE = '"""Stand-in for the compiled extension module."""\n'

FAKE_TORCH_NPU = '__version__ = "2.7.1.post4"\n'

FAKE_READELF = """#!/bin/sh
# Stand-in for readelf, driven by environment variables.
if [ -n "$FAKE_READELF_SLEEP" ]; then
  /bin/sleep "$FAKE_READELF_SLEEP"
fi
if [ "$FAKE_READELF_FAIL" = "1" ]; then
  echo "readelf: Error: unable to read the file" >&2
  exit 1
fi
if [ "$1" = "-d" ]; then
  printf 'File: %s\n' "$2"
  printf 'Dynamic section contains the following entries:\n'
  if [ -n "$FAKE_NEEDED" ]; then
    for lib in $(printf '%s' "$FAKE_NEEDED" | tr ':' ' '); do
      printf ' 0x0000000000000001 (NEEDED)  Shared library: [%s]\n' "$lib"
    done
  fi
  if [ -n "$FAKE_RUNPATH" ]; then
    printf ' 0x000000000000001d (RUNPATH)  Library runpath: [%s]\n' "$FAKE_RUNPATH"
  fi
  if [ -n "$FAKE_RPATH" ]; then
    printf ' 0x000000000000000f (RPATH)  Library rpath: [%s]\n' "$FAKE_RPATH"
  fi
  exit 0
fi
if [ "$1" = "--dyn-syms" ]; then
  case "$FAKE_DYNSYMS" in
    cxx11)
      printf '   12: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND _ZN3c105ErrorC2ENS_14SourceLocationENSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE\n'
      ;;
    mangled)
      printf '   12: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND _ZN3foo3barEv\n'
      ;;
    *)
      printf '   12: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND printf\n'
      ;;
  esac
  exit 0
fi
exit 0
"""

FAKE_LDCONFIG = """#!/bin/sh
# Stand-in for `ldconfig -p`, driven by FAKE_LDCONFIG ("name=path" pairs, ':' separated).
if [ "$FAKE_LDCONFIG_FAIL" = "1" ]; then
  echo "ldconfig: cache is unreadable" >&2
  exit 1
fi
if [ -n "$FAKE_LDCONFIG" ]; then
  # A trailing newline is required: `read` discards a final unterminated line.
  printf '%s\n' "$FAKE_LDCONFIG" | tr ':' '\n' | while IFS= read -r entry; do
    name=${entry%%=*}
    path=${entry#*=}
    printf '        %s (libc6,x86-64) => %s\n' "$name" "$path"
  done
fi
exit 0
"""


def _torch_cxx11_abi() -> bool:
    """The C++11 ABI flag of the torch that the probes will import."""
    import torch._C as torch_c

    return bool(torch_c._GLIBCXX_USE_CXX11_ABI)

FAKE_NPU_SMI = """#!/bin/sh
if [ "$FAKE_NPU_SMI_FAIL" = "1" ]; then
  echo "npu-smi: device query failed" >&2
  exit 1
fi
if [ "$FAKE_NPU_SMI_EMPTY" = "1" ]; then
  printf "+-----+------+\n| NPU | Name |\n+-----+------+\n"
  exit 0
fi
cat <<'EOF'
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B1               | OK            | 88.4        38                0    / 0             |
| 0                         | 0000:C1:00.0  | 0           0    / 0          3392 / 65536         |
+===========================+===============+====================================================+
EOF
"""

ACTIVE_NPU_CALLS = (
    "is_available",
    "device_count",
    "current_device",
    "set_device",
    "synchronize",
    "get_device_name",
    'device="npu',
    "device='npu",
    '.to("npu',
    ".to('npu",
    "torch.ones",
    "torch.zeros",
    "torch.empty",
    "torch.rand",
)


class _Installation:
    """A temporary directory holding the fake installation."""

    def __init__(self, directory: Path) -> None:
        self.root = directory
        package = directory / "ascend_diffrast"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(FAKE_INIT, encoding="utf-8")
        (package / "_fake_native.py").write_text(FAKE_NATIVE, encoding="utf-8")
        (package / "_ascend_diffrast_c.cpython-312-x86_64-linux-gnu.so").write_bytes(b"")
        # Two libraries that the fake RUNPATH resolves; the second one lives
        # outside the package directory, so a wrong separator would merge both
        # entries into one non-existent path.
        package_lib = package / "lib"
        package_lib.mkdir()
        (package_lib / "libfake_a.so").write_bytes(b"")
        outer_lib = directory / "lib64"
        outer_lib.mkdir()
        (outer_lib / "libfake_b.so").write_bytes(b"")
        (directory / "torch_npu.py").write_text(FAKE_TORCH_NPU, encoding="utf-8")
        tools = directory / "bin"
        tools.mkdir()
        for name, source in (("npu-smi", FAKE_NPU_SMI), ("readelf", FAKE_READELF), ("ldconfig", FAKE_LDCONFIG)):
            tool = tools / name
            tool.write_text(source, encoding="utf-8")
            tool.chmod(0o755)
        cann = directory / "cann" / "aarch64-linux" / "tikcpp" / "ascendc_kernel_cmake"
        cann.mkdir(parents=True)
        (cann / "ascendc.cmake").write_text("# stand-in\n", encoding="utf-8")
        # An existing CANN home without ascendc.cmake. A missing directory would
        # fail cann.ascend_home_path first and hide the cmake check.
        (directory / "empty-cann").mkdir()
        # Copy only the doctor package. Putting the checkout ``python/`` tree on
        # PYTHONPATH would also expose the generated egg-info, and the healthy
        # cell would then report a package version that the fake install does
        # not own.
        shutil.copytree(
            ROOT / "python" / "ascend_diffrast_doctor",
            directory / "ascend_diffrast_doctor",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    def environment(self, **extra):
        env = dict(os.environ)
        for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
            env.pop(key, None)
        env["PYTHONPATH"] = str(self.root)
        env["PYTHONNOUSERSITE"] = "1"
        env["PATH"] = os.pathsep.join([str(self.root / "bin"), env.get("PATH", "")])
        env["ASCEND_HOME_PATH"] = str(self.root / "cann")
        env.setdefault("FAKE_NATIVE_MODE", "error")
        # Healthy ELF defaults: two DT_NEEDED entries resolved through a
        # colon-separated RUNPATH, and an ABI flag that matches the torch
        # imported by the probes. Individual tests override these.
        env.setdefault("FAKE_RUNPATH", "$ORIGIN/lib:$ORIGIN/../lib64")
        env.setdefault("FAKE_NEEDED", "libfake_a.so:libfake_b.so")
        try:
            env.setdefault("FAKE_DYNSYMS", "cxx11" if _torch_cxx11_abi() else "mangled")
        except Exception:  # noqa: BLE001 - E2E tests skip when torch is absent
            env.setdefault("FAKE_DYNSYMS", "cxx11")
        for key, value in extra.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
        return env


def _helper_bin(installation):
    """Minimal system utilities needed by the fake tools, without readelf/ldconfig."""
    target = installation.root / "sysbin"
    target.mkdir(exist_ok=True)
    for name in ("sh", "cat", "sleep", "tr", "chmod"):
        source = Path("/bin") / name
        if not source.exists():
            source = Path("/usr/bin") / name
        link = target / name
        if source.exists() and not link.exists():
            link.symlink_to(source)
    return target


def _path_without(installation, *dropped):
    """PATH that contains only the fake tools, minus the named ones.

    The real ``readelf`` and ``ldconfig`` must not remain reachable, otherwise
    a missing-tool scenario would silently inspect the host instead of the
    stand-in.
    """
    source = installation.root / "bin"
    target = installation.root / ("bin-without-" + "-".join(dropped))
    if target.exists():
        shutil.rmtree(target)
    target.mkdir()
    for tool in source.iterdir():
        if tool.name in dropped:
            continue
        copied = target / tool.name
        copied.write_text(tool.read_text(encoding="utf-8"), encoding="utf-8")
        copied.chmod(0o755)
    return os.pathsep.join([str(target), str(_helper_bin(installation))])


def _run_doctor(installation, argv, **extra):
    completed = subprocess.run(
        [sys.executable, "-m", "ascend_diffrast_doctor", *argv],
        capture_output=True,
        text=True,
        env=installation.environment(**extra),
        cwd=str(installation.root),
        timeout=600,
    )
    report = None
    if "--json" in argv:
        report = json.loads(completed.stdout)
    return completed.returncode, report, completed.stdout, completed.stderr


def _status(report, check_id):
    for check in report["checks"]:
        if check["id"] == check_id:
            return check
    raise AssertionError(f"check {check_id} is missing from the report")


class ProbeSourceTests(unittest.TestCase):
    def test_passive_probe_contains_no_active_npu_call(self):
        for call in ACTIVE_NPU_CALLS:
            self.assertNotIn(call, dprobe.PASSIVE_PROBE, call)

    def test_passive_probe_never_touches_the_npu_namespace(self):
        # Importing torch_npu is part of the contract; reaching into the torch.npu
        # namespace or calling a method on it is not.
        self.assertNotIn("torch.npu", dprobe.PASSIVE_PROBE)
        self.assertNotIn(".npu.", dprobe.PASSIVE_PROBE)
        self.assertNotIn("npu(", dprobe.PASSIVE_PROBE)

    def test_active_probe_does_use_the_npu(self):
        self.assertIn("is_available", dprobe.DEVICE_TEST_PROBE)
        self.assertIn("device_count", dprobe.DEVICE_TEST_PROBE)
        self.assertIn("synchronize", dprobe.DEVICE_TEST_PROBE)

    def test_self_test_probe_calls_the_public_function(self):
        self.assertIn("dr.self_test()", dprobe.SELF_TEST_PROBE)


class HelperTests(unittest.TestCase):
    def test_native_error_classification(self):
        cases = {
            "undefined symbol: _ZN3c105ErrorC2ENS_14SourceLocationENSt7__cxx1112basic_stringIcEE": dc.EXIT_ABI,
            "libstdc++.so.6: version `GLIBCXX_3.4.30' not found": dc.EXIT_ABI,
            "libc.so.6: version `GLIBC_2.34' not found": dc.EXIT_ABI,
            "libascend_hal.so: cannot open shared object file: No such file or directory": dc.EXIT_LIBRARY,
            "No module named 'ascend_diffrast._ascend_diffrast_c'": dc.EXIT_LIBRARY,
            "wrong ELF class: ELFCLASS32": dc.EXIT_LIBRARY,
            "invalid ELF header": dc.EXIT_LIBRARY,
            "wrong architecture": dc.EXIT_LIBRARY,
            "something entirely unexpected": dc.EXIT_LIBRARY,
            None: dc.EXIT_LIBRARY,
        }
        for message, expected in cases.items():
            self.assertEqual(dc._classify_native_error(message)[0], expected, message)

    def test_npu_smi_parser_counts_devices_not_chips(self):
        text = (
            "| NPU   Name                | Health        |\n"
            "| Chip                      | Bus-Id        |\n"
            "| 0     910B1               | OK            |\n"
            "| 0                         | 0000:C1:00.0  |\n"
            "| 1     910B1               | OK            |\n"
            "| 1                         | 0000:C2:00.0  |\n"
        )
        self.assertEqual(dc._parse_npu_smi(text), {0: "910B1", 1: "910B1"})

    def test_npu_smi_25_5_5_ignores_chip_phy_id_subrows(self):
        text = textwrap.dedent("""\
            +------------------------------------------------------------------------------------------------+
            | npu-smi 25.5.5                   Version: 25.5.5                                               |
            +---------------------------+---------------+----------------------------------------------------+
            | NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
            | Chip  Phy-ID              | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
            +===========================+===============+====================================================+
            | 2     Ascend910           | OK            | 170.8       51                0    / 0             |
            | 0     4                   | 0000:0A:00.0  | 0           0    / 0          3134 / 65536         |
            +------------------------------------------------------------------------------------------------+
            | 2     Ascend910           | OK            | -           49                0    / 0             |
            | 1     5                   | 0000:0B:00.0  | 0           0    / 0          2874 / 65536         |
            +===========================+===============+====================================================+
            | 3     Ascend910           | OK            | 168.0       48                0    / 0             |
            | 0     6                   | 0000:0C:00.0  | 0           0    / 0          3000 / 65536         |
            +===========================+===============+====================================================+
        """)
        self.assertEqual(dc._parse_npu_smi(text), {2: "Ascend910", 3: "Ascend910"})

    def test_npu_smi_parser_ignores_headers_and_empty_tables(self):
        self.assertEqual(dc._parse_npu_smi("| NPU   Name | Health |"), {})
        self.assertEqual(dc._parse_npu_smi(""), {})

    def test_exit_code_is_the_first_failing_check(self):
        checks = [
            dc.Check("python.version", dc.STATUS_OK, "fine"),
            dc.Check("torch.present", dc.STATUS_FAIL, "missing", code=dc.EXIT_RUNTIME),
            dc.Check("extension.load", dc.STATUS_FAIL, "broken", code=dc.EXIT_ABI),
        ]
        report = dreport.build_report(checks, dc.Options())
        self.assertEqual(report["exit_code"], dc.EXIT_RUNTIME)
        self.assertFalse(report["ok"])
        self.assertEqual(len(report["remediation"]), 0)

    def test_warnings_do_not_change_the_exit_code(self):
        checks = [
            dc.Check("torch.version", dc.STATUS_WARN, "differs", remediation="install the pin"),
            dc.Check("extension.load", dc.STATUS_UNKNOWN, "unknown"),
        ]
        report = dreport.build_report(checks, dc.Options())
        self.assertEqual(report["exit_code"], dc.EXIT_OK)
        self.assertTrue(report["ok"])

    def test_check_order_covers_the_contract(self):
        required = {
            "python.version",
            "python.architecture",
            "torch.present",
            "torch.version",
            "torch_npu.present",
            "torch_npu.version",
            "cann.ascend_home_path",
            "cann.ascendc_cmake",
            "npu_smi.present",
            "extension.load",
            "package.import_origin",
            "extension.elf",
            "extension.abi",
            "device.count_name",
            "package.version",
            "device.active_test",
            "self_test",
        }
        self.assertTrue(required.issubset(set(dc.CHECK_ORDER)), required - set(dc.CHECK_ORDER))
        self.assertEqual(len(dc.CHECK_ORDER), len(set(dc.CHECK_ORDER)))
        # The causal order is part of the contract: the first fail decides the
        # exit code. Comparing the report only against CHECK_ORDER would miss a
        # silent reordering of the implementation.
        self.assertEqual(tuple(dc.CHECK_ORDER), EXPECTED_CHECK_ORDER)


class UsageTests(unittest.TestCase):
    def _main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = dcli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_missing_command_is_a_usage_error(self):
        code, _, err = self._main([])
        self.assertEqual(code, dc.EXIT_USAGE)
        self.assertIn("error", err)

    def test_unknown_command_is_a_usage_error(self):
        code, _, _ = self._main(["bogus"])
        self.assertEqual(code, dc.EXIT_USAGE)

    def test_unknown_option_is_a_usage_error(self):
        code, _, _ = self._main(["doctor", "--bogus"])
        self.assertEqual(code, dc.EXIT_USAGE)

    def test_non_positive_timeout_is_a_usage_error(self):
        code, _, err = self._main(["doctor", "--timeout", "0"])
        self.assertEqual(code, dc.EXIT_USAGE)
        self.assertIn("--timeout", err)

    def test_non_finite_timeout_is_a_usage_error(self):
        for value in ("inf", "-inf", "nan"):
            code, out, err = self._main(["doctor", "--timeout", value])
            self.assertEqual(code, dc.EXIT_USAGE, value)
            self.assertIn("--timeout", err)
            self.assertNotIn("Traceback", err)
            self.assertEqual(out, "")

    def test_help_exits_zero(self):
        code, out, _ = self._main(["doctor", "--help"])
        self.assertEqual(code, dc.EXIT_OK)
        self.assertIn("--device-test", out)
        self.assertIn("--self-test", out)


class NoTorchTests(unittest.TestCase):
    """The doctor must work when torch, torch_npu and the extension are absent."""

    def test_runs_without_torch_and_reports_missing_runtime(self):
        source = textwrap.dedent(
            """
            import sys


            class _Blocker:
                def find_spec(self, name, path=None, target=None):
                    if name.split(".")[0] in ("torch", "torch_npu"):
                        raise ModuleNotFoundError("No module named %r" % name, name=name)
                    return None


            sys.meta_path.insert(0, _Blocker())
            from ascend_diffrast_doctor.cli import main
            sys.exit(main(["doctor", "--json"]))
            """
        )
        env = dict(os.environ)
        for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
            env.pop(key, None)
        env["PYTHONPATH"] = str(ROOT / "python")
        env["PYTHONNOUSERSITE"] = "1"
        env.pop("ASCEND_HOME_PATH", None)
        completed = subprocess.run(
            [sys.executable, "-c", source],
            capture_output=True,
            text=True,
            env=env,
            cwd=tempfile.gettempdir(),
            timeout=300,
        )
        self.assertEqual(completed.returncode, dc.EXIT_RUNTIME, completed.stderr)
        self.assertNotIn("Traceback", completed.stderr)
        report = json.loads(completed.stdout)
        self.assertEqual(report["schema"], dreport.SCHEMA)
        self.assertEqual(_status(report, "torch.present")["status"], dc.STATUS_FAIL)
        self.assertEqual(_status(report, "torch_npu.present")["status"], dc.STATUS_FAIL)
        self.assertEqual(_status(report, "extension.load")["status"], dc.STATUS_SKIP)
        self.assertEqual(_status(report, "device.active_test")["status"], dc.STATUS_SKIP)
        self.assertEqual(_status(report, "self_test")["status"], dc.STATUS_SKIP)
        self.assertTrue(report["remediation"])


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch is required for the import probes")
class EndToEndTests(unittest.TestCase):
    """Exit codes driven through a fake installation."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="diffrast-doctor-tests-")
        cls.installation = _Installation(Path(cls._tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_healthy_installation_exits_zero(self):
        code, report, _, stderr = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="ok",
        )
        self.assertEqual(code, dc.EXIT_OK, stderr)
        self.assertTrue(report["ok"])
        self.assertEqual(_status(report, "extension.load")["status"], dc.STATUS_OK)
        self.assertEqual(_status(report, "extension.elf")["status"], dc.STATUS_OK)
        self.assertEqual(_status(report, "extension.abi")["status"], dc.STATUS_OK)
        self.assertEqual(_status(report, "device.count_name")["status"], dc.STATUS_OK)
        self.assertEqual(_status(report, "device.active_test")["status"], dc.STATUS_SKIP)
        self.assertEqual(_status(report, "self_test")["status"], dc.STATUS_SKIP)
        # The fake tree has no distribution metadata of its own. A checkout
        # egg-info must not leak in and turn this into a false OK.
        version = _status(report, "package.version")
        self.assertEqual(version["status"], dc.STATUS_WARN)
        self.assertIsNone(version["details"]["metadata"])
        elf = _status(report, "extension.elf")["details"]
        self.assertEqual(elf["needed"], ["libfake_a.so", "libfake_b.so"])
        self.assertEqual(elf["missing"], [])
        self.assertTrue(any(path.endswith("/lib") or path.endswith("/lib64") for path in elf["search_dirs"]))

    def test_missing_shared_library_exits_three(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="error",
            FAKE_NATIVE_ERROR=(
                "libascend_hal.so: cannot open shared object file: No such file or directory"
            ),
        )
        self.assertEqual(code, dc.EXIT_LIBRARY)
        check = _status(report, "extension.load")
        self.assertEqual(check["status"], dc.STATUS_FAIL)
        self.assertEqual(check["code"], dc.EXIT_LIBRARY)
        self.assertIn("libascend_hal.so", check["details"]["error"])

    def test_missing_extension_module_exits_three(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="error",
            FAKE_NATIVE_ERROR="No module named 'ascend_diffrast._ascend_diffrast_c'",
        )
        self.assertEqual(code, dc.EXIT_LIBRARY)
        self.assertEqual(_status(report, "extension.load")["code"], dc.EXIT_LIBRARY)

    def test_abi_mismatch_exits_two(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="error",
            FAKE_NATIVE_ERROR=(
                "undefined symbol: "
                "_ZN3c105ErrorC2ENS_14SourceLocationENSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE"
            ),
        )
        self.assertEqual(code, dc.EXIT_ABI)
        self.assertEqual(_status(report, "extension.load")["code"], dc.EXIT_ABI)

    def test_missing_cann_exits_one(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="ok",
            ASCEND_HOME_PATH=None,
        )
        self.assertEqual(code, dc.EXIT_RUNTIME)
        self.assertEqual(_status(report, "cann.ascend_home_path")["status"], dc.STATUS_FAIL)

    def test_absent_ascendc_cmake_exits_one(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="ok",
            ASCEND_HOME_PATH=str(self.installation.root / "empty-cann"),
        )
        self.assertEqual(code, dc.EXIT_RUNTIME)
        self.assertEqual(_status(report, "cann.ascend_home_path")["status"], dc.STATUS_OK)
        self.assertEqual(_status(report, "cann.ascendc_cmake")["status"], dc.STATUS_FAIL)
        self.assertEqual(report["exit_reason"], "missing runtime")
        first_fail = next(check for check in report["checks"] if check["status"] == dc.STATUS_FAIL)
        self.assertEqual(first_fail["id"], "cann.ascendc_cmake")

    def test_no_device_reported_exits_four(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="ok",
            FAKE_NPU_SMI_EMPTY="1",
        )
        self.assertEqual(code, dc.EXIT_DEVICE)
        self.assertEqual(_status(report, "device.count_name")["status"], dc.STATUS_FAIL)

    def test_failing_npu_smi_exits_four(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="ok",
            FAKE_NPU_SMI_FAIL="1",
        )
        self.assertEqual(code, dc.EXIT_DEVICE)
        self.assertEqual(_status(report, "device.count_name")["code"], dc.EXIT_DEVICE)

    def test_failing_self_test_exits_five(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json", "--self-test"],
            FAKE_NATIVE_MODE="ok",
            FAKE_SELF_TEST_OK="0",
        )
        self.assertEqual(code, dc.EXIT_SELFTEST)
        check = _status(report, "self_test")
        self.assertEqual(check["status"], dc.STATUS_FAIL)
        self.assertIn("simulated self test failure", check["summary"])

    def test_passing_self_test_exits_zero(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json", "--self-test"],
            FAKE_NATIVE_MODE="ok",
            FAKE_SELF_TEST_OK="1",
        )
        self.assertEqual(code, dc.EXIT_OK)
        self.assertEqual(_status(report, "self_test")["status"], dc.STATUS_OK)

    def test_device_test_runs_only_when_requested(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json", "--device-test"],
            FAKE_NATIVE_MODE="ok",
        )
        self.assertEqual(_status(report, "device.active_test")["status"], dc.STATUS_FAIL)
        self.assertEqual(code, dc.EXIT_DEVICE)

    def test_text_output_lists_every_check(self):
        code, _, out, _ = _run_doctor(
            self.installation,
            ["doctor"],
            FAKE_NATIVE_MODE="ok",
        )
        self.assertEqual(code, dc.EXIT_OK)
        for check_id in dc.CHECK_ORDER:
            self.assertIn(check_id, out)
        self.assertIn(dreport.SCHEMA, out)
        self.assertIn("exit code 0", out)

    def test_report_shape_is_stable(self):
        _, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="ok",
        )
        self.assertEqual(
            set(report),
            {"schema", "ok", "exit_code", "exit_reason", "summary", "environment", "checks", "remediation"},
        )
        self.assertEqual([check["id"] for check in report["checks"]], list(EXPECTED_CHECK_ORDER))
        for check in report["checks"]:
            self.assertEqual(
                set(check),
                {"id", "status", "code", "summary", "details", "remediation"},
            )
            self.assertIn(check["status"], {dc.STATUS_OK, dc.STATUS_WARN, dc.STATUS_FAIL, dc.STATUS_SKIP, dc.STATUS_UNKNOWN})

    def test_text_report_prints_the_original_load_error(self):
        error = "libascend_hal.so: cannot open shared object file: No such file or directory"
        code, _, out, _ = _run_doctor(
            self.installation,
            ["doctor"],
            FAKE_NATIVE_MODE="error",
            FAKE_NATIVE_ERROR=error,
        )
        self.assertEqual(code, dc.EXIT_LIBRARY)
        self.assertIn(error, out)
        self.assertIn("error:", out)
        json_code, report, json_out, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="error",
            FAKE_NATIVE_ERROR=error,
        )
        self.assertEqual(json_code, code)
        self.assertIn(error, _status(report, "extension.load")["details"]["error"])
        self.assertIn(error, json_out)

    def test_colon_separated_runpath_resolves_both_origin_directories(self):
        code, report, _, stderr = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="ok",
            FAKE_RUNPATH="$ORIGIN/lib:$ORIGIN/../lib64",
            FAKE_NEEDED="libfake_a.so:libfake_b.so",
        )
        self.assertEqual(code, dc.EXIT_OK, stderr)
        check = _status(report, "extension.elf")
        self.assertEqual(check["status"], dc.STATUS_OK, check)
        self.assertEqual(check["details"]["missing"], [])
        # A comma split would keep both directories in one non-existent path.
        self.assertGreaterEqual(len(check["details"]["search_dirs"]), 2)

    def test_comma_separated_runpath_does_not_resolve_origin_directories(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="ok",
            FAKE_RUNPATH="$ORIGIN/lib,$ORIGIN/../lib64",
            FAKE_NEEDED="libfake_a.so:libfake_b.so",
            FAKE_LDCONFIG="",
        )
        # The extension still loaded, so an unresolved DT_NEEDED is a warning.
        # Accepting a comma as a separator would hide this case.
        self.assertEqual(code, dc.EXIT_OK)
        check = _status(report, "extension.elf")
        self.assertEqual(check["status"], dc.STATUS_WARN, check)
        self.assertEqual(sorted(check["details"]["missing"]), ["libfake_a.so", "libfake_b.so"])

    def test_rpath_and_origin_braces_are_expanded(self):
        code, report, _, stderr = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="ok",
            FAKE_RUNPATH=None,
            FAKE_RPATH="${ORIGIN}/lib:${ORIGIN}/../lib64",
            FAKE_NEEDED="libfake_a.so:libfake_b.so",
        )
        self.assertEqual(code, dc.EXIT_OK, stderr)
        self.assertEqual(_status(report, "extension.elf")["status"], dc.STATUS_OK)

    def test_unresolved_dt_needed_fails_when_the_extension_did_not_load(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="error",
            FAKE_NATIVE_ERROR="something entirely unexpected",
            FAKE_NEEDED="libdefinitely_missing_v071.so",
            FAKE_RUNPATH="$ORIGIN/missing",
            FAKE_LDCONFIG="",
        )
        self.assertEqual(code, dc.EXIT_LIBRARY)
        check = _status(report, "extension.elf")
        self.assertEqual(check["status"], dc.STATUS_FAIL)
        self.assertEqual(check["code"], dc.EXIT_LIBRARY)
        self.assertIn("libdefinitely_missing_v071.so", check["details"]["missing"])

    def test_unresolved_dt_needed_is_a_warning_when_the_extension_loaded(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="ok",
            FAKE_NEEDED="libdefinitely_missing_v071.so",
            FAKE_RUNPATH="$ORIGIN/missing",
            FAKE_LDCONFIG="",
        )
        self.assertEqual(code, dc.EXIT_OK)
        check = _status(report, "extension.elf")
        self.assertEqual(check["status"], dc.STATUS_WARN)
        self.assertIn("libdefinitely_missing_v071.so", check["details"]["missing"])

    def test_ldconfig_resolves_a_library_outside_runpath(self):
        cached = self.installation.root / "cached-lib"
        cached.mkdir(exist_ok=True)
        library = cached / "libfake_c.so"
        library.write_bytes(b"")
        code, report, _, stderr = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="ok",
            FAKE_NEEDED="libfake_c.so",
            FAKE_RUNPATH="$ORIGIN/missing",
            FAKE_LDCONFIG=f"libfake_c.so={library}",
        )
        self.assertEqual(code, dc.EXIT_OK, stderr)
        self.assertEqual(_status(report, "extension.elf")["status"], dc.STATUS_OK)

    def test_stale_ldconfig_entry_does_not_count_as_resolved(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="error",
            FAKE_NATIVE_ERROR="something entirely unexpected",
            FAKE_NEEDED="libfake_stale.so",
            FAKE_RUNPATH="$ORIGIN/missing",
            FAKE_LDCONFIG="libfake_stale.so=/no/such/libfake_stale.so",
        )
        check = _status(report, "extension.elf")
        self.assertEqual(check["status"], dc.STATUS_FAIL)
        self.assertIn("libfake_stale.so", check["details"]["missing"])
        self.assertEqual(code, dc.EXIT_LIBRARY)

    def test_abi_flag_mismatch_exits_two(self):
        opposite = "mangled" if _torch_cxx11_abi() else "cxx11"
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="ok",
            FAKE_DYNSYMS=opposite,
        )
        self.assertEqual(code, dc.EXIT_ABI)
        check = _status(report, "extension.abi")
        self.assertEqual(check["status"], dc.STATUS_FAIL)
        self.assertEqual(check["code"], dc.EXIT_ABI)
        self.assertNotEqual(check["details"]["torch"], check["details"]["extension"])

    def test_wrong_elf_class_is_a_library_error_not_an_abi_mismatch(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="error",
            FAKE_NATIVE_ERROR="wrong ELF class: ELFCLASS32",
        )
        self.assertEqual(code, dc.EXIT_LIBRARY)
        check = _status(report, "extension.load")
        self.assertEqual(check["code"], dc.EXIT_LIBRARY)
        self.assertIn("architecture", check["summary"])
        self.assertIn("ELFCLASS32", check["details"]["error"])

    def test_invalid_elf_header_is_a_library_error_not_an_abi_mismatch(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="error",
            FAKE_NATIVE_ERROR="invalid ELF header",
        )
        self.assertEqual(code, dc.EXIT_LIBRARY)
        check = _status(report, "extension.load")
        self.assertEqual(check["code"], dc.EXIT_LIBRARY)
        self.assertNotEqual(check["code"], dc.EXIT_ABI)
        self.assertIn("architecture", check["summary"])
        self.assertIn("invalid ELF header", check["details"]["error"])

    def test_wrong_architecture_is_a_library_error_not_an_abi_mismatch(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="error",
            FAKE_NATIVE_ERROR="wrong architecture",
        )
        self.assertEqual(code, dc.EXIT_LIBRARY)
        check = _status(report, "extension.load")
        self.assertEqual(check["code"], dc.EXIT_LIBRARY)
        self.assertNotEqual(report["exit_code"], dc.EXIT_ABI)
        self.assertIn("wrong architecture", check["details"]["error"])

    def test_missing_readelf_is_unknown_and_does_not_claim_an_abi_mismatch(self):
        code, report, _, stderr = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="ok",
            PATH=_path_without(self.installation, "readelf"),
        )
        self.assertEqual(code, dc.EXIT_OK, stderr)
        self.assertEqual(_status(report, "extension.elf")["status"], dc.STATUS_UNKNOWN)
        abi = _status(report, "extension.abi")
        self.assertEqual(abi["status"], dc.STATUS_UNKNOWN)
        self.assertNotEqual(abi["status"], dc.STATUS_FAIL)
        self.assertNotEqual(report["exit_code"], dc.EXIT_ABI)

    def test_failing_readelf_is_unknown_not_an_abi_mismatch(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="ok",
            FAKE_READELF_FAIL="1",
        )
        self.assertEqual(code, dc.EXIT_OK)
        self.assertEqual(_status(report, "extension.elf")["status"], dc.STATUS_UNKNOWN)
        self.assertEqual(_status(report, "extension.abi")["status"], dc.STATUS_UNKNOWN)

    def test_missing_ldconfig_does_not_invent_a_missing_library(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="error",
            FAKE_NATIVE_ERROR="something entirely unexpected",
            FAKE_NEEDED="libonly_in_ldconfig.so",
            FAKE_RUNPATH="$ORIGIN/missing",
            PATH=_path_without(self.installation, "ldconfig"),
        )
        check = _status(report, "extension.elf")
        self.assertEqual(check["status"], dc.STATUS_UNKNOWN)
        self.assertNotEqual(check["status"], dc.STATUS_FAIL)
        # The load failure still decides the exit code.
        self.assertEqual(code, dc.EXIT_LIBRARY)

    def test_failing_ldconfig_is_unknown_when_a_needed_library_is_unresolved(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="ok",
            FAKE_NEEDED="libonly_in_ldconfig.so",
            FAKE_RUNPATH="$ORIGIN/missing",
            FAKE_LDCONFIG_FAIL="1",
        )
        self.assertEqual(code, dc.EXIT_OK)
        self.assertEqual(_status(report, "extension.elf")["status"], dc.STATUS_UNKNOWN)

    def test_readelf_timeout_is_unknown(self):
        code, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json", "--timeout", "8"],
            FAKE_NATIVE_MODE="ok",
            FAKE_READELF_SLEEP="12",
        )
        self.assertEqual(code, dc.EXIT_OK)
        self.assertEqual(_status(report, "extension.elf")["status"], dc.STATUS_UNKNOWN)

    def test_import_probe_timeout_is_a_library_failure_with_a_timeout_summary(self):
        # The contract has no timeout code. An unfinished import probe is
        # reported as a library failure, and the summary must say that the
        # probe timed out rather than that a library is missing.
        sleeper = self.installation.root / "torch.py"
        sleeper.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
        try:
            code, report, _, stderr = _run_doctor(
                self.installation,
                ["doctor", "--json", "--timeout", "1"],
                FAKE_NATIVE_MODE="ok",
            )
        finally:
            sleeper.unlink(missing_ok=True)
        self.assertEqual(code, dc.EXIT_LIBRARY, stderr)
        check = _status(report, "extension.load")
        self.assertEqual(check["status"], dc.STATUS_FAIL)
        self.assertEqual(check["code"], dc.EXIT_LIBRARY)
        self.assertTrue(check["details"]["timed_out"])
        self.assertIn("timed out", check["summary"])
        self.assertNotIn("missing", check["summary"])

    def test_unknown_status_is_labelled_unknown_in_text(self):
        code, _, out, _ = _run_doctor(
            self.installation,
            ["doctor"],
            FAKE_NATIVE_MODE="ok",
            PATH=_path_without(self.installation, "readelf"),
        )
        self.assertEqual(code, dc.EXIT_OK)
        self.assertIn("[UNKNOWN] extension.elf", out)
        self.assertNotIn("[UNKN]", out)

    def test_secret_environment_values_are_redacted(self):
        secret = "v07103-secret-token-do-not-leak"
        access = "v07103-access-token-do-not-leak"
        error = f"loader failed while HF_TOKEN={secret} ACCESS_TOKEN={access}"
        code, report, json_out, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="error",
            FAKE_NATIVE_ERROR=error,
            HF_TOKEN=secret,
            ACCESS_TOKEN=access,
        )
        self.assertEqual(code, dc.EXIT_LIBRARY)
        self.assertNotIn(secret, json_out)
        self.assertNotIn(access, json_out)
        self.assertIn("<redacted>", json_out)
        _, _, text_out, _ = _run_doctor(
            self.installation,
            ["doctor"],
            FAKE_NATIVE_MODE="error",
            FAKE_NATIVE_ERROR=error,
            HF_TOKEN=secret,
            ACCESS_TOKEN=access,
        )
        self.assertNotIn(access, text_out)
        self.assertNotIn(secret, text_out)
        self.assertIn("<redacted>", text_out)
        self.assertNotIn(secret, json.dumps(report))

    def test_passive_run_does_not_request_active_checks(self):
        _, report, _, _ = _run_doctor(
            self.installation,
            ["doctor", "--json"],
            FAKE_NATIVE_MODE="ok",
        )
        self.assertEqual(_status(report, "device.active_test")["status"], dc.STATUS_SKIP)
        self.assertEqual(_status(report, "self_test")["status"], dc.STATUS_SKIP)
        self.assertFalse(report["environment"]["options"]["device_test"])
        self.assertFalse(report["environment"]["options"]["self_test"])


if __name__ == "__main__":
    unittest.main()
