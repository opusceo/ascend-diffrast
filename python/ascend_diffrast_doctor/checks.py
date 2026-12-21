"""Diagnostics behind ``ascend-diffrast doctor``.

Every check is passive unless it is explicitly marked as active. The passive
checks only look at the file system, at installed distribution metadata, at
``npu-smi info`` output and at the ELF headers of the compiled extension; they
never create an NPU context and never launch a kernel. The two active checks
run only when ``--device-test`` or ``--self-test`` is passed.

The checks are evaluated in a fixed causal order and the process exit code is
the code of the first failing check in that order.
"""
from __future__ import annotations

import ast
import dataclasses
import importlib.metadata
import importlib.util
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .probe import DEVICE_TEST_PROBE, PASSIVE_PROBE, SELF_TEST_PROBE, run_probe

__all__ = [
    "Check",
    "Options",
    "run_checks",
    "STATUS_FAIL",
    "STATUS_OK",
    "STATUS_SKIP",
    "STATUS_UNKNOWN",
    "STATUS_WARN",
    "EXIT_ABI",
    "EXIT_DEVICE",
    "EXIT_LIBRARY",
    "EXIT_OK",
    "EXIT_RUNTIME",
    "EXIT_SELFTEST",
    "EXIT_USAGE",
]

STATUS_OK = "ok"
STATUS_WARN = "warn"
STATUS_FAIL = "fail"
STATUS_SKIP = "skip"
STATUS_UNKNOWN = "unknown"

EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_ABI = 2
EXIT_LIBRARY = 3
EXIT_DEVICE = 4
EXIT_SELFTEST = 5
EXIT_USAGE = 64

PACKAGE_NAME = "ascend_diffrast"
MIN_PYTHON = (3, 11)
SUPPORTED_MACHINES = ("aarch64", "x86_64")
CANN_CMAKE_RELATIVE = ("aarch64-linux", "tikcpp", "ascendc_kernel_cmake", "ascendc.cmake")
CANN_CMAKE_ALTERNATIVES = ("x86_64-linux", "arm64-linux")
EXTENSION_GLOB = "_ascend_diffrast_c*.so"
DEFAULT_LIBRARY_DIRS = (
    "/lib",
    "/lib64",
    "/usr/lib",
    "/usr/lib64",
    "/usr/local/lib",
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib/aarch64-linux-gnu",
)

_NPU_SMI_ROW = re.compile(r"^\|\s*(\d+)\s+([^\s|]+)\s*\|")
_NPU_SMI_HEADERS = {"name", "chip", "npu", "id", "bus-id", "health", "power(w)", "temp(c)"}
_NEEDED = re.compile(r"\(NEEDED\)\s+Shared library: \[([^\]]*)\]")
_RUNPATH = re.compile(r"\((?:RUNPATH|RPATH)\)\s+Library r(?:un)?path: \[([^\]]*)\]")
_LDCONFIG_ROW = re.compile(r"^\s*(\S+)\s+\([^)]*\)\s*=>\s*(\S+)\s*$")
_REQUIREMENT = re.compile(r"^\s*([A-Za-z0-9_.-]+)\s*==\s*([^\s;]+)")


@dataclasses.dataclass
class Options:
    """Command line options that influence which checks run."""

    device_test: bool = False
    self_test: bool = False
    timeout: float = 120.0


@dataclasses.dataclass
class Check:
    """One diagnostic result."""

    id: str
    status: str
    summary: str
    code: Optional[int] = None
    details: Dict[str, Any] = dataclasses.field(default_factory=dict)
    remediation: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status,
            "code": self.code,
            "summary": self.summary,
            "details": self.details,
            "remediation": self.remediation,
        }


class _State:
    """Shared, lazily computed context of a single doctor run."""

    def __init__(self, options: Options) -> None:
        self.options = options
        self.package_dir: Optional[Path] = None
        self.package_origin: Optional[str] = None
        self.extension_path: Optional[Path] = None
        self._probe: Optional[Dict[str, Any]] = None

    def probe(self) -> Dict[str, Any]:
        if self._probe is None:
            self._probe = run_probe(PASSIVE_PROBE, timeout=self.options.timeout)
        return self._probe

    def native_loaded(self) -> bool:
        """True when the probe reports a loaded extension; never probes without torch."""
        if not _module_present("torch"):
            return False
        return bool(self.probe().get("native_available"))


def _normalise(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def _distribution_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except Exception:  # noqa: BLE001 - a missing distribution is a normal outcome
        return None


def _declared_requirements() -> Dict[str, str]:
    """Pinned runtime requirements as declared by the installed distribution."""
    try:
        raw = importlib.metadata.requires(PACKAGE_NAME) or []
    except Exception:  # noqa: BLE001 - the distribution may not be installed
        return {}
    declared: Dict[str, str] = {}
    for item in raw:
        if "extra" in item:
            continue
        match = _REQUIREMENT.match(item)
        if match:
            declared[_normalise(match.group(1))] = match.group(2)
    return declared


def _base_version(version: Optional[str]) -> Optional[str]:
    if not version:
        return None
    return version.split("+", 1)[0].strip()


def _module_present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:  # noqa: BLE001 - a broken finder must not abort the doctor
        return False


def _source_version(init_path: Path) -> Optional[str]:
    """Read ``__version__`` from the source without importing the package."""
    try:
        tree = ast.parse(init_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return None
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if (
                isinstance(target, ast.Name)
                and target.id == "__version__"
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                return node.value.value
    return None


def _classify_native_error(message: Optional[str]) -> Tuple[int, str]:
    """Map the original extension import error onto a contract exit code."""
    text = (message or "").lower()
    if "undefined symbol" in text or "glibcxx_" in text or "glibc_" in text:
        return EXIT_ABI, "the dynamic loader reports an ABI mismatch"
    if "cannot open shared object file" in text:
        return EXIT_LIBRARY, "a shared library required by the extension is missing"
    if "no module named" in text:
        return EXIT_LIBRARY, "the compiled extension module is not installed"
    if (
        "wrong elf class" in text
        or "invalid elf header" in text
        or "elf file class" in text
        or "wrong architecture" in text
    ):
        # An architecture or ELF-class mismatch is a library problem, not an
        # ABI mismatch: the contract reserves code 2 for a positive ABI proof.
        return EXIT_LIBRARY, "the compiled extension is not a compatible ELF object for this architecture"
    return EXIT_LIBRARY, "the extension could not be loaded and the cause was not recognised"


def _probe_timed_out(probe: Dict[str, Any]) -> bool:
    """True when a probe was killed by the timeout instead of failing on its own."""
    return str(probe.get("probe_error") or "").startswith("probe timed out")


def _run_tool(command: List[str], timeout: float) -> Tuple[Optional[int], str, str]:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, "", f"{type(exc).__name__}: {exc}"
    return completed.returncode, completed.stdout, completed.stderr


def _ldconfig_index(timeout: float) -> Tuple[Dict[str, str], Optional[str]]:
    """Return the ldconfig cache and an error string when the tool cannot be used.

    A missing or failing ``ldconfig`` must not be treated as an empty cache:
    that would turn an incomplete inspection into a false claim that a
    dependency is absent.
    """
    executable = shutil.which("ldconfig")
    if executable is None:
        return {}, "ldconfig is not available"
    code, out, err = _run_tool([executable, "-p"], timeout)
    if code != 0:
        return {}, err or f"ldconfig failed with exit code {code}"
    index: Dict[str, str] = {}
    for line in out.splitlines():
        match = _LDCONFIG_ROW.match(line)
        if not match:
            continue
        path = match.group(2)
        # A stale cache entry whose file is gone is not a resolved dependency.
        if Path(path).exists():
            index.setdefault(match.group(1), path)
    return index, None


def _resolve_library(
    name: str,
    runpath_dirs: List[str],
    index: Dict[str, str],
) -> Optional[str]:
    for directory in runpath_dirs:
        candidate = Path(directory) / name
        if candidate.exists():
            return str(candidate)
    cached = index.get(name)
    if cached and Path(cached).exists():
        return cached
    for directory in DEFAULT_LIBRARY_DIRS:
        candidate = Path(directory) / name
        if candidate.exists():
            return str(candidate)
    return None


def _detect_cxx11_abi(path: Path, timeout: float) -> Optional[bool]:
    """True when the extension was built with ``_GLIBCXX_USE_CXX11_ABI=1``."""
    executable = shutil.which("readelf")
    if executable is None:
        return None
    code, out, _ = _run_tool([executable, "--dyn-syms", "-W", str(path)], timeout)
    if code != 0:
        return None
    mangled = False
    for line in out.splitlines():
        if "__cxx11" in line:
            return True
        if "_ZN" in line or "_ZT" in line:
            mangled = True
    return False if mangled else None


_PCI_BUS = re.compile(r"[0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9A-Fa-f]")


def _parse_npu_smi(text: str) -> Dict[int, str]:
    devices: Dict[int, str] = {}
    for line in text.splitlines():
        match = _NPU_SMI_ROW.match(line)
        if not match:
            continue
        name = match.group(2)
        if name.lower() in _NPU_SMI_HEADERS:
            continue
        # npu-smi 25.5.5 emits Chip/Phy-ID sub-rows (numeric second column + PCI bus ID)
        # underneath each NPU header row. Only count actual NPU device rows.
        if name.isdigit() or _PCI_BUS.search(line):
            continue
        devices.setdefault(int(match.group(1)), name)
    return devices


def _check_python_version(state: _State) -> Check:
    version = ".".join(str(part) for part in sys.version_info[:3])
    details = {
        "version": version,
        "implementation": platform.python_implementation(),
        "minimum": ".".join(str(part) for part in MIN_PYTHON),
    }
    if sys.version_info[:2] >= MIN_PYTHON:
        return Check("python.version", STATUS_OK, f"{details['implementation']} {version}", details=details)
    return Check(
        "python.version",
        STATUS_FAIL,
        f"{details['implementation']} {version} is older than the declared minimum",
        code=EXIT_RUNTIME,
        details=details,
        remediation=f"install CPython {details['minimum']} or newer; the package declares requires-python >= {details['minimum']}",
    )


def _check_python_architecture(state: _State) -> Check:
    machine = platform.machine()
    details: Dict[str, Any] = {"machine": machine, "supported": list(SUPPORTED_MACHINES)}
    if machine in SUPPORTED_MACHINES:
        if machine != "aarch64":
            details["note"] = (
                "only packaging is supported on this architecture; the Ascend kernels need aarch64"
            )
        return Check("python.architecture", STATUS_OK, machine, details=details)
    return Check(
        "python.architecture",
        STATUS_FAIL,
        f"unsupported machine {machine}",
        code=EXIT_RUNTIME,
        details=details,
        remediation="run the package on an aarch64 Ascend host; only packaging is supported on x86_64",
    )


def _check_package_present(state: _State) -> Check:
    spec = None
    try:
        spec = importlib.util.find_spec(PACKAGE_NAME)
    except Exception as exc:  # noqa: BLE001 - reported, never fatal
        return Check(
            "package.present",
            STATUS_FAIL,
            "the package could not be located",
            code=EXIT_RUNTIME,
            details={"error": f"{type(exc).__name__}: {exc}"},
            remediation=f"install the package: python -m pip install --no-build-isolation --no-deps .",
        )
    if spec is None or not spec.origin:
        return Check(
            "package.present",
            STATUS_FAIL,
            f"{PACKAGE_NAME} is not importable",
            code=EXIT_RUNTIME,
            details={"origin": None},
            remediation="install the package into the interpreter that runs this command",
        )
    state.package_origin = spec.origin
    state.package_dir = Path(spec.origin).resolve().parent
    return Check(
        "package.present",
        STATUS_OK,
        f"{PACKAGE_NAME} found at {state.package_dir}",
        details={"origin": spec.origin},
    )


def _check_module_present(module: str, distribution: str, state: _State) -> Check:
    check_id = f"{module}.present"
    if _module_present(module):
        return Check(check_id, STATUS_OK, f"{module} is installed", details={"module": module})
    return Check(
        check_id,
        STATUS_FAIL,
        f"{module} is not installed",
        code=EXIT_RUNTIME,
        details={"module": module, "distribution": distribution},
        remediation=f"install the preinstalled Ascend stack, including {distribution}",
    )


def _check_module_version(
    module: str,
    distribution: str,
    state: _State,
) -> Check:
    check_id = f"{module}.version"
    if not _module_present(module):
        return Check(check_id, STATUS_SKIP, f"{module} is not installed", details={"module": module})
    installed = _distribution_version(distribution)
    declared = _declared_requirements().get(_normalise(distribution))
    details = {
        "module": module,
        "distribution": distribution,
        "installed": installed,
        "declared": declared,
    }
    if installed is None:
        return Check(check_id, STATUS_UNKNOWN, f"no distribution metadata for {distribution}", details=details)
    if declared is None:
        if _distribution_version(PACKAGE_NAME) is None:
            summary = (
                "the ascend_diffrast distribution metadata is not installed, "
                "so the declared pin cannot be read"
            )
        else:
            summary = f"the installed ascend_diffrast metadata declares no pinned {distribution} version"
        return Check(check_id, STATUS_UNKNOWN, summary, details=details)
    if _base_version(installed) == _base_version(declared):
        return Check(check_id, STATUS_OK, f"{distribution} {installed}", details=details)
    return Check(
        check_id,
        STATUS_WARN,
        f"{distribution} {installed} differs from the declared {declared}",
        details=details,
        remediation=(
            f"install {distribution}=={declared} to match the qualified profile; the extension load and "
            "ABI checks below are authoritative for this installation"
        ),
    )


def _check_cann_home(state: _State) -> Check:
    value = os.environ.get("ASCEND_HOME_PATH", "").strip()
    details: Dict[str, Any] = {"ASCEND_HOME_PATH": value or None}
    if not value:
        return Check(
            "cann.ascend_home_path",
            STATUS_FAIL,
            "ASCEND_HOME_PATH is not set",
            code=EXIT_RUNTIME,
            details=details,
            remediation=(
                "source the CANN environment before using the package: "
                "source ${ASCEND_HOME_PATH}/set_env.sh, or export ASCEND_HOME_PATH to the toolkit root"
            ),
        )
    path = Path(value)
    details["exists"] = path.is_dir()
    if not path.is_dir():
        return Check(
            "cann.ascend_home_path",
            STATUS_FAIL,
            f"ASCEND_HOME_PATH points at {value}, which is not a directory",
            code=EXIT_RUNTIME,
            details=details,
            remediation="point ASCEND_HOME_PATH at the CANN toolkit root, for example /usr/local/Ascend/ascend-toolkit/latest",
        )
    return Check("cann.ascend_home_path", STATUS_OK, value, details=details)


def _check_cann_cmake(state: _State) -> Check:
    value = os.environ.get("ASCEND_HOME_PATH", "").strip()
    if not value:
        return Check("cann.ascendc_cmake", STATUS_SKIP, "ASCEND_HOME_PATH is not set", details={})
    home = Path(value)
    expected = home.joinpath(*CANN_CMAKE_RELATIVE)
    details: Dict[str, Any] = {"expected": str(expected), "exists": expected.is_file()}
    if expected.is_file():
        return Check("cann.ascendc_cmake", STATUS_OK, str(expected), details=details)
    alternatives = [str(home / arch / Path(*CANN_CMAKE_RELATIVE[1:])) for arch in CANN_CMAKE_ALTERNATIVES]
    details["found_elsewhere"] = [item for item in alternatives if Path(item).is_file()]
    return Check(
        "cann.ascendc_cmake",
        STATUS_FAIL,
        "ascendc.cmake was not found under ASCEND_HOME_PATH",
        code=EXIT_RUNTIME,
        details=details,
        remediation=(
            "install the CANN 9.0.0 toolkit; CMakeLists.txt includes "
            f"{home.joinpath(*CANN_CMAKE_RELATIVE)}"
        ),
    )


def _check_npu_smi_present(state: _State) -> Check:
    executable = shutil.which("npu-smi")
    if executable:
        return Check("npu_smi.present", STATUS_OK, executable, details={"path": executable})
    return Check(
        "npu_smi.present",
        STATUS_FAIL,
        "npu-smi was not found on PATH",
        code=EXIT_RUNTIME,
        details={"path": None},
        remediation="install the Ascend driver and add the directory of npu-smi to PATH",
    )


def _check_package_version(state: _State) -> Check:
    if state.package_dir is None:
        return Check("package.version", STATUS_SKIP, "the package is not importable", details={})
    source_version = _source_version(state.package_dir / "__init__.py")
    metadata_version = _distribution_version(PACKAGE_NAME)
    probe = state.probe() if _module_present("torch") else {}
    runtime_version = probe.get("package_version") if probe.get("probe_ok") else None
    details = {
        "source": source_version,
        "metadata": metadata_version,
        "runtime": runtime_version,
    }
    present = {value for value in details.values() if value}
    if len(present) > 1:
        return Check(
            "package.version",
            STATUS_FAIL,
            f"version mismatch: {details}",
            code=EXIT_RUNTIME,
            details=details,
            remediation="reinstall the package so that the source, the metadata and the runtime agree",
        )
    if metadata_version is None:
        return Check(
            "package.version",
            STATUS_WARN,
            "no installed distribution metadata for ascend_diffrast",
            details=details,
            remediation="install the package instead of importing it from a source tree or PYTHONPATH",
        )
    return Check("package.version", STATUS_OK, metadata_version, details=details)


def _check_import_origin(state: _State) -> Check:
    if state.package_dir is None or state.package_origin is None:
        return Check("package.import_origin", STATUS_SKIP, "the package is not importable", details={})
    root = state.package_dir.parent.parent
    in_checkout = (root / "setup.py").is_file() and (root / "pyproject.toml").is_file()
    probe = state.probe() if _module_present("torch") else {}
    probe_origin = probe.get("package_origin") if probe.get("probe_ok") else None
    details = {
        "origin": state.package_origin,
        "imported_from_source_checkout": in_checkout,
        "probe_origin": probe_origin,
    }
    if probe_origin and Path(probe_origin).resolve() != Path(state.package_origin).resolve():
        return Check(
            "package.import_origin",
            STATUS_WARN,
            "the doctor process and the import probe resolved different packages",
            details=details,
            remediation="remove the duplicate copy from PYTHONPATH or from the working directory",
        )
    if in_checkout:
        return Check(
            "package.import_origin",
            STATUS_WARN,
            f"imported from a source checkout at {root}",
            details=details,
            remediation="install the package so that the imported copy is the installed distribution",
        )
    return Check("package.import_origin", STATUS_OK, state.package_origin, details=details)


def _check_extension_file(state: _State) -> Check:
    if state.package_dir is None:
        return Check("extension.file", STATUS_SKIP, "the package is not importable", details={})
    matches = sorted(state.package_dir.glob(EXTENSION_GLOB))
    details: Dict[str, Any] = {"directory": str(state.package_dir), "matches": [str(item) for item in matches]}
    if not matches:
        return Check(
            "extension.file",
            STATUS_FAIL,
            f"no {EXTENSION_GLOB} next to the package",
            code=EXIT_LIBRARY,
            details=details,
            remediation=(
                "build and install the native extension on an Ascend host: "
                "python -m pip install --no-build-isolation --no-deps ."
            ),
        )
    state.extension_path = matches[0]
    if len(matches) > 1:
        details["note"] = "several extension files are present; the first one is inspected"
    return Check("extension.file", STATUS_OK, str(matches[0]), details=details)


def _check_extension_load(state: _State) -> Check:
    if not _module_present("torch"):
        return Check("extension.load", STATUS_SKIP, "torch is not installed", details={})
    probe = state.probe()
    if not probe.get("probe_ok"):
        timed_out = _probe_timed_out(probe)
        return Check(
            "extension.load",
            STATUS_FAIL,
            (
                f"the import probe timed out after {state.options.timeout:g} s"
                if timed_out
                else "the import probe did not complete"
            ),
            code=EXIT_LIBRARY,
            details={
                "probe_error": probe.get("probe_error"),
                "stderr": probe.get("stderr"),
                "returncode": probe.get("returncode"),
                "timed_out": timed_out,
            },
            remediation=(
                "raise --timeout and run the doctor again; a probe that never finishes usually "
                "means that importing torch or the extension blocks"
                if timed_out
                else "run `python -c \"import ascend_diffrast\"` manually and inspect the error"
            ),
        )
    if probe.get("package") is not True:
        return Check(
            "extension.load",
            STATUS_FAIL,
            "ascend_diffrast could not be imported",
            code=EXIT_RUNTIME,
            details={"error": probe.get("package_error"), "probe_error": probe.get("probe_error")},
            remediation="run `python -c \"import ascend_diffrast\"` manually and inspect the error",
        )
    if probe.get("native_available") is True and not probe.get("native_error"):
        return Check(
            "extension.load",
            STATUS_OK,
            "the compiled extension loaded",
            details={"module_file": probe.get("native_module_file")},
        )
    error = probe.get("native_error")
    code, reason = _classify_native_error(error)
    return Check(
        "extension.load",
        STATUS_FAIL,
        reason,
        code=code,
        details={"error": error, "error_type": probe.get("native_error_type")},
        remediation=(
            "rebuild the extension against the installed torch and CANN when the ABI differs; "
            "install the missing shared library or reinstall the package when the library is absent"
        ),
    )


def _check_extension_elf(state: _State) -> Check:
    if state.extension_path is None:
        return Check("extension.elf", STATUS_SKIP, "no compiled extension file", details={})
    readelf = shutil.which("readelf")
    if readelf is None:
        return Check(
            "extension.elf",
            STATUS_UNKNOWN,
            "readelf is not available, RUNPATH and DT_NEEDED were not inspected",
            details={"tool": None},
            remediation="install binutils so that the dynamic dependencies can be inspected",
        )
    code, out, err = _run_tool([readelf, "-d", str(state.extension_path)], state.options.timeout)
    if code != 0:
        return Check(
            "extension.elf",
            STATUS_UNKNOWN,
            "readelf could not read the extension",
            details={"tool": readelf, "stderr": err[-2000:]},
        )
    runpath_raw = [match.group(1) for match in _RUNPATH.finditer(out)]
    needed = [match.group(1).strip() for match in _NEEDED.finditer(out)]
    origin = str(state.extension_path.parent)
    search_dirs: List[str] = []
    # DT_RUNPATH and DT_RPATH are colon separated lists, exactly like
    # LD_LIBRARY_PATH; splitting on anything else would merge several
    # directories into one non-existent path.
    for raw in runpath_raw:
        for entry in raw.split(":"):
            entry = entry.strip()
            if not entry:
                continue
            entry = entry.replace("${ORIGIN}", origin).replace("$ORIGIN", origin)
            search_dirs.append(entry)
    search_dirs.extend(item for item in os.environ.get("LD_LIBRARY_PATH", "").split(":") if item)
    index, ldconfig_error = _ldconfig_index(state.options.timeout)
    missing = [name for name in needed if _resolve_library(name, search_dirs, index) is None]
    details = {
        "runpath": runpath_raw,
        "needed": needed,
        "missing": missing,
        "search_dirs": search_dirs,
        "ldconfig_error": ldconfig_error,
    }
    if not missing:
        return Check("extension.elf", STATUS_OK, f"{len(needed)} DT_NEEDED entries resolved", details=details)
    if ldconfig_error:
        # Without a usable cache the remaining names may still be present on
        # the system. Reporting them as missing would be a false diagnosis.
        return Check(
            "extension.elf",
            STATUS_UNKNOWN,
            "some DT_NEEDED entries were not found and ldconfig could not be consulted",
            details=details,
            remediation="install ldconfig or add the missing directories to LD_LIBRARY_PATH, then run the doctor again",
        )
    loaded = state.native_loaded()
    if loaded:
        return Check(
            "extension.elf",
            STATUS_WARN,
            f"{len(missing)} DT_NEEDED entries were not found on disk",
            details=details,
            remediation=(
                "the extension loaded anyway, so the loader satisfied them from already loaded "
                "libraries; add the missing directories to LD_LIBRARY_PATH if the import ever fails"
            ),
        )
    return Check(
        "extension.elf",
        STATUS_FAIL,
        f"{len(missing)} DT_NEEDED entries cannot be resolved",
        code=EXIT_LIBRARY,
        details=details,
        remediation="install the missing shared libraries or extend LD_LIBRARY_PATH to cover the RUNPATH",
    )


def _check_extension_abi(state: _State) -> Check:
    if state.extension_path is None:
        return Check("extension.abi", STATUS_SKIP, "no compiled extension file", details={})
    if not _module_present("torch"):
        return Check("extension.abi", STATUS_SKIP, "torch is not installed", details={})
    probe = state.probe()
    torch_flag = probe.get("torch_cxx11_abi") if probe.get("probe_ok") else None
    extension_flag = _detect_cxx11_abi(state.extension_path, state.options.timeout)
    details = {"torch": torch_flag, "extension": extension_flag}
    if torch_flag is None or extension_flag is None:
        return Check(
            "extension.abi",
            STATUS_UNKNOWN,
            "the C++11 ABI flag could not be determined on both sides",
            details=details,
            remediation="install binutils and make sure torch is importable so that both flags can be read",
        )
    if torch_flag == extension_flag:
        return Check(
            "extension.abi",
            STATUS_OK,
            f"_GLIBCXX_USE_CXX11_ABI={str(torch_flag).lower()} on both sides",
            details=details,
        )
    return Check(
        "extension.abi",
        STATUS_FAIL,
        f"torch uses _GLIBCXX_USE_CXX11_ABI={str(torch_flag).lower()} but the extension was built with {str(extension_flag).lower()}",
        code=EXIT_ABI,
        details=details,
        remediation="rebuild the extension against the installed torch so that both sides use the same C++ ABI",
    )


def _check_device_count_name(state: _State) -> Check:
    executable = shutil.which("npu-smi")
    if executable is None:
        return Check("device.count_name", STATUS_SKIP, "npu-smi is not available", details={})
    code, out, err = _run_tool([executable, "info"], state.options.timeout)
    details: Dict[str, Any] = {"returncode": code, "stderr": err[-2000:]}
    if code is None:
        timed_out = "TimeoutExpired" in (err or "")
        details["timed_out"] = timed_out
        return Check(
            "device.count_name",
            STATUS_FAIL,
            (
                f"npu-smi info timed out after {state.options.timeout:g} s"
                if timed_out
                else "npu-smi info could not be executed"
            ),
            code=EXIT_DEVICE,
            details=details,
            remediation=(
                "raise --timeout and run the doctor again"
                if timed_out
                else "check the Ascend driver and the device state with npu-smi info"
            ),
        )
    if code != 0:
        details["stdout"] = out[-4000:]
        return Check(
            "device.count_name",
            STATUS_FAIL,
            f"npu-smi info failed with exit code {code}",
            code=EXIT_DEVICE,
            details=details,
            remediation="check the Ascend driver and the device state with npu-smi info",
        )
    devices = _parse_npu_smi(out)
    details["devices"] = {str(key): value for key, value in sorted(devices.items())}
    if not devices:
        details["stdout"] = out[-4000:]
        return Check(
            "device.count_name",
            STATUS_FAIL,
            "no NPU device was reported by npu-smi info",
            code=EXIT_DEVICE,
            details=details,
            remediation=(
                "run npu-smi info manually and compare its layout with the parser; "
                "pass --device-test for an authoritative answer from torch.npu"
            ),
        )
    names = ", ".join(f"{key}:{value}" for key, value in sorted(devices.items()))
    return Check(
        "device.count_name",
        STATUS_OK,
        f"{len(devices)} device(s): {names}",
        details=details,
    )


def _check_device_active(state: _State) -> Check:
    if not state.options.device_test:
        return Check(
            "device.active_test",
            STATUS_SKIP,
            "not requested; pass --device-test to allocate a tensor on the NPU",
            details={},
        )
    probe = run_probe(DEVICE_TEST_PROBE, timeout=state.options.timeout)
    if not probe.get("probe_ok"):
        timed_out = _probe_timed_out(probe)
        return Check(
            "device.active_test",
            STATUS_FAIL,
            (
                f"the active device probe timed out after {state.options.timeout:g} s"
                if timed_out
                else "the active device probe did not complete"
            ),
            code=EXIT_DEVICE,
            details={
                "probe_error": probe.get("probe_error"),
                "stderr": probe.get("stderr"),
                "timed_out": timed_out,
            },
            remediation=(
                "raise --timeout and run the device test again"
                if timed_out
                else "run `python -c \"import torch; print(torch.npu.is_available())\"` manually"
            ),
        )
    details = {
        "available": probe.get("available"),
        "device_count": probe.get("device_count"),
        "device_name": probe.get("device_name"),
        "tensor_sum": probe.get("tensor_sum"),
        "error": probe.get("error"),
    }
    if probe.get("ok"):
        return Check(
            "device.active_test",
            STATUS_OK,
            f"{probe.get('device_count')} device(s), {probe.get('device_name')}",
            details=details,
        )
    return Check(
        "device.active_test",
        STATUS_FAIL,
        "the NPU could not run a trivial kernel",
        code=EXIT_DEVICE,
        details=details,
        remediation="check the device state, the driver and the CANN runtime before running any kernel",
    )


def _check_self_test(state: _State) -> Check:
    if not state.options.self_test:
        return Check(
            "self_test",
            STATUS_SKIP,
            "not requested; pass --self-test to run dr.self_test()",
            details={},
        )
    probe = run_probe(SELF_TEST_PROBE, timeout=state.options.timeout)
    if not probe.get("probe_ok"):
        timed_out = _probe_timed_out(probe)
        return Check(
            "self_test",
            STATUS_FAIL,
            (
                f"the self test probe timed out after {state.options.timeout:g} s"
                if timed_out
                else "the self test probe did not complete"
            ),
            code=EXIT_SELFTEST,
            details={
                "probe_error": probe.get("probe_error"),
                "stderr": probe.get("stderr"),
                "timed_out": timed_out,
            },
            remediation=(
                "raise --timeout and run the self test again"
                if timed_out
                else "run `python -c \"import ascend_diffrast as dr; print(dr.self_test())\"` manually"
            ),
        )
    report = probe.get("report")
    details: Dict[str, Any] = {"report": report, "error": probe.get("error")}
    if probe.get("ok"):
        return Check("self_test", STATUS_OK, "dr.self_test() passed", details=details)
    failures = (report or {}).get("failures") or [probe.get("error")]
    return Check(
        "self_test",
        STATUS_FAIL,
        f"dr.self_test() failed: {'; '.join(str(item) for item in failures)}",
        code=EXIT_SELFTEST,
        details=details,
        remediation="inspect the report; a failing self test means the native kernels disagree with the reference",
    )


# Causal order. The exit code is the code of the first failing check.
_CHECKS: Tuple[Tuple[str, Callable[[_State], Check]], ...] = (
    ("python.version", _check_python_version),
    ("python.architecture", _check_python_architecture),
    ("package.present", _check_package_present),
    ("torch.present", lambda state: _check_module_present("torch", "torch", state)),
    ("torch.version", lambda state: _check_module_version("torch", "torch", state)),
    ("torch_npu.present", lambda state: _check_module_present("torch_npu", "torch-npu", state)),
    ("torch_npu.version", lambda state: _check_module_version("torch_npu", "torch-npu", state)),
    ("cann.ascend_home_path", _check_cann_home),
    ("cann.ascendc_cmake", _check_cann_cmake),
    ("npu_smi.present", _check_npu_smi_present),
    ("package.version", _check_package_version),
    ("package.import_origin", _check_import_origin),
    ("extension.file", _check_extension_file),
    ("extension.load", _check_extension_load),
    ("extension.elf", _check_extension_elf),
    ("extension.abi", _check_extension_abi),
    ("device.count_name", _check_device_count_name),
    ("device.active_test", _check_device_active),
    ("self_test", _check_self_test),
)

CHECK_ORDER: Tuple[str, ...] = tuple(name for name, _ in _CHECKS)


def run_checks(options: Options) -> List[Check]:
    """Evaluate every check in the fixed causal order."""
    state = _State(options)
    return [handler(state) for _, handler in _CHECKS]
