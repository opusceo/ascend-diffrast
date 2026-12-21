"""Out-of-process probes used by ``ascend-diffrast doctor``.

The doctor process itself imports nothing but the standard library, so every
check that needs ``torch``, ``torch_npu`` or the compiled extension runs in a
separate interpreter. A probe writes a single JSON document to a file and
never writes to standard output, so warnings printed by third-party modules
cannot corrupt the report.

Each probe receives the parent ``sys.path`` explicitly so that it resolves the
same ``ascend_diffrast`` distribution as the doctor process.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

__all__ = ["run_probe", "PASSIVE_PROBE", "DEVICE_TEST_PROBE", "SELF_TEST_PROBE"]

_PREAMBLE = """
import json
import sys

_out_path = sys.argv[1]
sys.path[:0] = json.loads(sys.argv[2])
_options = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
_result = {}

def _fail(where, exc):
    _result[where] = "%s: %s" % (type(exc).__name__, exc)

try:
"""

_EPILOGUE = """
except BaseException as exc:  # noqa: BLE001 - the parent must always get a document
    _result["probe_error"] = "%s: %s" % (type(exc).__name__, exc)

with open(_out_path, "w", encoding="utf-8") as _handle:
    json.dump(_result, _handle)
"""

# Passive probe. It imports modules and reads attributes only: it never calls
# torch.npu.is_available(), device_count(), set_device(), synchronize(), never
# creates a tensor on an NPU device and never launches a kernel, so it cannot
# initialise the NPU.
PASSIVE_PROBE = _PREAMBLE + """
    _result["executable"] = sys.executable
    _result["torch"] = False
    _result["torch_npu"] = False
    _result["package"] = False
    _result["native_available"] = None

    try:
        import torch
    except ImportError as exc:
        _fail("torch_error", exc)
    else:
        _result["torch"] = True
        _result["torch_version"] = getattr(torch, "__version__", None)
        try:
            import torch._C as _torch_c
            _result["torch_cxx11_abi"] = bool(_torch_c._GLIBCXX_USE_CXX11_ABI)
        except BaseException as exc:
            _fail("torch_cxx11_abi_error", exc)

    try:
        import torch_npu
    except ImportError as exc:
        _fail("torch_npu_error", exc)
    else:
        _result["torch_npu"] = True
        _result["torch_npu_version"] = getattr(torch_npu, "__version__", None)

    try:
        import ascend_diffrast as dr
    except BaseException as exc:
        _fail("package_error", exc)
    else:
        _result["package"] = True
        _result["package_version"] = getattr(dr, "__version__", None)
        _result["package_origin"] = getattr(dr, "__file__", None)
        _result["native_available"] = bool(dr.NATIVE_EXTENSION_AVAILABLE)
        try:
            import ascend_diffrast._ascend_diffrast_c as _ext
        except BaseException as exc:
            _fail("native_error", exc)
            _result["native_error_type"] = type(exc).__name__
        else:
            _result["native_module_file"] = getattr(_ext, "__file__", None)
""" + _EPILOGUE

# Active probe, only reachable through --device-test. It creates a device
# context, allocates a tensor and launches a kernel on purpose.
DEVICE_TEST_PROBE = _PREAMBLE + """
    _result["ok"] = False
    try:
        import torch
        _result["torch_version"] = getattr(torch, "__version__", None)
        _npu = torch.npu
        _result["available"] = bool(_npu.is_available())
        _result["device_count"] = int(_npu.device_count())
        if _result["device_count"] < 1:
            _result["error"] = "torch.npu.device_count() reported no device"
        else:
            _result["device_name"] = str(_npu.get_device_name(0))
            _tensor = torch.ones(4, device="npu:0")
            _result["tensor_sum"] = float(_tensor.sum().item())
            _npu.synchronize()
            _result["ok"] = True
    except BaseException as exc:
        _fail("error", exc)
""" + _EPILOGUE

# Active probe, only reachable through --self-test.
SELF_TEST_PROBE = _PREAMBLE + """
    _result["ok"] = False
    try:
        import ascend_diffrast as dr
        _report = dr.self_test()
        _result["report"] = _report
        _result["ok"] = bool(_report.get("ok"))
    except BaseException as exc:
        _fail("error", exc)
""" + _EPILOGUE


def run_probe(
    source: str,
    *,
    timeout: float,
    options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run ``source`` in a fresh interpreter and return its JSON document.

    The returned dictionary always carries ``probe_ok``. When the probe could
    not produce a document, ``probe_error`` explains why and the captured
    standard error is included for the report.
    """
    with tempfile.TemporaryDirectory(prefix="ascend-diffrast-doctor-") as tmp:
        out_path = Path(tmp) / "probe.json"
        command = [
            sys.executable,
            "-c",
            source,
            str(out_path),
            json.dumps(sys.path),
            json.dumps(options or {}),
        ]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {"probe_ok": False, "probe_error": f"probe timed out after {timeout:g} s"}
        except OSError as exc:
            return {"probe_ok": False, "probe_error": f"{type(exc).__name__}: {exc}"}
        document: Optional[Dict[str, Any]] = None
        if out_path.is_file():
            try:
                document = json.loads(out_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                return {
                    "probe_ok": False,
                    "probe_error": f"probe wrote an unreadable document: {type(exc).__name__}: {exc}",
                    "returncode": completed.returncode,
                    "stderr": completed.stderr[-4000:],
                }
        if not isinstance(document, dict):
            return {
                "probe_ok": False,
                "probe_error": "probe wrote no result document",
                "returncode": completed.returncode,
                "stderr": completed.stderr[-4000:],
            }
        document["probe_ok"] = True
        document["returncode"] = completed.returncode
        return document
