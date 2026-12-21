"""Rendering of the doctor report in text and JSON form."""
from __future__ import annotations

import json
import os
import platform
import sys
from typing import Any, Dict, List, Sequence

from .checks import (
    EXIT_ABI,
    EXIT_DEVICE,
    EXIT_LIBRARY,
    EXIT_OK,
    EXIT_RUNTIME,
    EXIT_SELFTEST,
    EXIT_USAGE,
    STATUS_FAIL,
    STATUS_OK,
    STATUS_SKIP,
    STATUS_UNKNOWN,
    STATUS_WARN,
    Check,
    Options,
)

__all__ = ["SCHEMA", "build_report", "render_json", "render_text"]

SCHEMA = "ascend-diffrast.doctor/1"

EXIT_REASONS: Dict[int, str] = {
    EXIT_OK: "everything is in order",
    EXIT_RUNTIME: "missing runtime",
    EXIT_ABI: "ABI mismatch",
    EXIT_LIBRARY: "missing library",
    EXIT_DEVICE: "device unavailable",
    EXIT_SELFTEST: "self test failed",
    EXIT_USAGE: "invalid arguments",
}

_LABELS = {
    STATUS_OK: "  OK",
    STATUS_WARN: "WARN",
    STATUS_FAIL: "FAIL",
    STATUS_SKIP: "SKIP",
    STATUS_UNKNOWN: "UNKNOWN",
}

# Details that carry the original error of a check. The contract requires the
# original extension load error to be reported, so the text output prints
# these values instead of hiding them in the JSON document only.
_DIAGNOSTIC_KEYS = ("error", "error_type", "package_error", "probe_error", "stderr")
_MAX_DIAGNOSTIC_CHARS = 2000
# Values of these variables must never appear in a report that a user may paste
# into a bug tracker. The names themselves are not secret.
_SECRET_ENV = ("HF_TOKEN", "ACCESS_TOKEN")


def _secret_values() -> List[str]:
    values = []
    for key in _SECRET_ENV:
        value = os.environ.get(key)
        if value:
            values.append(value)
    return values


def _redact_text(text: str) -> str:
    redacted = text
    for value in _secret_values():
        redacted = redacted.replace(value, "<redacted>")
    return redacted


def _redact(value: Any) -> Any:
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, dict):
        return {key: _redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _diagnostic_lines(check: Dict[str, Any]) -> List[str]:
    """Original errors of one check, one line each."""
    lines: List[str] = []
    details = check.get("details") or {}
    for key in _DIAGNOSTIC_KEYS:
        value = details.get(key)
        if not value:
            continue
        text = _redact_text(" ".join(str(value).split()))
        if len(text) > _MAX_DIAGNOSTIC_CHARS:
            text = "..." + text[-_MAX_DIAGNOSTIC_CHARS:]
        lines.append(f"         {key}: {text}")
    return lines


def build_report(checks: Sequence[Check], options: Options) -> Dict[str, Any]:
    """Assemble the machine readable report and the process exit code."""
    failures = [check for check in checks if check.status == STATUS_FAIL]
    exit_code = failures[0].code if failures and failures[0].code is not None else EXIT_OK
    summary = {
        status: sum(1 for check in checks if check.status == status)
        for status in (STATUS_OK, STATUS_WARN, STATUS_FAIL, STATUS_SKIP, STATUS_UNKNOWN)
    }
    remediation = [
        f"{check.id}: {check.remediation}"
        for check in checks
        if check.status == STATUS_FAIL and check.remediation
    ]
    return {
        "schema": SCHEMA,
        "ok": exit_code == EXIT_OK,
        "exit_code": exit_code,
        "exit_reason": EXIT_REASONS.get(exit_code, "unknown"),
        "summary": summary,
        "environment": {
            "python_version": ".".join(str(part) for part in sys.version_info[:3]),
            "python_implementation": platform.python_implementation(),
            "executable": sys.executable,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "options": {
                "device_test": bool(options.device_test),
                "self_test": bool(options.self_test),
                "timeout": float(options.timeout),
            },
        },
        "checks": [_redact(check.to_dict()) for check in checks],
        "remediation": [_redact_text(item) for item in remediation],
    }


def render_json(report: Dict[str, Any]) -> str:
    # Strict JSON: NaN and Infinity are not valid JSON tokens and would make
    # the machine-readable report unreadable to a conforming parser.
    return json.dumps(_redact(report), indent=2, sort_keys=False, allow_nan=False)


def render_text(report: Dict[str, Any]) -> str:
    environment = report["environment"]
    width = max((len(check["id"]) for check in report["checks"]), default=0)
    lines: List[str] = [
        "ascend-diffrast doctor",
        f"schema: {report['schema']}",
        f"python: {environment['python_implementation']} {environment['python_version']} ({environment['executable']})",
        f"platform: {environment['platform']} {environment['machine']}",
        "",
    ]
    for check in report["checks"]:
        label = _LABELS.get(check["status"], check["status"].upper())
        lines.append(f"[{label}] {check['id']:<{width}}  {check['summary']}")
        lines.extend(_diagnostic_lines(check))
        if check["status"] == STATUS_FAIL and check["remediation"]:
            lines.append(f"         remediation: {check['remediation']}")
        if check["status"] == STATUS_WARN and check["remediation"]:
            lines.append(f"         note: {check['remediation']}")
    summary = report["summary"]
    lines.extend(
        [
            "",
            "summary: "
            + ", ".join(f"{count} {status}" for status, count in summary.items()),
            f"result: {'OK' if report['ok'] else 'FAILED'}, "
            f"exit code {report['exit_code']} ({report['exit_reason']})",
        ]
    )
    return "\n".join(lines)
