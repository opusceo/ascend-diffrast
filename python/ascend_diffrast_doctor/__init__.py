"""Standard-library-only diagnostics for an ascend-diffrast installation.

The package deliberately lives outside ``ascend_diffrast`` because importing
``ascend_diffrast`` requires ``torch``; the doctor must keep working when
``torch``, ``torch_npu`` or the compiled extension are missing. Nothing in
this package imports a third-party module.
"""
from __future__ import annotations

from .checks import (
    CHECK_ORDER,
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
    run_checks,
)
from .cli import main
from .report import SCHEMA, build_report, render_json, render_text

__all__ = [
    "CHECK_ORDER",
    "EXIT_ABI",
    "EXIT_DEVICE",
    "EXIT_LIBRARY",
    "EXIT_OK",
    "EXIT_RUNTIME",
    "EXIT_SELFTEST",
    "EXIT_USAGE",
    "SCHEMA",
    "STATUS_FAIL",
    "STATUS_OK",
    "STATUS_SKIP",
    "STATUS_UNKNOWN",
    "STATUS_WARN",
    "Check",
    "Options",
    "build_report",
    "main",
    "render_json",
    "render_text",
    "run_checks",
]
