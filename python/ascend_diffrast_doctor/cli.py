"""Command line entry point of ``ascend-diffrast``."""
from __future__ import annotations

import argparse
import math
import sys
from typing import List, Optional, Sequence

from .checks import EXIT_OK, EXIT_USAGE, Options, run_checks
from .report import build_report, render_json, render_text

__all__ = ["build_parser", "main"]

PROGRAM = "ascend-diffrast"


class _UsageError(Exception):
    """Raised instead of argparse's default exit code 2."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # noqa: D401 - argparse hook
        raise _UsageError(message)


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog=PROGRAM,
        description="Diagnostics for the ascend-diffrast installation.",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    doctor = commands.add_parser(
        "doctor",
        help="check the installation and report what is missing",
        description=(
            "Run the passive installation diagnostics. The active device test and the "
            "native self test only run when they are requested explicitly."
        ),
    )
    doctor.add_argument("--json", action="store_true", help="print the report as JSON")
    doctor.add_argument(
        "--device-test",
        action="store_true",
        help="actively allocate a tensor on the NPU (initialises the device)",
    )
    doctor.add_argument(
        "--self-test",
        action="store_true",
        help="run ascend_diffrast.self_test() against the native kernels",
    )
    doctor.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        metavar="SECONDS",
        help="time limit of every subprocess probe (default: 120)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command line and return the process exit code."""
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except _UsageError as exc:
        sys.stderr.write(f"{PROGRAM}: error: {exc}\n")
        sys.stderr.write(f"try `{PROGRAM} doctor --help`\n")
        return EXIT_USAGE
    except SystemExit as exc:  # --help and friends
        return int(exc.code) if isinstance(exc.code, int) else EXIT_OK

    # ``float`` accepts ``inf`` and ``nan``; a subprocess timeout must be a
    # finite number of seconds or the probe machinery raises at run time.
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        sys.stderr.write(
            f"{PROGRAM}: error: --timeout must be a positive, finite number of seconds\n"
        )
        return EXIT_USAGE

    options = Options(
        device_test=bool(args.device_test),
        self_test=bool(args.self_test),
        timeout=float(args.timeout),
    )
    report = build_report(run_checks(options), options)
    sys.stdout.write((render_json(report) if args.json else render_text(report)) + "\n")
    return int(report["exit_code"])
