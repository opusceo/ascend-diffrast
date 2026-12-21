#!/usr/bin/env python3
"""Strict Wave 5 NPU preflight: real test count, zero skips, native symbols."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import pathlib
import sys
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
MINIMUM_EXPECTED_TESTS = 49

REQUIRED_EXTENSION_CALLABLES = (
    "trilinear_v04_forward",
    "trilinear_v04_backward",
    "create_trilinear_v04_plan_cache",
    "trilinear_forward",
    "trilinear_backward",
    "build_mipmap_pyramid",
    "pullback_mipmap_pyramid",
)
REQUIRED_PUBLIC_CALLABLES = (
    "interpolate_trilinear",
    "trilinear_texture",
    "trilinear_forward",
    "trilinear_backward",
    "create_trilinear_plan_cache",
    "hybrid_autopilot",
)


def flatten_suite(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten_suite(item)
        else:
            yield item


class StrictResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed_tests = []
        self.skipped_tests = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed_tests.append(test.id())

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.skipped_tests.append({"test": test.id(), "reason": str(reason)})


def native_symbol_problems(torch, torch_npu, dr, extension):
    problems = []
    if getattr(dr, "__version__", None) != "0.7.1":
        problems.append(f"unexpected package version {getattr(dr, '__version__', None)!r}")
    if not callable(getattr(dr, "get_trilinear_backend", None)) or dr.get_trilinear_backend() != "v03":
        problems.append("default trilinear backend is not v03")
    for name in REQUIRED_PUBLIC_CALLABLES:
        if not callable(getattr(dr, name, None)):
            problems.append(f"missing public callable {name}")
    for name in REQUIRED_EXTENSION_CALLABLES:
        if not callable(getattr(extension, name, None)):
            problems.append(f"missing native extension symbol {name}")
    cache_class = getattr(extension, "TrilinearV04PlanCache", None)
    if cache_class is None:
        problems.append("missing native class TrilinearV04PlanCache")
    else:
        for name in ("prepare_graph_capture", "release_graph_lease", "invalidate"):
            if not callable(getattr(cache_class, name, None)):
                problems.append(f"missing native cache method {name}")
        if not hasattr(cache_class, "graph_owned"):
            problems.append("missing native cache property graph_owned")
    npu = getattr(torch, "npu", None)
    if not callable(getattr(npu, "is_current_stream_capturing", None)):
        problems.append("torch.npu.is_current_stream_capturing is unavailable")
    graph_class = getattr(npu, "NPUGraph", None)
    if graph_class is None:
        problems.append("torch.npu.NPUGraph is unavailable")
    elif not callable(getattr(graph_class, "replay", None)) or not callable(getattr(graph_class, "reset", None)):
        problems.append("NPUGraph replay/reset are required for graph lease lifecycle")
    if not bool(torch.npu.is_available()):
        problems.append("torch.npu.is_available() is false")
    return problems


def count_problems(discovered_count: int, counts: dict, *, minimum: int = MINIMUM_EXPECTED_TESTS) -> list[str]:
    problems = []
    if discovered_count < minimum:
        problems.append(f"discovered {discovered_count} NPU tests, expected at least {minimum}")
    if counts.get("run") != discovered_count:
        problems.append(f"ran {counts.get('run')} of {discovered_count} discovered tests")
    if counts.get("passed") != discovered_count:
        problems.append(f"passed {counts.get('passed')} of {discovered_count} discovered tests")
    for key in ("skipped", "failures", "errors", "expected_failures", "unexpected_successes"):
        if counts.get(key) != 0:
            problems.append(f"{key}={counts.get(key)!r}; expected 0")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)
    report = {
        "schema": "wave5-npu-preflight-v1",
        "status": "FAIL",
        "minimum_expected_tests": MINIMUM_EXPECTED_TESTS,
        "discovered_tests": [],
        "passed_tests": [],
        "skipped_tests": [],
        "problems": [],
    }
    try:
        import torch
        import torch_npu
        import ascend_diffrast as dr
        from ascend_diffrast import _ascend_diffrast_c as extension

        ext_file = pathlib.Path(extension.__file__).resolve()
        report["environment"] = {
            "python": sys.version,
            "torch": torch.__version__,
            "torch_npu": getattr(torch_npu, "__version__", None),
            "ascend_diffrast": dr.__version__,
            "extension_file": str(ext_file),
            "extension_sha256": hashlib.sha256(ext_file.read_bytes()).hexdigest(),
            "default_backend": dr.get_trilinear_backend(),
        }
        report["problems"].extend(native_symbol_problems(torch, torch_npu, dr, extension))

        torch.manual_seed(7019)
        report["seed"] = 7019
        for symbol in ("trilinear_v05_forward", "trilinear_v05_backward", "create_trilinear_v05_plan_cache"):
            if not callable(getattr(extension, symbol, None)):
                report["problems"].append("missing native symbol " + symbol)
        suite = unittest.defaultTestLoader.discover(start_dir=str(TESTS), pattern="test_*_npu.py")
        tests = list(flatten_suite(suite))
        report["discovered_tests"] = [test.id() for test in tests]
        required = json.loads((TESTS / "native_cases.json").read_text())
        absent = sorted(set(required) - set(report["discovered_tests"]))
        if absent or len(set(required)) < MINIMUM_EXPECTED_TESTS:
            report["problems"].append(f"Missing native test coverage: {absent}")
        stream = io.StringIO()
        runner = unittest.TextTestRunner(stream=stream, verbosity=2, resultclass=StrictResult)
        result = runner.run(suite)
        report["test_output"] = stream.getvalue()
        report["tests_run"] = result.testsRun
        report["passed_tests"] = result.passed_tests
        report["skipped_tests"] = result.skipped_tests
        report["failure_tests"] = [str(test) for test, _ in result.failures]
        report["error_tests"] = [str(test) for test, _ in result.errors]
        report["counts"] = {
            "run": result.testsRun,
            "passed": len(result.passed_tests),
            "skipped": len(result.skipped),
            "failures": len(result.failures),
            "errors": len(result.errors),
            "expected_failures": len(result.expectedFailures),
            "unexpected_successes": len(result.unexpectedSuccesses),
        }
        report["problems"].extend(count_problems(len(tests), report["counts"]))
        if result.skipped:
            report["problems"].append(f"unexpected skipped tests: {report['skipped_tests']}")
        if not report["problems"]:
            report["status"] = "PASS"
    except BaseException as exc:
        report["problems"].append(f"preflight exception: {type(exc).__name__}: {exc}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if report.get("test_output"):
        print(report["test_output"], end="")
    print(json.dumps({k: report[k] for k in ("status", "problems", "discovered_tests", "counts")
                      if k in report}, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
