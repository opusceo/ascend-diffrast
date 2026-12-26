"""Offline regressions for Wave 5.1 budget guards, preflight and graph ownership."""
from __future__ import annotations

import json
import importlib.util
import contextlib
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import types
import unittest


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
BENCH = ROOT / "benchmarks"
for entry in (str(BENCH), str(ROOT / "tests")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import wave5_ab  # noqa: E402
from wave5_archive import Wave5Archive, Wave5CommandTimeout, recover_archive  # noqa: E402
from wave5_process import run_process_group  # noqa: E402
import wave5_npu_preflight as preflight  # noqa: E402


def _pid_alive(pid: int) -> bool:
    stat_path = Path(f"/proc/{pid}/stat")
    if not stat_path.exists():
        return False
    fields = stat_path.read_text().split()
    return len(fields) > 2 and fields[2] != "Z"


def _init_git_repo(path: Path) -> None:
    path.mkdir()
    for command in (
        ["git", "init", "-q"],
        ["git", "config", "user.email", "wave5@example.invalid"],
        ["git", "config", "user.name", "Wave 5 Test"],
        ["git", "commit", "--allow-empty", "--no-gpg-sign", "-m", "init"],
    ):
        subprocess.run(command, cwd=str(path), check=True, stdout=subprocess.DEVNULL)


class Wave5SafetyOfflineTests(unittest.TestCase):
    def test_hybrid_autopilot_owns_lease_until_release(self):
        autopilot_path = ROOT / "python" / "ascend_diffrast" / "autopilot.py"
        saved = {name: sys.modules.get(name) for name in ("torch", "ascend_diffrast.autopilot")}

        class Device:
            type = "npu"
            index = 0

            def __eq__(self, other):
                return isinstance(other, Device)

        class Grad:
            def zero_(self):
                return self

            def data_ptr(self):
                return 0

        class Param:
            device = Device()
            requires_grad = True
            is_leaf = True
            dtype = "float32"
            grad = None
            shape = ()

            def data_ptr(self):
                return 1

            def stride(self):
                return ()

            def detach(self):
                return self

            def clone(self):
                return Param()

            def copy_(self, other):
                return self

        class Loss:
            ndim = 0
            dtype = "float32"
            device = Device()

            def __init__(self):
                self.backwards = 0

            def backward(self):
                self.backwards += 1

            def detach(self):
                return self

        class Optimizer:
            def __init__(self, params, lr=0.1):
                self.param_groups = [{"params": list(params)}]
                self.state = {}

            def zero_grad(self, set_to_none=False):
                pass

            def step(self):
                pass

        class Adam(Optimizer):
            pass

        class SGD(Optimizer):
            pass

        class Graph:
            def __init__(self):
                self.replays = 0
                self.resets = 0

            def replay(self):
                self.replays += 1

            def reset(self):
                self.resets += 1

        class Stream:
            def wait_stream(self, other):
                pass

        class NPU:
            NPUGraph = Graph

            def __init__(self):
                self.current = Stream()

            def current_device(self):
                return 0

            def current_stream(self):
                return self.current

            def Stream(self):
                return Stream()

            @contextlib.contextmanager
            def stream(self, value):
                previous = self.current
                self.current = value
                try:
                    yield
                finally:
                    self.current = previous

            @contextlib.contextmanager
            def graph(self, value):
                yield

            def synchronize(self):
                pass

        fake_torch = types.SimpleNamespace(
            Tensor=Loss,
            float32="float32",
            optim=types.SimpleNamespace(Adam=Adam, SGD=SGD),
            npu=NPU(),
            no_grad=contextlib.nullcontext,
            count_nonzero=lambda value: types.SimpleNamespace(item=lambda: 0),
            zeros_like=lambda value: Grad(),
        )
        sys.modules["torch"] = fake_torch
        spec = importlib.util.spec_from_file_location("ascend_diffrast.autopilot", autopilot_path)
        autopilot = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(autopilot)

        class Lease:
            def __init__(self, graph):
                self.graph = graph
                self.replays = 0
                self.resets = 0
                self.capturing = False

            @contextlib.contextmanager
            def capture(self):
                self.capturing = True
                try:
                    yield self
                finally:
                    self.capturing = False

            def replay(self):
                if self.resets:
                    raise RuntimeError("released")
                self.replays += 1

            def reset(self):
                self.resets += 1
                self.graph.reset()

        class Cache:
            def __init__(self):
                self.leases = []

            def claim_for_graph(self, graph):
                lease = Lease(graph)
                self.leases.append((graph, lease))
                return lease

        try:
            cache = Cache()
            param = Param()
            step = autopilot.hybrid_autopilot(lambda: Loss(), SGD([param], lr=0.1),
                                              warmup=2, plan_cache=cache)
            self.assertEqual(len(cache.leases), 1)
            graph, lease = cache.leases[0]
            self.assertEqual(lease.replays, 0)
            step()
            self.assertEqual(lease.replays, 1)
            step.release()
            self.assertEqual(lease.resets, 1)
            self.assertEqual(graph.resets, 1)
            with self.assertRaisesRegex(RuntimeError, "released"):
                step()
        finally:
            for name, value in saved.items():
                if value is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value

    def test_process_group_timeout_kills_descendants_and_keeps_partial_log(self):
        temp = Path(tempfile.mkdtemp(prefix="wave5-process-test-"))
        try:
            out = temp / "stdout.log"
            err = temp / "stderr.log"
            code = (
                "import os,subprocess,sys,time; "
                "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'], start_new_session=True); "
                "print(os.getpid(), child.pid, flush=True); time.sleep(60)"
            )
            result = run_process_group(
                [sys.executable, "-c", code], timeout=0.4,
                stdout_path=out, stderr_path=err, grace_seconds=0.5,
            )
            self.assertTrue(result.timed_out)
            self.assertIsNone(result.returncode)
            pids = [int(x) for x in out.read_text().split()]
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and any(_pid_alive(pid) for pid in pids):
                time.sleep(0.05)
            self.assertFalse(any(_pid_alive(pid) for pid in pids), pids)
            self.assertIn("WAVE5_TIMEOUT", err.read_text())
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_archive_timeout_preserves_logs_manifest_and_returns_nonzero(self):
        temp = Path(tempfile.mkdtemp(prefix="wave5-archive-timeout-"))
        try:
            test_repo = temp / "repo"
            _init_git_repo(test_repo)
            archive = Wave5Archive(temp / "out", test_repo, run_id="timeout", require_clean=False)
            with self.assertRaises(Wave5CommandTimeout):
                archive.run_command(
                    "slow", [sys.executable, "-c", "import time; print('partial', flush=True); time.sleep(30)"],
                    cwd=test_repo, timeout=0.3,
                )
            stdout_log = archive.run_dir / "raw" / "slow.stdout.log"
            stderr_log = archive.run_dir / "raw" / "slow.stderr.log"
            self.assertIn("partial", stdout_log.read_text())
            self.assertIn("WAVE5_TIMEOUT", stderr_log.read_text())
            info = archive.finalize("interrupted_timeout", {"reason": "test"})
            manifest = json.loads(Path(info["manifest"]).read_text())
            paths = {item["path"] for item in manifest["files"]}
            self.assertIn("raw/slow.stdout.log", paths)
            self.assertIn("raw/slow.stderr.log", paths)
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_worker_stops_before_measurement_on_correctness_failure(self):
        result = {"status": "RUNNING"}
        writes = []
        benchmark_calls = []

        def correctness(_scene):
            return {"passed": False, "finite": True}

        def benchmark(scene):
            benchmark_calls.append(scene)
            raise AssertionError("measurement must not start after correctness failure")

        ok = wave5_ab._run_worker_scenes(
            result, ["S0"], correctness, benchmark, lambda payload: writes.append(json.loads(json.dumps(payload)))
        )
        self.assertFalse(ok)
        self.assertEqual(benchmark_calls, [])
        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(result["scenes"]["S0"]["measurement_skipped"])
        self.assertEqual(result["scenes"]["S0"]["measurement_skipped_reason"], "correctness_failed")
        self.assertEqual(writes[-1]["status"], "FAIL")

    def test_preflight_counts_and_native_symbols_fail_closed(self):
        good = {"run": 34, "passed": 34, "skipped": 0, "failures": 0, "errors": 0,
                "expected_failures": 0, "unexpected_successes": 0}
        self.assertTrue(preflight.count_problems(34, good))
        self.assertEqual(preflight.count_problems(34, good, minimum=34), [])
        self.assertIn("ran 33 of 34", preflight.count_problems(34, {**good, "run": 33, "passed": 33}, minimum=34)[0])
        self.assertTrue(any("skipped=1" in item for item in preflight.count_problems(34, {**good, "skipped": 1})))

        class FakeGraph:
            def replay(self): pass
            def reset(self): pass

        class FakeNPU:
            NPUGraph = FakeGraph
            @staticmethod
            def is_current_stream_capturing(): return False
            @staticmethod
            def is_available(): return True

        class FakeCache:
            graph_owned = False
            def prepare_graph_capture(self, token): pass
            def release_graph_lease(self, token): pass
            def invalidate(self): pass

        class FakeExt:
            TrilinearV04PlanCache = FakeCache
            def __init__(self):
                for name in preflight.REQUIRED_EXTENSION_CALLABLES:
                    setattr(self, name, lambda *args, **kwargs: None)

        class FakeDR:
            __version__ = "0.8.1"
            @staticmethod
            def get_trilinear_backend(): return "v03"
            def __init__(self):
                for name in preflight.REQUIRED_PUBLIC_CALLABLES:
                    setattr(self, name, lambda *args, **kwargs: None)

        fake_torch = types.SimpleNamespace(npu=FakeNPU())
        self.assertEqual(preflight.native_symbol_problems(fake_torch, object(), FakeDR(), FakeExt()), [])
        broken = FakeExt()
        delattr(broken, "trilinear_v04_forward")
        self.assertTrue(any("trilinear_v04_forward" in p
                            for p in preflight.native_symbol_problems(fake_torch, object(), FakeDR(), broken)))

    def test_recover_archive_preserves_partial_results_and_profiler_csv(self):
        temp = Path(tempfile.mkdtemp(prefix="wave5-recover-test-"))
        try:
            root = temp / "wave5"
            run_dir = root / "partial-run"
            (run_dir / "raw").mkdir(parents=True)
            (run_dir / "profiler" / "S1" / "v04").mkdir(parents=True)
            (run_dir / "git.json").write_text(json.dumps({"commit": "a" * 40, "dirty": False}), encoding="utf-8")
            (run_dir / "environment.json").write_text("{}\n", encoding="utf-8")
            (run_dir / "raw" / "partial.json").write_text('{"status":"RUNNING"}\n', encoding="utf-8")
            (run_dir / "profiler" / "S1" / "v04" / "kernel_details.csv").write_text("Name\nk\n", encoding="utf-8")
            info = recover_archive(root, REPO, "partial-run", "interrupted_timeout", {"reason": "test"})
            manifest = json.loads(Path(info["manifest"]).read_text())
            paths = {item["path"] for item in manifest["files"]}
            self.assertIn("raw/partial.json", paths)
            self.assertIn("profiler/S1/v04/kernel_details.csv", paths)
            self.assertEqual(manifest["status"], "interrupted_timeout")
            self.assertTrue(Path(info["archive"]).is_file())
        finally:
            shutil.rmtree(temp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
