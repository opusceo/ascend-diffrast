"""Offline tests for the A/B benchmark plan and archive contract."""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO = ROOT
BENCH = ROOT / "benchmarks"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import ab_bench  # noqa: E402
from bench_archive import BenchArchive, sha256_file  # noqa: E402


class BenchBenchmarkOfflineTests(unittest.TestCase):
    def test_dry_run_covers_s0_to_s5_and_original_stress(self):
        completed = subprocess.run(
            [sys.executable, str(BENCH / "ab_bench.py"), "--dry-run"],
            cwd=str(REPO), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        )
        plan = json.loads(completed.stdout)
        self.assertFalse(plan["npu_allocated"])
        self.assertEqual(list(plan["scenes"]), ["S0", "S1", "S2", "S3", "S4", "S5"])
        self.assertEqual(plan["arms_by_scene"]["S0"], ["v03", "v04", "v04_frozen"])
        self.assertEqual(plan["arms_by_scene"]["S5"], ["v03", "v04"])
        self.assertEqual(plan["repeats"], 3)
        self.assertIn("scripts/v03_train_stress.py", plan["original_stress"]["training"]["script"])
        self.assertIn("scripts/v03_geom_multiview_stress.py",
                      plan["original_stress"]["dense_multiview"]["script"])
        self.assertEqual(plan["profiler"]["scenes"], ["S0", "S1", "S2", "S3", "S4", "S5"])
        self.assertIn("npu_preflight.py", " ".join(plan["preflight"]))
        self.assertIn("local_budget_guard", plan)

    def test_scene_contract_and_arm_matrix(self):
        self.assertEqual(set(ab_bench.SCENE_SPECS), {"S0", "S1", "S2", "S3", "S4", "S5"})
        self.assertEqual(ab_bench.SCENE_SPECS["S4"]["triangles"], 49928)
        self.assertEqual(ab_bench.SCENE_SPECS["S2"]["texture"], [127, 193])
        self.assertTrue(ab_bench.SCENE_SPECS["S5"]["dynamic"])
        self.assertEqual(ab_bench._arm_config("v03"), ("v03", False))
        self.assertEqual(ab_bench._arm_config("v04"), ("v04", False))
        self.assertEqual(ab_bench._arm_config("v04_frozen"), ("v04", True))

    def test_archive_manifest_profiler_csv_and_secret_filter(self):
        old_token = os.environ.get("HF_TOKEN")
        os.environ["HF_TOKEN"] = "BENCH_DO_NOT_ARCHIVE_THIS"
        temp = pathlib.Path(tempfile.mkdtemp(prefix="bench-archive-test-"))
        try:
            test_repo = temp / "repo"
            test_repo.mkdir()
            for command in (
                ["git", "init", "-q"],
                ["git", "config", "user.email", "bench@example.invalid"],
                ["git", "config", "user.name", "Benchmark Test"],
                ["git", "commit", "--allow-empty", "--no-gpg-sign", "-m", "init"],
            ):
                subprocess.run(command, cwd=str(test_repo), check=True, stdout=subprocess.DEVNULL)
            archive = BenchArchive(temp / "out", test_repo, run_id="offline-test", require_clean=False)
            archive.write_json("raw/result.json", {"ok": True})
            code = archive.run_command(
                "echo", [sys.executable, "-c", "print('bench-ok')"], cwd=test_repo
            )
            self.assertEqual(code, 0)
            profile = temp / "profile" / "host_0" / "ASCEND_PROFILER_OUTPUT"
            profile.mkdir(parents=True)
            (profile / "kernel_details.csv").write_text("Name,Duration(us)\nk,1\n", encoding="utf-8")
            copied = archive.capture_profiler_csv(temp / "profile", "S1/v04")
            self.assertEqual(len(copied), 1)
            info = archive.finalize("complete", {"note": "offline"})

            env_payload = json.loads((archive.run_dir / "environment.json").read_text(encoding="utf-8"))
            self.assertNotIn("HF_TOKEN", env_payload["environment"])
            self.assertNotIn("BENCH_DO_NOT_ARCHIVE_THIS", json.dumps(env_payload))
            git_payload = json.loads((archive.run_dir / "git.json").read_text(encoding="utf-8"))
            self.assertEqual(len(git_payload["commit"]), 40)

            manifest = json.loads(pathlib.Path(info["manifest"]).read_text(encoding="utf-8"))
            paths = {item["path"] for item in manifest["files"]}
            self.assertIn("raw/result.json", paths)
            self.assertIn("raw/echo.stdout.log", paths)
            self.assertIn("raw/echo.stderr.log", paths)
            self.assertIn("profiler/S1/v04/host_0/ASCEND_PROFILER_OUTPUT/kernel_details.csv", paths)
            for item in manifest["files"]:
                file_path = archive.run_dir / item["path"]
                self.assertEqual(sha256_file(file_path), item["sha256"])
                self.assertEqual(file_path.stat().st_size, item["size_bytes"])
            tar_path = pathlib.Path(info["archive"])
            self.assertTrue(tar_path.is_file())
            self.assertEqual([
                line.split()[0] for line in (tar_path.parent / (tar_path.name + ".sha256")).read_text().splitlines()
            ][0], sha256_file(tar_path))
            with tarfile.open(tar_path, "r:gz") as tar:
                names = set(tar.getnames())
            self.assertIn("offline-test/manifest.json", names)
            self.assertIn(
                "offline-test/profiler/S1/v04/host_0/ASCEND_PROFILER_OUTPUT/kernel_details.csv", names
            )
        finally:
            if old_token is None:
                os.environ.pop("HF_TOKEN", None)
            else:
                os.environ["HF_TOKEN"] = old_token
            shutil.rmtree(temp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
