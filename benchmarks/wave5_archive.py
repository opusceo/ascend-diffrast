"""Reproducible raw-result archive for Wave 5 A/B measurements.

Only an explicit allowlist of environment variables is recorded.  Tokens and
credentials are never read into the archive.  Every file is covered by a
SHA-256 manifest, and finalization writes a compressed copy of the directory.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from wave5_process import ProcessInterrupted, run_process_group


SAFE_ENV_KEYS = (
    "ASCEND_HOME_PATH",
    "ASCEND_TOOLKIT_HOME",
    "ASCEND_AICPU_PATH",
    "SOC_VERSION",
    "CANNLAB_ENV_ID",
    "VIRTUAL_ENV",
    "PYTHONPATH",
    "PATH",
    "LD_LIBRARY_PATH",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MAX_JOBS",
    "CMAKE_BUILD_PARALLEL_LEVEL",
    "WAVE5_LOCKED_PYTHONPATH",
)


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Wave5CommandTimeout(TimeoutError):
    def __init__(self, name: str, result):
        super().__init__(f"WAVE5_COMMAND_TIMEOUT: {name} exceeded its timeout; process group killed")
        self.name = name
        self.result = result


def _git(repo_root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=str(repo_root), check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    return result.stdout.strip()


def collect_git_identity(repo_root: Path) -> dict:
    repo_root = Path(repo_root)
    status = _git(repo_root, "status", "--porcelain", "--untracked-files=no")
    return {
        "commit": _git(repo_root, "rev-parse", "HEAD"),
        "branch": _git(repo_root, "rev-parse", "--abbrev-ref", "HEAD"),
        "tracked_status": status.splitlines(),
        "dirty": bool(status),
    }


def collect_environment(source: dict | None = None) -> dict:
    values = os.environ if source is None else source
    selected = {key: values[key] for key in SAFE_ENV_KEYS if key in values}
    return {
        "timestamp_utc": _utc_now(),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "environment": selected,
    }


class Wave5Archive:
    def __init__(
        self,
        root: str | Path,
        repo_root: str | Path,
        *,
        run_id: str | None = None,
        require_clean: bool = True,
        environment: dict | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.repo_root = Path(repo_root).resolve()
        self.git = collect_git_identity(self.repo_root)
        if require_clean and self.git["dirty"]:
            raise RuntimeError(
                "WAVE5_ARCHIVE_DIRTY_TREE: commit or stash tracked changes before a formal run"
            )
        stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = run_id or f"{stamp}-{self.git['commit'][:12]}"
        self.run_dir = self.root / self.run_id
        if self.run_dir.exists():
            raise FileExistsError(f"archive directory already exists: {self.run_dir}")
        (self.run_dir / "raw").mkdir(parents=True)
        (self.run_dir / "profiler").mkdir()
        self._files: dict[str, dict] = {}
        self._write_json_file("git.json", self.git, "identity")
        self._write_json_file("environment.json", collect_environment(environment), "environment")

    def _relative(self, path: Path) -> str:
        return path.resolve().relative_to(self.run_dir).as_posix()

    def _register(self, path: Path, kind: str, extra: dict | None = None) -> None:
        path = path.resolve()
        metadata = {
            "path": self._relative(path),
            "kind": kind,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        if extra:
            metadata.update(extra)
        self._files[metadata["path"]] = metadata

    def _write_json_file(self, relative: str, payload: object, kind: str) -> Path:
        path = self.run_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        self._register(path, kind)
        return path

    def write_json(self, relative: str, payload: object, kind: str = "result") -> Path:
        return self._write_json_file(relative, payload, kind)

    def register_existing(self, relative: str, kind: str = "result", extra: dict | None = None) -> Path:
        path = self.run_dir / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        self._register(path, kind, extra)
        return path

    def register_directory(self, relative: str, kind: str = "raw") -> list[Path]:
        directory = self.run_dir / relative
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        paths = sorted(path for path in directory.rglob("*") if path.is_file())
        for path in paths:
            self._register(path, kind)
        return paths

    def register_profiler_directory(self, relative: str) -> list[Path]:
        directory = self.run_dir / relative
        if not directory.is_dir():
            return []
        paths = sorted(path for path in directory.rglob("*") if path.is_file())
        for path in paths:
            kind = "profiler_csv" if path.suffix.lower() == ".csv" else "profiler_artifact"
            self._register(path, kind)
        return paths

    def capture_file(self, relative: str, source: Path, kind: str = "raw") -> Path:
        target = self.run_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        self._register(target, kind, {"source": str(source)})
        return target

    def capture_profiler_csv(self, profile_dir: Path, label: str) -> list[Path]:
        profile_dir = Path(profile_dir)
        csv_files = sorted(profile_dir.rglob("*.csv")) if profile_dir.exists() else []
        if not csv_files:
            raise RuntimeError(f"WAVE5_PROFILER_CSV_MISSING: no CSV under {profile_dir}")
        copied = []
        for source in csv_files:
            relative = source.relative_to(profile_dir).as_posix()
            target = self.run_dir / "profiler" / label / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            self._register(target, "profiler_csv", {"source": str(source)})
            copied.append(target)
        return copied

    def run_command(
        self,
        name: str,
        cmd: list[str],
        *,
        cwd: Path | None = None,
        env: dict | None = None,
        timeout: float = 300.0,
        grace_seconds: float = 2.0,
    ) -> int:
        stdout_path = self.run_dir / "raw" / f"{name}.stdout.log"
        stderr_path = self.run_dir / "raw" / f"{name}.stderr.log"
        intercepted = None
        try:
            result = run_process_group(
                cmd, timeout=timeout, cwd=cwd or self.repo_root, env=env,
                grace_seconds=grace_seconds,
                stdout_path=stdout_path, stderr_path=stderr_path,
            )
        except ProcessInterrupted as exc:
            result = exc.result
            intercepted = exc
        if not stdout_path.exists():
            stdout_path.write_text(result.stdout, encoding="utf-8")
        if not stderr_path.exists():
            stderr_path.write_text(result.stderr, encoding="utf-8")
        elif result.timed_out and result.stderr:
            with stderr_path.open("a", encoding="utf-8") as handle:
                handle.write(result.stderr)
        if result.stdout:
            sys.stdout.write(result.stdout)
        if result.stderr:
            sys.stderr.write(result.stderr)
        metadata = {"command": cmd, "timeout_seconds": timeout, "timed_out": result.timed_out,
                    "elapsed_seconds": result.elapsed_seconds}
        self._register(stdout_path, "raw_log", {**metadata, "stream": "stdout"})
        self._register(stderr_path, "raw_log", {**metadata, "stream": "stderr"})
        if intercepted is not None:
            raise intercepted
        if result.timed_out:
            raise Wave5CommandTimeout(name, result)
        return int(result.returncode)

    def _scan_unregistered(self) -> None:
        if not self.run_dir.is_dir():
            return
        for path in sorted(p for p in self.run_dir.rglob("*") if p.is_file()):
            relative = self._relative(path)
            if relative in self._files or relative == "manifest.json":
                continue
            if relative.startswith("profiler/"):
                kind = "profiler_csv" if path.suffix.lower() == ".csv" else "profiler_artifact"
            elif relative.startswith("raw/"):
                kind = "raw_log" if path.suffix == ".log" else "raw_artifact"
            else:
                kind = "artifact"
            self._register(path, kind)

    def finalize(self, status: str, metadata: dict | None = None) -> dict:
        self._scan_unregistered()
        summary = {
            "run_id": self.run_id,
            "status": status,
            "finished_at_utc": _utc_now(),
            "git": self.git,
            "metadata": metadata or {},
        }
        self._write_json_file("summary.json", summary, "summary")
        files = [self._files[key] for key in sorted(self._files)]
        manifest = {
            "run_id": self.run_id,
            "status": status,
            "finished_at_utc": summary["finished_at_utc"],
            "git": self.git,
            "files": files,
        }
        manifest_path = self._write_json_file("manifest.json", manifest, "manifest")
        archives = self.root / "archives"
        archives.mkdir(exist_ok=True)
        tar_path = archives / f"{self.run_id}.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tar:
            tar.add(self.run_dir, arcname=self.run_id)
        tar_sha = sha256_file(tar_path)
        (tar_path.with_suffix(tar_path.suffix + ".sha256")).write_text(
            f"{tar_sha}  {tar_path.name}\n", encoding="utf-8"
        )
        return {
            "run_dir": str(self.run_dir),
            "manifest": str(manifest_path),
            "archive": str(tar_path),
            "archive_sha256": tar_sha,
        }


def recover_archive(root: str | Path, repo_root: str | Path, run_id: str,
                    status: str, metadata: dict | None = None) -> dict:
    """Finalize an archive left partial by a killed experiment process."""
    archive = Wave5Archive.__new__(Wave5Archive)
    archive.root = Path(root).resolve()
    archive.repo_root = Path(repo_root).resolve()
    archive.run_id = run_id
    archive.run_dir = archive.root / run_id
    if not archive.run_dir.is_dir():
        raise FileNotFoundError(archive.run_dir)
    manifest_path = archive.run_dir / "manifest.json"
    if manifest_path.is_file():
        return {"run_dir": str(archive.run_dir), "manifest": str(manifest_path),
                "status": "already_finalized"}
    git_path = archive.run_dir / "git.json"
    archive.git = json.loads(git_path.read_text(encoding="utf-8")) if git_path.is_file() else collect_git_identity(archive.repo_root)
    archive._files = {}
    return archive.finalize(status, metadata)
