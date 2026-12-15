"""Bounded subprocess execution with complete process-group cleanup."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import signal
import subprocess
import time


@dataclass
class ProcessResult:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    elapsed_seconds: float


class ProcessInterrupted(RuntimeError):
    def __init__(self, message: str, result: ProcessResult):
        super().__init__(message)
        self.result = result


def _signal_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def _signal_pid(pid: int, sig: int) -> None:
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        pass


def _descendant_pids(root_pid: int) -> list[int]:
    """Collect descendants even when a child called setsid/start_new_session."""
    proc = Path("/proc")
    if not proc.is_dir():
        return []
    children: dict[int, list[int]] = {}
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            text = (entry / "stat").read_text(encoding="ascii", errors="replace")
            suffix = text[text.rfind(")") + 2:].split()
            pid, ppid = int(entry.name), int(suffix[1])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(ppid, []).append(pid)
    found = []
    pending = [root_pid]
    seen = {root_pid}
    while pending:
        parent = pending.pop()
        for child in children.get(parent, []):
            if child in seen:
                continue
            seen.add(child)
            found.append(child)
            pending.append(child)
    return found


def kill_process_group(proc: subprocess.Popen, grace_seconds: float = 2.0) -> None:
    """Terminate the whole session/process group, including already-orphaned children."""
    pgid = proc.pid
    descendants = _descendant_pids(pgid)
    _signal_group(pgid, signal.SIGTERM)
    for pid in descendants:
        _signal_pid(pid, signal.SIGTERM)
    deadline = time.monotonic() + max(0.0, grace_seconds)
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    # Even when the leader exited, descendants may still be alive in this group.
    _signal_group(pgid, signal.SIGKILL)
    for pid in descendants:
        _signal_pid(pid, signal.SIGKILL)
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _decode(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value


def run_process_group(
    cmd: list[str],
    *,
    timeout: float,
    cwd: str | os.PathLike | None = None,
    env: dict | None = None,
    grace_seconds: float = 2.0,
    stdout_path: str | os.PathLike | None = None,
    stderr_path: str | os.PathLike | None = None,
) -> ProcessResult:
    """Run ``cmd`` in a fresh session and kill every descendant on timeout/interruption."""
    if timeout <= 0:
        if stdout_path is not None:
            open(stdout_path, "w", encoding="utf-8").close()
        if stderr_path is not None:
            open(stderr_path, "w", encoding="utf-8").write(f"timeout before start: {timeout:.3f}s\n")
        message = "" if stderr_path is not None else f"timeout before start: {timeout:.3f}s\n"
        return ProcessResult(None, "", message, True, 0.0)
    started = time.monotonic()
    out_stream = open(stdout_path, "w", encoding="utf-8") if stdout_path is not None else subprocess.PIPE
    err_stream = open(stderr_path, "w", encoding="utf-8") if stderr_path is not None else subprocess.PIPE
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=env, text=True,
        stdout=out_stream, stderr=err_stream,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return ProcessResult(proc.returncode, stdout or "", stderr or "", False, time.monotonic() - started)
    except subprocess.TimeoutExpired as exc:
        partial_out, partial_err = _decode(exc.stdout), _decode(exc.stderr)
        kill_process_group(proc, grace_seconds=grace_seconds)
        try:
            stdout, stderr = proc.communicate(timeout=5.0)
        except subprocess.TimeoutExpired:
            stdout, stderr = partial_out, partial_err
        message = (stderr or "") + f"\nBENCH_TIMEOUT after {timeout:.3f}s; process group {proc.pid} killed"
        if stderr_path is not None:
            with open(stderr_path, "a", encoding="utf-8") as handle:
                handle.write(message)
            message = ""
        return ProcessResult(None, stdout or partial_out, message, True, time.monotonic() - started)
    except BaseException:
        kill_process_group(proc, grace_seconds=grace_seconds)
        try:
            stdout, stderr = proc.communicate(timeout=5.0)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
        result = ProcessResult(proc.returncode, stdout or "", stderr or "", False, time.monotonic() - started)
        raise ProcessInterrupted("Bench subprocess interrupted; process group killed", result)
    finally:
        for stream in (out_stream, err_stream):
            if hasattr(stream, "close"):
                stream.close()
