"""Wave 5 end-to-end A/B benchmark runner for Ascend 910C.

The parent process never imports torch or touches the NPU without ``--worker``.
``--dry-run`` prints the complete command/scene plan offline.  Formal runs use
separate worker processes for independent repetitions, preserve the v0.3
global default, and archive raw results, profiler CSVs, environment metadata
and the exact commit identity through :mod:`wave5_archive`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import signal
import statistics
import sys
import time


HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from wave5_archive import Wave5Archive, Wave5CommandTimeout, collect_git_identity  # noqa: E402
from wave5_process import ProcessInterrupted  # noqa: E402


ROOT = HERE.parents[2]
PACKAGE_ROOT = HERE.parent

SCENE_SPECS = {
    "S0": {
        "description": "64x64 POT full-screen quad anchor; fixed raster, interpolate_trilinear + antialias",
        "resolution": [64, 64], "texture": [64, 64], "triangles": 2, "views": 1,
        "dynamic": False, "frozen_eligible": True, "api": "interpolate_trilinear+antialias (fixed raster)",
    },
    "S1": {
        "description": "512x512 oblique plane with full-period UV seam and mixed explicit LOD",
        "resolution": [512, 512], "texture": [512, 512], "triangles": 2, "views": 1,
        "dynamic": False, "frozen_eligible": True, "api": "interpolate_trilinear+antialias (fixed raster)",
    },
    "S2": {
        "description": "128x128 plane, NPOT 127x193 texture, both WRAP and CLAMP in one end-to-end step",
        "resolution": [128, 128], "texture": [127, 193], "triangles": 2, "views": 1,
        "dynamic": False, "frozen_eligible": True, "api": "interpolate_trilinear+antialias (fixed raster)",
    },
    "S3": {
        "description": "4-view 256x256 coherent NPOT texture pipeline on a 2048-triangle dome",
        "resolution": [256, 256], "texture": [257, 319], "triangles": 2048, "views": 4,
        "dynamic": False, "frozen_eligible": True, "api": "trilinear_texture (fixed raster/UV)",
    },
    "S4": {
        "description": "512x512 dense 49,928-triangle dome, shared 256x256 texture",
        "resolution": [512, 512], "texture": [256, 256], "triangles": 49928, "views": 1,
        "dynamic": False, "frozen_eligible": True, "api": "trilinear_texture (fixed raster/UV)",
    },
    "S5": {
        "description": "128x128 dynamic 2048-triangle dome; geometry/UV change every step and invalidate CSR",
        "resolution": [128, 128], "texture": [129, 131], "triangles": 2048, "views": 1,
        "dynamic": True, "frozen_eligible": False, "api": "rasterize+interpolate+trilinear_texture",
    },
}

ARM_ORDER = ("v03", "v04", "v04_frozen")
AVOCADO_SHA256 = "0d9d9e475accb3301604f3810efafd7166ab33698e201a2b480a97a009a76b22"


def arms_for_scene(scene_id: str) -> tuple[str, ...]:
    return ARM_ORDER if SCENE_SPECS[scene_id]["frozen_eligible"] else ("v03", "v04")


def _arm_config(arm: str) -> tuple[str, bool]:
    if arm == "v03":
        return "v03", False
    if arm == "v04":
        return "v04", False
    if arm == "v04_frozen":
        return "v04", True
    raise ValueError(f"unknown arm {arm}")


def _parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    fraction = position - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _worker_env() -> dict:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    locked = env.get("WAVE5_LOCKED_PYTHONPATH")
    if locked:
        # Attested remote site from build_native_attested.py; never shadow it
        # with the unbuilt source package directory.
        env["PYTHONPATH"] = locked
    else:
        python_path = str(PACKAGE_ROOT / "python")
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = python_path if not existing else python_path + os.pathsep + existing
    return env


class Wave5BudgetExpired(RuntimeError):
    pass


class Wave5Interrupted(RuntimeError):
    pass


def _run_deadline(args) -> float:
    own = time.time() + float(args.max_run_seconds)
    if args.deadline_epoch is not None:
        return min(own, float(args.deadline_epoch))
    return own


def _remaining(deadline: float) -> float:
    return deadline - time.time()


def _bounded_timeout(deadline: float, cap: float, label: str) -> float:
    remaining = _remaining(deadline)
    if remaining <= 1.0:
        raise Wave5BudgetExpired(f"WAVE5_BUDGET_EXHAUSTED before {label}")
    return max(1.0, min(float(cap), remaining))


def _grid_dome(grid_n: int):
    import numpy as np

    u = np.linspace(0.0, 1.0, grid_n, dtype=np.float32)
    v = np.linspace(0.0, 1.0, grid_n, dtype=np.float32)
    uu, vv = np.meshgrid(u, v, indexing="xy")
    x = (uu * 2.0 - 1.0) * 0.85
    y = (vv * 2.0 - 1.0) * 0.85
    r2 = np.clip(x * x + y * y, 0.0, 0.99)
    z = 0.5 - 0.35 * np.sqrt(1.0 - r2 * 0.5)
    pos = np.stack([x, y, z, np.ones_like(x)], axis=-1).reshape(-1, 4).astype(np.float32)
    uv = np.stack([uu * 2.0, vv * 2.0, np.zeros_like(uu)], axis=-1).reshape(-1, 3).astype(np.float32)
    idx = np.arange(grid_n * grid_n, dtype=np.int32).reshape(grid_n, grid_n)
    v00, v10 = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    v01, v11 = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    tri = np.concatenate([
        np.stack([v00, v10, v11], axis=-1),
        np.stack([v00, v11, v01], axis=-1),
    ], axis=0).astype(np.int32)
    a, b, c = pos[tri, :2].transpose(1, 0, 2)
    flip = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) < (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    tri[flip] = tri[flip, ::-1]
    return pos, uv, tri


def _camera_views(pos: "np.ndarray", views: int):
    import numpy as np

    output = []
    for index in range(views):
        angle = 2.0 * math.pi * index / views
        scale = 0.85 + 0.10 * math.sin(angle)
        rotated = pos.copy()
        c, s = math.cos(angle * 0.25), math.sin(angle * 0.25)
        x = rotated[:, 0] * c - rotated[:, 1] * s
        y = rotated[:, 0] * s + rotated[:, 1] * c
        rotated[:, 0] = x * scale
        rotated[:, 1] = y * scale
        output.append(rotated)
    return output


def _build_scene(scene_id: str, backend: str, use_frozen: bool, device, torch, np, dr):
    spec = SCENE_SPECS[scene_id]
    h, w = spec["texture"]
    res = spec["resolution"][0]
    n_pixels = res * res

    def tensor(array, dtype=torch.float32):
        return torch.tensor(array, device=device, dtype=dtype)

    def make_cache(sample_count: int, boundary: str = "wrap"):
        if backend != "v04":
            return None
        return dr.create_trilinear_plan_cache(
            (h, w), sample_count, device, boundary_mode=boundary,
            coarse_budget_bytes=81920, frozen_geometry=bool(use_frozen),
        )

    seeds = {"S0": 501, "S1": 502, "S2": 503, "S3": 504, "S4": 505, "S5": 506}
    rng = np.random.default_rng(seeds[scene_id])
    init_logits = (rng.normal(0.0, 0.2, size=(3, h, w))).astype(np.float32)

    if scene_id in ("S0", "S2"):
        pos_np = np.array([
            [-0.80, -0.80, 0.0, 1.0], [0.80, -0.80, 0.0, 1.0],
            [0.80, 0.80, 0.0, 1.0], [-0.80, 0.80, 0.0, 1.0],
        ], dtype=np.float32)
        tri_np = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        if scene_id == "S0":
            vertex_uv_np = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
            boundaries = ("wrap",)
            lod_np = np.zeros((n_pixels,), dtype=np.float32)
        else:
            vertex_uv_np = np.array([[-0.5, -0.5], [1.5, -0.5], [1.5, 1.5], [-0.5, 1.5]], dtype=np.float32)
            boundaries = ("wrap", "clamp")
            lod_np = np.linspace(0.0, 5.0, n_pixels, dtype=np.float32)
        pos = tensor(pos_np)
        tri = tensor(tri_np, torch.int32)
        vertex_uv = tensor(vertex_uv_np)
        lod = tensor(lod_np)
        rast = dr.rasterize(pos, tri, (res, res))
        caches = {mode: make_cache(n_pixels, mode) for mode in boundaries}
        target = tensor(rng.uniform(-0.2, 0.8, size=(3, n_pixels * len(boundaries))).astype(np.float32))

        def render(tex, phase):
            outputs = []
            for mode in boundaries:
                out = dr.interpolate_trilinear(
                    tex, vertex_uv, rast, tri, lod=lod, boundary_mode=mode,
                    backend=backend, plan_cache=caches[mode], frozen_geometry=use_frozen,
                )
                outputs.append(dr.antialias(out, rast, pos, tri, (res, res)))
            return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)

        return {"render": render, "target": target, "init_logits": init_logits, "n": n_pixels * len(boundaries)}

    if scene_id == "S1":
        poly = np.array([
            [-0.38, -0.79, 0.4, 2.5], [0.42, -0.79, 0.4, 2.5],
            [0.98, 0.83, -0.4, 1.0], [-0.98, 0.83, -0.4, 1.0],
        ], dtype=np.float32)
        poly[:, :3] *= poly[:, 3:]
        idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.int32)
        pos = tensor(poly[idx])
        coords = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [0.0, 3.0]], dtype=np.float32)[idx]
        coords[3:, 0] -= 1.0
        vertex_uv = tensor(coords.reshape(6, 2))
        tri = tensor(np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32), torch.int32)
        lod = tensor(np.linspace(0.0, 2.5, n_pixels, dtype=np.float32))
        rast = dr.rasterize(pos, tri, (res, res))
        cache = make_cache(n_pixels, "wrap")
        target = tensor(rng.uniform(-0.2, 0.8, size=(3, n_pixels)).astype(np.float32))

        def render(tex, phase):
            out = dr.interpolate_trilinear(
                tex, vertex_uv, rast, tri, lod=lod, boundary_mode="wrap",
                backend=backend, plan_cache=cache, frozen_geometry=use_frozen,
            )
            return dr.antialias(out, rast, pos, tri, (res, res))

        return {"render": render, "target": target, "init_logits": init_logits, "n": n_pixels}

    grid_n = {"S3": 33, "S4": 159, "S5": 33}[scene_id]
    pos_base, uv_attr_base, tri_np = _grid_dome(grid_n)
    tri = tensor(tri_np, torch.int32)
    boundaries = "wrap"
    if scene_id == "S3":
        views = int(spec["views"])
        positions = [tensor(view) for view in _camera_views(pos_base, views)]
        uv_attr = tensor(uv_attr_base)
        total_n = n_pixels * views
        lod = tensor(np.full((total_n,), 0.75, dtype=np.float32))
        rasts, uvs = [], []
        for pos in positions:
            rast = dr.rasterize(pos, tri, (res, res))
            uv = dr.interpolate(uv_attr, rast, tri, (res, res))[:2].contiguous()
            rasts.append(rast)
            uvs.append(uv)
        rast_all = torch.cat(rasts, dim=1)
        uv_all = torch.cat(uvs, dim=1)
        cache = make_cache(total_n, boundaries)
        target = tensor(rng.uniform(-0.2, 0.8, size=(3, total_n)).astype(np.float32))

        def render(tex, phase):
            return dr.trilinear_texture(
                tex, uv_all, rast_all, lod=lod, boundary_mode=boundaries,
                backend=backend, plan_cache=cache, frozen_geometry=use_frozen,
            )

        return {"render": render, "target": target, "init_logits": init_logits, "n": total_n}

    if scene_id == "S4":
        pos = tensor(pos_base)
        uv_attr = tensor(uv_attr_base)
        lod = tensor(np.full((n_pixels,), 0.75, dtype=np.float32))
        rast = dr.rasterize(pos, tri, (res, res))
        uv = dr.interpolate(uv_attr, rast, tri, (res, res))[:2].contiguous()
        cache = make_cache(n_pixels, boundaries)
        target = tensor(rng.uniform(-0.2, 0.8, size=(3, n_pixels)).astype(np.float32))

        def render(tex, phase):
            return dr.trilinear_texture(
                tex, uv, rast, lod=lod, boundary_mode=boundaries,
                backend=backend, plan_cache=cache, frozen_geometry=use_frozen,
            )

        return {"render": render, "target": target, "init_logits": init_logits, "n": n_pixels}

    # S5: geometry and UV change on every step.  A v04 plan cache is still
    # supplied, but frozen reuse must be refused by the Python/C++ geometry
    # keys; the benchmark never enables frozen_geometry for this scene.
    phase_count = 32
    pos_phases, uv_phases = [], []
    for phase in range(phase_count):
        p = pos_base.copy()
        scale = 0.92 + 0.05 * math.sin(0.7 * phase)
        angle = 0.10 * math.sin(0.5 * phase)
        c, s = math.cos(angle), math.sin(angle)
        x = (p[:, 0] * c - p[:, 1] * s) * scale
        y = (p[:, 0] * s + p[:, 1] * c) * scale
        p[:, 0], p[:, 1] = x, y
        uvp = uv_attr_base.copy()
        uvp[:, 0] += 0.04 * math.sin(0.4 * phase)
        uvp[:, 1] += 0.03 * math.cos(0.6 * phase)
        pos_phases.append(tensor(p))
        uv_phases.append(tensor(uvp))
    pos_work = pos_phases[0].clone()
    uv_work = uv_phases[0].clone()
    lod = tensor(np.linspace(0.25, 2.0, n_pixels, dtype=np.float32))
    cache = make_cache(n_pixels, boundaries)
    target = tensor(rng.uniform(-0.2, 0.8, size=(3, n_pixels)).astype(np.float32))

    def render(tex, phase):
        index = int(phase) % phase_count
        pos_work.copy_(pos_phases[index])
        uv_work.copy_(uv_phases[index])
        rast = dr.rasterize(pos_work, tri, (res, res))
        uv = dr.interpolate(uv_work, rast, tri, (res, res))[:2].contiguous()
        return dr.trilinear_texture(
            tex, uv, rast, lod=lod, boundary_mode=boundaries,
            backend=backend, plan_cache=cache, frozen_geometry=False,
        )

    return {"render": render, "target": target, "init_logits": init_logits, "n": n_pixels}


def _runtime_info(torch, torch_npu, dr, device) -> dict:
    def safe(fn):
        try:
            return fn()
        except Exception as exc:  # dependency-specific query; recorded explicitly
            return {"unavailable": f"{type(exc).__name__}: {exc}"}

    extension_path = None
    try:
        extension = sys.modules.get("ascend_diffrast._ascend_diffrast_c")
        extension_path = getattr(extension, "__file__", None)
    except Exception:
        extension_path = None
    return {
        "torch_version": torch.__version__,
        "torch_npu_version": getattr(torch_npu, "__version__", None),
        "cxx11_abi": int(torch._C._GLIBCXX_USE_CXX11_ABI),
        "device": str(device),
        "device_count": safe(lambda: int(torch.npu.device_count())),
        "device_name": safe(lambda: torch.npu.get_device_name(0)),
        "ascend_diffrast_version": dr.__version__,
        "ascend_diffrast_file": str(pathlib.Path(dr.__file__).resolve()),
        "extension_file": extension_path,
        "default_trilinear_backend": dr.get_trilinear_backend(),
    }


def _correctness_check(scene_id: str, backend: str, use_frozen: bool, device, torch, np, dr) -> dict:
    def evaluate(selected_backend: str, selected_frozen: bool):
        scene = _build_scene(scene_id, selected_backend, selected_frozen, device, torch, np, dr)
        logits = torch.tensor(scene["init_logits"], device=device, dtype=torch.float32, requires_grad=True)
        out = scene["render"](torch.sigmoid(logits), 0)
        loss = torch.mean((out - scene["target"]) ** 2)
        loss.backward()
        return out.detach().cpu(), logits.grad.detach().cpu(), float(loss.detach().item())

    if backend == "v03":
        out, grad, loss = evaluate("v03", False)
        finite = bool(torch.isfinite(out).all().item() and torch.isfinite(grad).all().item())
        return {
            "mode": "self_reference", "forward_max_abs": 0.0, "gradient_max_excess": 0.0,
            "loss_abs": 0.0, "finite": finite, "passed": finite,
        }

    ref_out, ref_grad, ref_loss = evaluate("v03", False)
    got_out, got_grad, got_loss = evaluate(backend, use_frozen)
    finite = bool(
        torch.isfinite(ref_out).all().item() and torch.isfinite(ref_grad).all().item()
        and torch.isfinite(got_out).all().item() and torch.isfinite(got_grad).all().item()
    )
    forward_max = float((got_out - ref_out).abs().max().item()) if got_out.numel() else 0.0
    forward_tol = 1e-5 + 1e-4 * ref_out.abs()
    forward_excess = float(((got_out - ref_out).abs() - forward_tol).max().item()) if got_out.numel() else 0.0
    grad_tol = 1e-6 + 1e-4 * ref_grad.abs()
    gradient_excess = float(((got_grad - ref_grad).abs() - grad_tol).max().item()) if got_grad.numel() else 0.0
    passed = bool(finite and forward_excess <= 0.0 and gradient_excess <= 0.0)
    return {
        "mode": "against_v03",
        "forward_max_abs": forward_max,
        "forward_max_excess": forward_excess,
        "forward_atol": 1e-5,
        "forward_rtol": 1e-4,
        "gradient_max_excess": gradient_excess,
        "gradient_atol": 1e-6,
        "gradient_rtol": 1e-4,
        "loss_abs": abs(got_loss - ref_loss),
        "finite": finite,
        "passed": passed,
    }


def _benchmark_scene(scene_id: str, backend: str, use_frozen: bool, device, torch, np, dr,
                     warmup: int, iters: int) -> dict:
    scene = _build_scene(scene_id, backend, use_frozen, device, torch, np, dr)
    logits = torch.tensor(scene["init_logits"], device=device, dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=0.02)
    phase = [0]

    def step():
        optimizer.zero_grad(set_to_none=False)
        tex = torch.sigmoid(logits)
        out = scene["render"](tex, phase[0])
        phase[0] += 1
        loss = torch.mean((out - scene["target"]) ** 2)
        loss.backward()
        optimizer.step()
        return out.detach(), loss.detach()

    for _ in range(warmup):
        step()
    torch.npu.synchronize()
    timings_ms = []
    nonfinite = 0
    for _ in range(iters):
        torch.npu.synchronize()
        start = time.perf_counter()
        out, loss = step()
        torch.npu.synchronize()
        timings_ms.append((time.perf_counter() - start) * 1000.0)
        if not bool(torch.isfinite(out).all().item()) or not bool(torch.isfinite(loss).all().item()):
            nonfinite += 1
    if logits.grad is None or not bool(torch.isfinite(logits.grad).all().item()):
        nonfinite += 1
    peak_allocated = float(torch.npu.max_memory_allocated(device)) / (1024.0 * 1024.0)
    peak_reserved = float(torch.npu.max_memory_reserved(device)) / (1024.0 * 1024.0)
    return {
        "timings_ms": timings_ms,
        "median_ms": statistics.median(timings_ms),
        "p25_ms": _percentile(timings_ms, 0.25),
        "p75_ms": _percentile(timings_ms, 0.75),
        "min_ms": min(timings_ms),
        "max_ms": max(timings_ms),
        "final_loss": float(loss.item()),
        "peak_allocated_mb": peak_allocated,
        "peak_reserved_mb": peak_reserved,
        "nan_inf": nonfinite,
    }


def _write_json(path: pathlib.Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _run_worker_scenes(result, selected, correctness_fn, benchmark_fn, write_result, deadline=None):
    """Run correctness first for each scene and stop before timing on failure."""
    result["scenes"] = {}
    for scene_id in selected:
        if deadline is not None and time.time() >= deadline:
            result["status"] = "INTERRUPTED_BUDGET"
            result["measurement_skipped_reason"] = f"deadline exceeded before {scene_id}"
            write_result(result)
            return False
        correctness = correctness_fn(scene_id)
        entry = {
            "correctness": correctness,
            "passed": bool(correctness["passed"]),
            "spec": SCENE_SPECS[scene_id],
        }
        result["scenes"][scene_id] = entry
        if not correctness["passed"]:
            entry["measurement_skipped"] = True
            entry["measurement_skipped_reason"] = "correctness_failed"
            result["status"] = "FAIL"
            write_result(result)
            return False
        result["status"] = "MEASURING"
        write_result(result)
        measured = benchmark_fn(scene_id)
        entry.update(measured)
        entry["passed"] = bool(correctness["passed"] and measured["nan_inf"] == 0)
        result["status"] = "PASS" if entry["passed"] else "FAIL"
        write_result(result)
        if not entry["passed"]:
            return False
    result["status"] = "PASS"
    write_result(result)
    return True


def run_worker(args) -> int:
    import numpy as np
    import torch
    import torch_npu  # noqa: F401
    import ascend_diffrast as dr

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.set_num_threads(1)
    if dr.get_trilinear_backend() != "v03":
        raise RuntimeError("WAVE5_DEFAULT_BACKEND_CHANGED: global default must remain v03")
    backend, use_frozen = _arm_config(args.arm)
    selected = [scene for scene in _parse_csv(args.scenes) if args.arm in arms_for_scene(scene)]
    deadline = getattr(args, "deadline_epoch", None)
    result = {
        "schema": "wave5-ab-worker-v1",
        "arm": args.arm,
        "backend": backend,
        "frozen_geometry": bool(use_frozen),
        "repeat": args.repeat,
        "warmup": args.warmup,
        "iters": args.iters,
        "runtime": _runtime_info(torch, torch_npu, dr, device),
        "status": "RUNNING",
        "scenes": {},
    }
    output = pathlib.Path(args.output)

    def correctness_fn(scene_id):
        return _correctness_check(scene_id, backend, use_frozen, device, torch, np, dr)

    def benchmark_fn(scene_id):
        torch.npu.empty_cache()
        torch.npu.reset_peak_memory_stats(device)
        return _benchmark_scene(
            scene_id, backend, use_frozen, device, torch, np, dr, args.warmup, args.iters
        )

    try:
        _run_worker_scenes(
            result, selected, correctness_fn, benchmark_fn,
            lambda payload: _write_json(output, payload), deadline=deadline,
        )
    except BaseException as exc:
        result["status"] = "FAIL"
        result["error"] = f"{type(exc).__name__}: {exc}"
        _write_json(output, result)
        return 1
    result["default_backend_after"] = dr.get_trilinear_backend()
    _write_json(output, result)
    if result["status"] == "PASS":
        for scene_id, entry in result["scenes"].items():
            print(f"WAVE5 {args.arm} rep={args.repeat} {scene_id}: "
                  f"median={entry.get('median_ms', float('nan')):.3f} ms passed=True", flush=True)
        return 0
    failed = [scene for scene, entry in result["scenes"].items() if not entry.get("passed")]
    print(f"WAVE5_WORKER_FAILED arm={args.arm} scenes={failed} reason={result.get('status')}",
          file=sys.stderr)
    return 1


def run_profile_worker(args) -> int:
    result = {
        "schema": "wave5-ab-profile-v1",
        "scene": args.profile_scene,
        "arm": args.arm,
        "steps": args.profile_steps,
        "kernel_details_csv": [],
        "status": "FAIL",
    }
    output = pathlib.Path(args.output)
    kernel_csv = []
    try:
        import torch
        import torch_npu
        import ascend_diffrast as dr

        device = torch.device("npu:0")
        torch.npu.set_device(device)
        torch.set_num_threads(1)
        backend, use_frozen = _arm_config(args.arm)
        result.update(backend=backend, frozen_geometry=bool(use_frozen))
        scene = _build_scene(args.profile_scene, backend, use_frozen, device, torch, __import__("numpy"), dr)
        logits = torch.tensor(scene["init_logits"], device=device, dtype=torch.float32, requires_grad=True)
        optimizer = torch.optim.Adam([logits], lr=0.02)
        phase = [0]

        def step():
            optimizer.zero_grad(set_to_none=False)
            out = scene["render"](torch.sigmoid(logits), phase[0])
            phase[0] += 1
            loss = torch.mean((out - scene["target"]) ** 2)
            loss.backward()
            optimizer.step()

        for _ in range(2):
            step()
        torch.npu.synchronize()
        profile_dir = pathlib.Path(args.profile_dir)
        profile_dir.mkdir(parents=True, exist_ok=True)
        profiler = torch_npu.profiler
        level_name = "Level2" if hasattr(profiler.ProfilerLevel, "Level2") else "Level1"
        level = getattr(profiler.ProfilerLevel, level_name)
        experimental = profiler._ExperimentalConfig(
            profiler_level=level,
            aic_metrics=profiler.AiCMetrics.PipeUtilization,
            l2_cache=False,
            data_simplification=False,
        )
        with profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
            schedule=profiler.schedule(wait=0, warmup=0, active=args.profile_steps, repeat=1),
            on_trace_ready=profiler.tensorboard_trace_handler(str(profile_dir)),
            record_shapes=False,
            profile_memory=True,
            with_stack=False,
            experimental_config=experimental,
        ) as prof:
            for _ in range(args.profile_steps):
                step()
                prof.step()
        torch.npu.synchronize()
        kernel_csv = sorted(profile_dir.rglob("kernel_details.csv"))
        result.update(
            profiler_level=level_name,
            kernel_details_csv=[str(path) for path in kernel_csv],
            runtime=_runtime_info(torch, torch_npu, dr, device),
            status="PASS" if kernel_csv else "FAIL",
        )
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    _write_json(output, result)
    if not kernel_csv:
        print("WAVE5_PROFILER_KERNEL_DETAILS_MISSING", file=sys.stderr)
        return 1
    return 0


def _dry_run_plan(args) -> dict:
    scenes = _parse_csv(args.scenes)
    profile_scenes = _parse_csv(args.profile_scenes) if args.profile_scenes else scenes
    profile_arms = _parse_csv(args.profile_arms) if args.profile_arms != "all" else list(ARM_ORDER)
    try:
        git_identity = collect_git_identity(ROOT)
    except Exception as exc:
        git_identity = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "schema": "wave5-ab-plan-v1",
        "git": git_identity,
        "npu_allocated": False,
        "scenes": {scene: SCENE_SPECS[scene] for scene in scenes},
        "arms_by_scene": {scene: list(arms_for_scene(scene)) for scene in scenes},
        "repeats": args.repeats,
        "warmup": args.warmup,
        "iters": args.iters,
        "preflight": [
            sys.executable, str(PACKAGE_ROOT / "tests" / "wave5_npu_preflight.py"),
            "--output", "<archive>/raw/preflight.json"
        ],
        "local_budget_guard": {
            "max_run_seconds": args.max_run_seconds,
            "deadline_epoch": args.deadline_epoch,
            "note": "The allocation supervisor passes an immutable --deadline-epoch; every child runs in its own process group and is killed on timeout.",
        },
        "original_stress": {
            "training": {"script": "scripts/v03_train_stress.py", "steps": args.stress_train_steps,
                         "repeats": args.stress_repeats, "required_asset": str(args.avocado_bin),
                         "required_asset_sha256": AVOCADO_SHA256},
            "dense_multiview": {"script": "scripts/v03_geom_multiview_stress.py",
                                 "dense_iters": args.stress_dense_iters,
                                 "multiview_iters": args.stress_multiview_iters,
                                 "repeats": args.stress_repeats},
        },
        "profiler": {
            "scenes": profile_scenes,
            "arms": [arm for arm in profile_arms if arm in ARM_ORDER],
            "steps": args.profile_steps,
        },
        "archive_root": str(args.archive_root),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--scenes", default=",".join(SCENE_SPECS))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--profile-scenes", default="")
    parser.add_argument("--profile-arms", default="all")
    parser.add_argument("--profile-steps", type=int, default=3)
    parser.add_argument("--stress-repeats", type=int, default=3)
    parser.add_argument("--stress-train-steps", type=int, default=200)
    parser.add_argument("--stress-dense-iters", type=int, default=10)
    parser.add_argument("--stress-multiview-iters", type=int, default=8)
    parser.add_argument("--avocado-bin", type=pathlib.Path, default=ROOT / "avocado.bin")
    parser.add_argument("--skip-original-stress", action="store_true")
    parser.add_argument("--skip-profiler", action="store_true")
    parser.add_argument("--archive-root", type=pathlib.Path, default=ROOT / "artifacts" / "wave5")
    parser.add_argument("--run-id")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--max-run-seconds", type=float, default=1800.0,
                        help="Local work budget for this runner invocation")
    parser.add_argument("--deadline-epoch", type=float, default=None,
                        help="Immutable wall-clock deadline supplied by the allocation supervisor")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--profile-worker", action="store_true")
    parser.add_argument("--arm", choices=ARM_ORDER)
    parser.add_argument("--backend", choices=("v03", "v04"))
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--profile-scene", choices=tuple(SCENE_SPECS))
    parser.add_argument("--profile-dir", type=pathlib.Path)
    args = parser.parse_args(argv)
    if args.worker or args.profile_worker:
        if not args.output:
            parser.error("--output is required for worker modes")
        return run_worker(args) if args.worker else run_profile_worker(args)
    if args.dry_run:
        print(json.dumps(_dry_run_plan(args), indent=2, sort_keys=True))
        return 0
    if args.scenes and any(scene not in SCENE_SPECS for scene in _parse_csv(args.scenes)):
        parser.error("unknown scene in --scenes")
    if args.repeats < 1 or args.warmup < 1 or args.iters < 1:
        parser.error("repetitions, warmup and iters must be positive")
    if not math.isfinite(args.max_run_seconds) or args.max_run_seconds <= 0:
        parser.error("--max-run-seconds must be finite and positive")
    if args.deadline_epoch is not None and not math.isfinite(args.deadline_epoch):
        parser.error("--deadline-epoch must be finite")
    if (args.profile_steps < 1 or args.stress_repeats < 1 or args.stress_train_steps < 1
            or args.stress_dense_iters < 1 or args.stress_multiview_iters < 1):
        parser.error("profile/stress counts must be positive")
    if args.profile_scenes and any(scene not in SCENE_SPECS for scene in _parse_csv(args.profile_scenes)):
        parser.error("unknown scene in --profile-scenes")
    if not args.skip_original_stress and not args.avocado_bin.is_file():
        parser.error(f"missing Avocado asset {args.avocado_bin}; supply --avocado-bin or --skip-original-stress")
    if not args.skip_original_stress and _sha256_file(args.avocado_bin) != AVOCADO_SHA256:
        parser.error(f"Avocado asset SHA-256 mismatch: expected {AVOCADO_SHA256}")

    env = _worker_env()
    archive = Wave5Archive(
        args.archive_root, ROOT, run_id=args.run_id, require_clean=not args.allow_dirty, environment=env,
    )
    status = "failed"
    deadline = _run_deadline(args)
    metadata = {"scenes": _parse_csv(args.scenes), "repeat_order": [],
                "deadline_epoch": deadline, "max_run_seconds": args.max_run_seconds}
    previous_signals = {}

    def interrupt_handler(signum, frame):
        raise Wave5Interrupted(f"received signal {signum}; worker process groups will be killed")

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        previous_signals[sig] = signal.signal(sig, interrupt_handler)
    try:
        preflight_rel = "raw/preflight.json"
        preflight_timeout = _bounded_timeout(deadline, 300.0, "NPU preflight")
        code = archive.run_command(
            "preflight_npu_tests",
            [sys.executable, str(PACKAGE_ROOT / "tests" / "wave5_npu_preflight.py"),
             "--output", str(archive.run_dir / preflight_rel)],
            cwd=PACKAGE_ROOT, env=env, timeout=preflight_timeout,
        )
        if (archive.run_dir / preflight_rel).is_file():
            archive.register_existing(preflight_rel, "preflight_result")
        if code != 0:
            raise RuntimeError(f"strict NPU preflight failed with exit code {code}")

        if not args.skip_original_stress:
            for backend in ("v03", "v04"):
                for repeat in range(args.stress_repeats):
                    rel = f"raw/original/train/{backend}/rep-{repeat}"
                    code = archive.run_command(
                        f"original_train_{backend}_rep{repeat}",
                        [sys.executable, str(ROOT / "scripts" / "v03_train_stress.py"),
                         "--backend", backend, "--steps", str(args.stress_train_steps),
                         "--output-dir", str(archive.run_dir / rel),
                         "--avocado-bin", str(args.avocado_bin.resolve())],
                        env=env, timeout=_bounded_timeout(deadline, 600.0, "original training stress"),
                    )
                    if (archive.run_dir / rel).is_dir():
                        archive.register_directory(rel, "original_stress_result")
                    if code != 0:
                        raise RuntimeError(f"original training stress {backend} rep {repeat} failed: {code}")
                    rel_geom = f"raw/original/geom/{backend}/rep-{repeat}"
                    code = archive.run_command(
                        f"original_geom_{backend}_rep{repeat}",
                        [sys.executable, str(ROOT / "scripts" / "v03_geom_multiview_stress.py"),
                         "--backend", backend, "--reps", "1", "--dense-iters", str(args.stress_dense_iters),
                         "--multiview-iters", str(args.stress_multiview_iters),
                         "--output-dir", str(archive.run_dir / rel_geom)],
                        env=env, timeout=_bounded_timeout(deadline, 900.0, "original geometry stress"),
                    )
                    if (archive.run_dir / rel_geom).is_dir():
                        archive.register_directory(rel_geom, "original_stress_result")
                    if code != 0:
                        raise RuntimeError(f"original geometry stress {backend} rep {repeat} failed: {code}")

        scenes = _parse_csv(args.scenes)
        for repeat in range(args.repeats):
            order = list(ARM_ORDER if repeat % 2 == 0 else reversed(ARM_ORDER))
            metadata["repeat_order"].append({"repeat": repeat, "arms": order})
            for arm in order:
                rel = f"raw/ab/rep-{repeat}/{arm}.json"
                code = archive.run_command(
                    f"ab_{arm}_rep{repeat}",
                    [sys.executable, str(pathlib.Path(__file__).resolve()), "--worker", "--arm", arm,
                     "--repeat", str(repeat), "--scenes", ",".join(scenes), "--warmup", str(args.warmup),
                     "--iters", str(args.iters), "--output", str(archive.run_dir / rel),
                     "--deadline-epoch", str(deadline)],
                    env=env, timeout=_bounded_timeout(deadline, 600.0, f"A/B worker {arm} rep {repeat}"),
                )
                if (archive.run_dir / rel).is_file():
                    archive.register_existing(rel, "ab_result")
                if code != 0:
                    raise RuntimeError(f"Wave 5 worker arm={arm} repeat={repeat} failed: {code}")

        if not args.skip_profiler:
            profile_scenes = _parse_csv(args.profile_scenes) if args.profile_scenes else scenes
            profile_arms = _parse_csv(args.profile_arms) if args.profile_arms != "all" else list(ARM_ORDER)
            for scene in profile_scenes:
                for arm in profile_arms:
                    if arm not in arms_for_scene(scene):
                        continue
                    label = f"{scene}/{arm}"
                    profile_rel = f"profiler/{label}"
                    profile_path = archive.run_dir / profile_rel
                    rel = f"raw/profiler/{scene}/{arm}.json"
                    try:
                        code = archive.run_command(
                            f"profile_{scene}_{arm}",
                            [sys.executable, str(pathlib.Path(__file__).resolve()), "--profile-worker",
                             "--arm", arm, "--profile-scene", scene, "--profile-dir", str(profile_path),
                             "--profile-steps", str(args.profile_steps),
                             "--output", str(archive.run_dir / rel)],
                            env=env, timeout=_bounded_timeout(deadline, 300.0, f"profiler {label}"),
                        )
                    finally:
                        if (archive.run_dir / rel).is_file():
                            archive.register_existing(rel, "profile_result")
                        archive.register_profiler_directory(profile_rel)
                    if code != 0:
                        raise RuntimeError(f"profiler failed for {label}: {code}")
                    if not list(profile_path.rglob("kernel_details.csv")):
                        raise RuntimeError(f"WAVE5_PROFILER_CSV_MISSING: {label}")
        status = "complete"
    except (Wave5CommandTimeout, Wave5BudgetExpired) as exc:
        status = "interrupted_timeout"
        metadata["failure"] = str(exc)
        print(f"WAVE5_RUN_FAILED: {metadata['failure']}", file=sys.stderr)
    except (ProcessInterrupted, Wave5Interrupted, KeyboardInterrupt) as exc:
        status = "interrupted"
        metadata["failure"] = f"{type(exc).__name__}: {exc}"
        print(f"WAVE5_RUN_FAILED: {metadata['failure']}", file=sys.stderr)
    except Exception as exc:
        metadata["failure"] = f"{type(exc).__name__}: {exc}"
        print(f"WAVE5_RUN_FAILED: {metadata['failure']}", file=sys.stderr)
    finally:
        archive_info = archive.finalize(status, metadata)
        for sig, handler in previous_signals.items():
            signal.signal(sig, handler)
        print(json.dumps(archive_info, indent=2, sort_keys=True))
    return 0 if status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
