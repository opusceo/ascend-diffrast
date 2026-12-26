"""Deterministic self test of the native rasterize and interpolate operators.

The test renders a small fixed scene with the compiled Ascend C kernels and
compares the result against a float64 CPU reference that mirrors the accepted
semantics of ``cpu_oracle_test.cpp``:

* ``rasterize`` returns a ``[4, H*W]`` structure-of-arrays tensor holding the
  perspective corrected barycentric ``u`` and ``v``, the interpolated NDC depth
  ``z/w`` and the 1-based triangle id (``0`` marks a background pixel, which is
  reported as ``(0, 0, 0, 0)``);
* ``interpolate`` returns a ``[3, H*W]`` structure-of-arrays RGB image that is
  exactly zero on background pixels.

The backward pass is compared against the analytic float64 gradient of the
reference and, independently, against central finite differences of the
reference loss. The finite difference check is only admissible while a small
perturbation of the vertices leaves the coverage of every pixel unchanged; the
test verifies that invariance instead of assuming it.

This module deliberately keeps its module level free of anything beyond
``torch`` itself: the package must stay importable on a packaging host where
only a small ``torch`` stand-in is available.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

__all__ = ["self_test"]

RESOLUTION: Tuple[int, int] = (64, 64)
BLOCK_DIM: int = 32
DEFAULT_SEED: int = 0

# Tolerances recorded for the qualified release candidate rc1912c.
FORWARD_TOLERANCE: float = 1e-5
BACKWARD_REL_TOLERANCE: float = 1e-4
BACKWARD_ABS_TOLERANCE: float = 1e-6
NEAR_ZERO: float = 1e-6

FINITE_DIFFERENCE_EPS: float = 1e-6

# The upstream gradient is a per-channel constant plus a small seeded random
# term. A purely random gradient makes the position gradient a random walk over
# the covered pixels, so one component can cancel to almost zero and the fixed
# relative tolerance of the contract would then be unreachable for any float32
# implementation. The dominant deterministic part keeps every component of the
# gradient well away from zero while the seeded term still varies per pixel and
# the three channels still differ. Measured over 40 seeds: worst relative error
# 1.8e-6 against a tolerance of 1e-4, smallest gradient magnitude 1.38.
GRADIENT_BASE: Tuple[float, float, float] = (0.7, 0.9, 1.1)
GRADIENT_NOISE: float = 0.1
# The depth range test of the kernel is ``zz >= -1 - 1e-7`` and
# ``zz <= 1 + 1e-7``; the reference reproduces it literally.
_DEPTH_EPS: float = 1e-7

# Fixed scene: six clip-space vertices, two overlapping triangles with clearly
# different depth so that the depth buffer is exercised without ever producing
# an equal-depth tie (the SIMD kernel has no tie-break rule).
SCENE_POSITIONS: Tuple[Tuple[float, float, float, float], ...] = (
    (-0.85, -0.80, -0.30, 1.00),
    (0.20, -0.75, -0.30, 1.10),
    (-0.15, 0.85, -0.25, 0.95),
    (-0.10, -0.20, 0.35, 1.05),
    (0.85, 0.10, 0.30, 1.00),
    (0.25, 0.85, 0.40, 0.92),
)
SCENE_TRIANGLES: Tuple[Tuple[int, int, int], ...] = ((0, 1, 2), (3, 4, 5))
SCENE_ATTRIBUTES: Tuple[Tuple[float, float, float], ...] = (
    (0.95, 0.15, 0.10),
    (0.10, 0.90, 0.20),
    (0.15, 0.20, 0.95),
    (0.90, 0.85, 0.15),
    (0.25, 0.30, 0.95),
    (0.15, 0.85, 0.90),
)


def _top_edge(x0, y0, x1, y1):
    """Half-open fill rule helper: an edge is a top edge for the given order."""
    dx = x1 - x0
    dy = y1 - y0
    return (dy > 0.0) | ((dy == 0.0) & (dx < 0.0))


@torch.no_grad()
def _screen_tris(pos, tri, height: int, width: int) -> Dict[str, Any]:
    """Project clip-space vertices into the packed screen-space parameters."""
    va = pos[tri[:, 0]]
    vb = pos[tri[:, 1]]
    vc = pos[tri[:, 2]]
    qa = 1.0 / va[:, 3]
    qb = 1.0 / vb[:, 3]
    qc = 1.0 / vc[:, 3]
    ax = (va[:, 0] * qa + 1.0) * (width * 0.5)
    ay = (va[:, 1] * qa + 1.0) * (height * 0.5)
    bx = (vb[:, 0] * qb + 1.0) * (width * 0.5)
    by = (vb[:, 1] * qb + 1.0) * (height * 0.5)
    cx = (vc[:, 0] * qc + 1.0) * (width * 0.5)
    cy = (vc[:, 1] * qc + 1.0) * (height * 0.5)
    area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    valid = area.abs() > 1e-12
    safe = torch.where(valid, area, torch.ones_like(area))
    return {
        "ax": ax, "ay": ay, "bx": bx, "by": by, "cx": cx, "cy": cy,
        "inv_area": torch.where(valid, 1.0 / safe, torch.zeros_like(area)),
        "qa": qa, "qb": qb, "qc": qc,
        "za": va[:, 2] * qa, "zb": vb[:, 2] * qb, "zc": vc[:, 2] * qc,
        "top0": _top_edge(bx, by, cx, cy),
        "top1": _top_edge(cx, cy, ax, ay),
        "top2": _top_edge(ax, ay, bx, by),
    }


def _pixel_grid(height: int, width: int):
    ys = torch.arange(height, dtype=torch.float64) + 0.5
    xs = torch.arange(width, dtype=torch.float64) + 0.5
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return gx.reshape(-1), gy.reshape(-1)


@torch.no_grad()
def _reference_rasterize(pos, tri, height: int, width: int):
    """Float64 CPU reference of the rasterize forward pass."""
    n = height * width
    tr = _screen_tris(pos, tri, height, width)
    gx, gy = _pixel_grid(height, width)
    best_z = torch.full((n,), 2.0, dtype=torch.float64)
    best_u = torch.zeros(n, dtype=torch.float64)
    best_v = torch.zeros(n, dtype=torch.float64)
    best_id = torch.zeros(n, dtype=torch.float64)
    for t in range(tri.shape[0]):
        inv = tr["inv_area"][t]
        if float(inv) == 0.0:
            continue
        ax, ay = tr["ax"][t], tr["ay"][t]
        bx, by = tr["bx"][t], tr["by"][t]
        cx, cy = tr["cx"][t], tr["cy"][t]
        e0 = (cx - bx) * (gy - by) - (cy - by) * (gx - bx)
        e1 = (ax - cx) * (gy - cy) - (ay - cy) * (gx - cx)
        e2 = (bx - ax) * (gy - ay) - (by - ay) * (gx - ax)
        inside = (
            ((e0 > 0.0) | ((e0 == 0.0) & bool(tr["top0"][t])))
            & ((e1 > 0.0) | ((e1 == 0.0) & bool(tr["top1"][t])))
            & ((e2 > 0.0) | ((e2 == 0.0) & bool(tr["top2"][t])))
        )
        b0 = e0 * inv
        b1 = e1 * inv
        b2 = e2 * inv
        zz = b0 * tr["za"][t] + b1 * tr["zb"][t] + b2 * tr["zc"][t]
        take = (
            inside
            & (zz >= -1.0 - _DEPTH_EPS)
            & (zz <= 1.0 + _DEPTH_EPS)
            & (zz < best_z)
        )
        w0 = b0 * tr["qa"][t]
        w1 = b1 * tr["qb"][t]
        w2 = b2 * tr["qc"][t]
        wsum = w0 + w1 + w2
        best_z = torch.where(take, zz, best_z)
        best_u = torch.where(take, w0 / wsum, best_u)
        best_v = torch.where(take, w1 / wsum, best_v)
        best_id = torch.where(take, torch.full_like(best_id, float(t + 1)), best_id)
    best_z = torch.where(best_id == 0.0, torch.zeros_like(best_z), best_z)
    return torch.stack([best_u, best_v, best_z, best_id])


@torch.no_grad()
def _reference_interpolate(rast, tri, attr, num_tris: int):
    """Float64 CPU reference of the interpolate forward pass."""
    u = rast[0]
    v = rast[1]
    tid = torch.round(rast[3]).to(torch.int64)
    w2 = 1.0 - u - v
    tri_attr = torch.stack([attr[tri[:, 0]], attr[tri[:, 1]], attr[tri[:, 2]]], dim=1)
    covered = (tid >= 1) & (tid <= num_tris)
    idx = torch.clamp(tid - 1, min=0, max=max(num_tris - 1, 0))
    sel = tri_attr[idx]
    img = (
        u.unsqueeze(1) * sel[:, 0, :]
        + v.unsqueeze(1) * sel[:, 1, :]
        + w2.unsqueeze(1) * sel[:, 2, :]
    ).transpose(0, 1)
    return torch.where(covered.unsqueeze(0), img, torch.zeros_like(img))


@torch.no_grad()
def _reference_backward(pos, tri, attr, rast, d_img, height: int, width: int):
    """Analytic float64 gradient of ``<d_img, interpolate(rasterize(pos))>``."""
    num = tri.shape[0]
    tr = _screen_tris(pos, tri, height, width)
    gx, gy = _pixel_grid(height, width)
    u = rast[0]
    v = rast[1]
    tid = torch.round(rast[3]).to(torch.int64)
    covered = (tid >= 1) & (tid <= num)
    idx = torch.clamp(tid - 1, min=0, max=max(num - 1, 0))
    a = attr[tri[:, 0]][idx].transpose(0, 1)
    b = attr[tri[:, 1]][idx].transpose(0, 1)
    c = attr[tri[:, 2]][idx].transpose(0, 1)
    du = torch.where(covered, (d_img * (a - c)).sum(0), torch.zeros_like(u))
    dv = torch.where(covered, (d_img * (b - c)).sum(0), torch.zeros_like(v))

    d_tri_attr = torch.zeros((num, 3, 3), dtype=torch.float64)
    d_screen = torch.zeros((num, 9), dtype=torch.float64)
    w2 = 1.0 - u - v
    for t in range(num):
        mask = tid == (t + 1)
        d_tri_attr[t, 0, :] = (d_img * (u * mask)).sum(1)
        d_tri_attr[t, 1, :] = (d_img * (v * mask)).sum(1)
        d_tri_attr[t, 2, :] = (d_img * (w2 * mask)).sum(1)
        inv = tr["inv_area"][t]
        if float(inv) == 0.0 or not bool(mask.any()):
            continue
        ax, ay = float(tr["ax"][t]), float(tr["ay"][t])
        bx, by = float(tr["bx"][t]), float(tr["by"][t])
        cx, cy = float(tr["cx"][t]), float(tr["cy"][t])
        qa, qb, qc = float(tr["qa"][t]), float(tr["qb"][t]), float(tr["qc"][t])
        gxs = gx[mask]
        gys = gy[mask]
        b0 = ((cx - bx) * (gys - by) - (cy - by) * (gxs - bx)) * inv
        b1 = ((ax - cx) * (gys - cy) - (ay - cy) * (gxs - cx)) * inv
        b2 = ((bx - ax) * (gys - ay) - (by - ay) * (gxs - ax)) * inv
        wsum = b0 * qa + b1 * qb + b2 * qc
        mdu = du[mask]
        mdv = dv[mask]
        dw2 = -(u[mask] * mdu + v[mask] * mdv) / wsum
        dw0 = mdu / wsum + dw2
        dw1 = mdv / wsum + dw2
        db0 = dw0 * qa
        db1 = dw1 * qb
        db2 = dw2 * qc
        dot = b0 * db0 + b1 * db1 + b2 * db2
        de0 = (db0 - dot) * inv
        de1 = (db1 - dot) * inv
        de2 = (db2 - dot) * inv
        d_screen[t, 0] = (de1 * (gys - cy) + de2 * (by - gys)).sum()
        d_screen[t, 1] = (de1 * (cx - gxs) + de2 * (gxs - bx)).sum()
        d_screen[t, 2] = (de2 * (gys - ay) + de0 * (cy - gys)).sum()
        d_screen[t, 3] = (de2 * (ax - gxs) + de0 * (gxs - cx)).sum()
        d_screen[t, 4] = (de0 * (gys - by) + de1 * (ay - gys)).sum()
        d_screen[t, 5] = (de0 * (bx - gxs) + de1 * (gxs - ax)).sum()
        d_screen[t, 6] = (dw0 * b0).sum()
        d_screen[t, 7] = (dw1 * b1).sum()
        d_screen[t, 8] = (dw2 * b2).sum()

    g_attr = torch.zeros_like(attr)
    for k in range(3):
        g_attr.index_add_(0, tri[:, k], d_tri_attr[:, k, :])

    g_pos = torch.zeros_like(pos)
    for t in range(num):
        for k in range(3):
            vi = int(tri[t, k])
            vx = float(pos[vi, 0])
            vy = float(pos[vi, 1])
            vw = float(pos[vi, 3])
            inv_w = 1.0 / vw
            inv_w2 = inv_w * inv_w
            gsx = float(d_screen[t, 2 * k + 0])
            gsy = float(d_screen[t, 2 * k + 1])
            gq = float(d_screen[t, 6 + k])
            g_pos[vi, 0] += gsx * (width * 0.5) * inv_w
            g_pos[vi, 1] += gsy * (height * 0.5) * inv_w
            g_pos[vi, 3] += (
                -gsx * (width * 0.5 * vx) * inv_w2
                - gsy * (height * 0.5 * vy) * inv_w2
                - gq * inv_w2
            )
    return g_pos, g_attr


@torch.no_grad()
def _reference_loss(pos, tri, attr, grad_out, height: int, width: int) -> float:
    rast = _reference_rasterize(pos, tri, height, width)
    img = _reference_interpolate(rast, tri, attr, tri.shape[0])
    return float((grad_out * img).sum())


@torch.no_grad()
def _finite_difference(pos, tri, attr, grad_out, height: int, width: int, eps: float):
    """Central differences of the reference loss with respect to x, y and w."""
    base = pos.clone()
    grad = torch.zeros_like(pos)
    for vi in range(pos.shape[0]):
        for comp in (0, 1, 3):
            plus = base.clone()
            plus[vi, comp] += eps
            minus = base.clone()
            minus[vi, comp] -= eps
            grad[vi, comp] = (
                _reference_loss(plus, tri, attr, grad_out, height, width)
                - _reference_loss(minus, tri, attr, grad_out, height, width)
            ) / (2.0 * eps)
    return grad


@torch.no_grad()
def _coverage_is_invariant(pos, tri, height: int, width: int, eps: float) -> bool:
    """True when every finite-difference step leaves the pixel coverage intact."""
    base = _reference_rasterize(pos, tri, height, width)[3]
    for vi in range(pos.shape[0]):
        for comp in (0, 1, 3):
            for sign in (1.0, -1.0):
                moved = pos.clone()
                moved[vi, comp] += sign * eps
                if not torch.equal(_reference_rasterize(moved, tri, height, width)[3], base):
                    return False
    return True


@torch.no_grad()
def _min_edge_margin(pos, tri, height: int, width: int) -> float:
    """Smallest absolute edge function over every pixel and triangle."""
    tr = _screen_tris(pos, tri, height, width)
    gx, gy = _pixel_grid(height, width)
    smallest = None
    for t in range(tri.shape[0]):
        ax, ay = tr["ax"][t], tr["ay"][t]
        bx, by = tr["bx"][t], tr["by"][t]
        cx, cy = tr["cx"][t], tr["cy"][t]
        e0 = (cx - bx) * (gy - by) - (cy - by) * (gx - bx)
        e1 = (ax - cx) * (gy - cy) - (ay - cy) * (gx - cx)
        e2 = (bx - ax) * (gy - ay) - (by - ay) * (gx - ax)
        value = float(torch.minimum(torch.minimum(e0.abs().min(), e1.abs().min()), e2.abs().min()))
        smallest = value if smallest is None else min(smallest, value)
    return 0.0 if smallest is None else smallest


def _min_abs_gradient(gradient) -> float:
    """Smallest non-zero gradient magnitude; a conditioning indicator."""
    magnitude = gradient.abs()
    non_zero = magnitude[magnitude > 0.0]
    return float(non_zero.min()) if non_zero.numel() else 0.0


def _max_abs(actual, reference) -> float:
    return float((actual - reference).abs().max())


def _non_finite_names(**tensors) -> List[str]:
    """Names of tensors that contain NaN or Inf; empty when every value is finite."""
    return [name for name, tensor in tensors.items() if not bool(torch.isfinite(tensor).all())]


def _backward_metrics(actual, reference) -> Dict[str, Any]:
    diff = (actual - reference).abs()
    magnitude = reference.abs()
    near = magnitude <= NEAR_ZERO
    limit = torch.where(
        near,
        torch.full_like(diff, BACKWARD_ABS_TOLERANCE),
        magnitude * BACKWARD_REL_TOLERANCE,
    )
    safe = torch.where(near, torch.ones_like(magnitude), magnitude)
    rel = torch.where(near, torch.zeros_like(diff), diff / safe)
    near_err = torch.where(near, diff, torch.zeros_like(diff))
    return {
        "ok": bool((diff <= limit).all()),
        "max_abs_err": float(diff.max()),
        "max_rel_err": float(rel.max()),
        "max_abs_err_near_zero": float(near_err.max()) if bool(near.any()) else 0.0,
    }


def _default_device() -> torch.device:
    npu = getattr(torch, "npu", None)
    if npu is not None:
        try:
            if bool(npu.is_available()):
                return torch.device("npu", int(npu.current_device()))
        except Exception:  # noqa: BLE001 - fall through to the CPU device
            pass
    return torch.device("cpu")


def self_test(
    *,
    device: Optional[Any] = None,
    block_dim: int = BLOCK_DIM,
    seed: int = DEFAULT_SEED,
    check_finite_difference: bool = True,
) -> Dict[str, Any]:
    """Run a small deterministic forward and backward check of the native kernels.

    The scene, the vertex attributes and the upstream gradient are fixed, so the
    result is reproducible for a given ``seed`` and ``block_dim``.

    Args:
        device: Device to run the native operators on. Defaults to the current
            NPU device when ``torch.npu`` reports one, otherwise to ``cpu``.
        block_dim: Ascend C block dimension, valid range 1 to 32.
        seed: Seed of the CPU generator that produces the upstream gradient.
        check_finite_difference: Also compare the native gradient against
            central finite differences of the reference loss.

    Returns:
        A JSON serialisable report. ``ok`` is ``True`` only when every enabled
        comparison passed. A numerical failure is reported, not raised, so that
        ``ascend-diffrast doctor`` can map it to its own exit code. The report
        carries ``min_abs_gradient``, ``min_edge_margin`` and
        ``coverage_invariant`` so that a marginal result can be told apart from a
        real defect.

    Raises:
        NativeExtensionUnavailable: The compiled extension is not available.
        ValueError: An argument is outside its supported range.
    """
    from . import NATIVE_EXTENSION_AVAILABLE, interpolate, rasterize
    from ._native import NativeExtensionUnavailable

    # Argument validation comes first: a caller mistake must be reported the
    # same way whether or not the native extension happens to be installed.
    if not isinstance(block_dim, int) or isinstance(block_dim, bool) or not 1 <= block_dim <= 32:
        raise ValueError(f"block_dim must be an integer in [1, 32], got {block_dim!r}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if not NATIVE_EXTENSION_AVAILABLE:
        raise NativeExtensionUnavailable(
            "ascend_diffrast.self_test() requires the compiled native extension "
            "_ascend_diffrast_c; run `ascend-diffrast doctor` to diagnose the installation."
        )

    height, width = RESOLUTION
    target_device = torch.device(device) if device is not None else _default_device()

    # The reference is evaluated on exactly the values the kernels receive: the
    # public API takes float32 tensors, so rounding the reference inputs to
    # float32 first keeps the comparison about the kernels and not about the
    # caller's input representation.
    pos_ref = torch.tensor(SCENE_POSITIONS, dtype=torch.float32).to(torch.float64)
    tri_ref = torch.tensor(SCENE_TRIANGLES, dtype=torch.int64)
    attr_ref = torch.tensor(SCENE_ATTRIBUTES, dtype=torch.float32).to(torch.float64)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    noise = torch.rand((3, height * width), generator=generator, dtype=torch.float32)
    grad_out_ref = (
        torch.tensor(GRADIENT_BASE, dtype=torch.float32).unsqueeze(1)
        + GRADIENT_NOISE * noise
    ).to(torch.float64)

    with torch.no_grad():
        rast_ref = _reference_rasterize(pos_ref, tri_ref, height, width)
        img_ref = _reference_interpolate(rast_ref, tri_ref, attr_ref, tri_ref.shape[0])
        g_pos_ref, g_attr_ref = _reference_backward(
            pos_ref, tri_ref, attr_ref, rast_ref, grad_out_ref, height, width
        )

    report: Dict[str, Any] = {
        "ok": False,
        "device": str(target_device),
        "resolution": [height, width],
        "block_dim": int(block_dim),
        "seed": int(seed),
        "num_triangles": int(tri_ref.shape[0]),
        "covered_pixels": int((rast_ref[3] > 0.5).sum()),
        "min_edge_margin": _min_edge_margin(pos_ref, tri_ref, height, width),
        "min_abs_gradient": _min_abs_gradient(g_pos_ref),
        "tolerances": {
            "forward": FORWARD_TOLERANCE,
            "backward_relative": BACKWARD_REL_TOLERANCE,
            "backward_absolute_near_zero": BACKWARD_ABS_TOLERANCE,
            "near_zero_threshold": NEAR_ZERO,
        },
        "forward": {},
        "backward": {},
        "finite_difference": {"enabled": bool(check_finite_difference)},
        "failures": [],
    }
    failures: List[str] = report["failures"]

    try:
        pos = pos_ref.to(device=target_device, dtype=torch.float32).detach().requires_grad_(True)
        attr = attr_ref.to(device=target_device, dtype=torch.float32).detach().requires_grad_(True)
        tri = tri_ref.to(device=target_device)
        grad_out = grad_out_ref.to(device=target_device, dtype=torch.float32)
        rast = rasterize(pos, tri, RESOLUTION, block_dim, True)
        if tuple(rast.shape) != (4, height * width):
            failures.append(
                f"rasterize returned shape {tuple(rast.shape)}, expected (4, {height * width})"
            )
            report["ok"] = False
            return report
        img = interpolate(attr, rast, tri, RESOLUTION, block_dim)
        img.backward(grad_out)
        rast_native = rast.detach().to(device="cpu", dtype=torch.float64)
        img_native = img.detach().to(device="cpu", dtype=torch.float64)
        g_pos_native = pos.grad.detach().to(device="cpu", dtype=torch.float64)
        g_attr_native = attr.grad.detach().to(device="cpu", dtype=torch.float64)
    except Exception as exc:  # noqa: BLE001 - reported, never swallowed silently
        report["error"] = f"{type(exc).__name__}: {exc}"
        failures.append("the native operators raised an exception")
        return report

    if tuple(rast_native.shape) != (4, height * width):
        failures.append(f"rasterize returned shape {tuple(rast_native.shape)}, expected (4, {height * width})")
    if tuple(img_native.shape) != (3, height * width):
        failures.append(f"interpolate returned shape {tuple(img_native.shape)}, expected (3, {height * width})")
    if failures:
        # Every metric below compares tensors element by element, so a wrong
        # shape would raise instead of being reported. A shape mismatch is a
        # defect of the native operators and is returned as a failing report.
        report["ok"] = False
        return report

    non_finite = _non_finite_names(
        rast=rast_native,
        img=img_native,
        pos_grad=g_pos_native,
        attr_grad=g_attr_native,
    )
    if non_finite:
        # NaN compares false against every tolerance, so a silent pass is
        # unlikely, but the metrics themselves would become non-finite and the
        # JSON report would stop being valid JSON. Report the defect instead.
        failures.append(
            "native operators produced non-finite values in " + ", ".join(non_finite)
        )
        report["non_finite"] = non_finite
        report["ok"] = False
        return report

    rast_err = _max_abs(rast_native, rast_ref)
    img_err = _max_abs(img_native, img_ref)
    report["forward"] = {
        "ok": rast_err <= FORWARD_TOLERANCE and img_err <= FORWARD_TOLERANCE,
        "rasterize_max_abs_err": rast_err,
        "interpolate_max_abs_err": img_err,
    }
    if rast_err > FORWARD_TOLERANCE:
        failures.append(f"rasterize forward error {rast_err:.3e} exceeds {FORWARD_TOLERANCE:.1e}")
    if img_err > FORWARD_TOLERANCE:
        failures.append(f"interpolate forward error {img_err:.3e} exceeds {FORWARD_TOLERANCE:.1e}")

    pos_metrics = _backward_metrics(g_pos_native, g_pos_ref)
    attr_metrics = _backward_metrics(g_attr_native, g_attr_ref)
    report["backward"] = {
        "ok": pos_metrics["ok"] and attr_metrics["ok"],
        "pos": pos_metrics,
        "attr": attr_metrics,
    }
    if not pos_metrics["ok"]:
        failures.append("rasterize backward gradient disagrees with the reference")
    if not attr_metrics["ok"]:
        failures.append("interpolate backward gradient disagrees with the reference")

    # The coverage invariance is a property of the scene, not of the finite
    # difference check, so it is always measured and reported. It only decides
    # the outcome when the finite difference is enabled, because only then the
    # invariance is a validity condition of the comparison.
    coverage_invariant = _coverage_is_invariant(pos_ref, tri_ref, height, width, FINITE_DIFFERENCE_EPS)
    report["coverage_invariant"] = bool(coverage_invariant)

    if check_finite_difference:
        fd: Dict[str, Any] = {"enabled": True, "eps": FINITE_DIFFERENCE_EPS}
        if not coverage_invariant:
            fd["ok"] = False
            fd["reason"] = "the finite-difference step changes pixel coverage"
            failures.append("the finite-difference check is not admissible for this scene")
        else:
            g_pos_fd = _finite_difference(
                pos_ref, tri_ref, attr_ref, grad_out_ref, height, width, FINITE_DIFFERENCE_EPS
            )
            native_vs_fd = _backward_metrics(g_pos_native, g_pos_fd)
            reference_vs_fd = _backward_metrics(g_pos_ref, g_pos_fd)
            fd["native"] = native_vs_fd
            fd["reference"] = reference_vs_fd
            fd["ok"] = bool(native_vs_fd["ok"])
            if not native_vs_fd["ok"]:
                failures.append("native position gradient disagrees with finite differences")
        report["finite_difference"] = fd

    report["ok"] = not failures
    return report
