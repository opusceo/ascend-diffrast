"""End-to-end PyTorch + torch_npu verification & benchmark for ascend_diffrast (Ascend C SIMD)."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

import ascend_diffrast as dr


def _render(pos: torch.Tensor, attr: torch.Tensor, tri: torch.Tensor, res: tuple[int, int]) -> torch.Tensor:
    rast = dr.rasterize(pos, tri, res)
    img = dr.interpolate(attr, rast, tri, res)
    return dr.antialias(img, rast, pos, tri, res)


def _make_octahedron(tx: float, ty: float, scale: float, device: torch.device) -> torch.Tensor:
    pts = [
        (0.0, 0.0, -0.45),
        (0.55, 0.0, 0.0),
        (0.0, 0.55, 0.0),
        (-0.55, 0.0, 0.0),
        (0.0, -0.55, 0.0),
        (0.0, 0.0, 0.45),
    ]
    rows = []
    for px, py, pz in pts:
        x = px * scale + tx
        y = py * scale + ty
        z = pz
        w = 1.0 + 0.25 * z
        rows.append([x * w, y * w, z * w, w])
    return torch.tensor(rows, dtype=torch.float32, device=device)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()

    device = torch.device("npu:0")
    torch.npu.set_device(device)

    # 1) Single-triangle dL/dpos + dL/dattr autograd gradcheck at 64x64
    res = (64, 64)
    tri = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
    tgt_pos = torch.tensor(
        [[-0.58, -0.52, 0.1, 1.0], [0.62, -0.44, 0.2, 1.15], [0.05, 0.64, -0.1, 0.92]],
        dtype=torch.float32,
        device=device,
    )
    init_pos = torch.tensor(
        [[-0.43, -0.37, 0.1, 1.05], [0.47, -0.56, 0.2, 1.08], [-0.08, 0.49, -0.1, 0.96]],
        dtype=torch.float32,
        device=device,
    )
    attr = torch.tensor(
        [[0.95, 0.15, 0.10], [0.10, 0.90, 0.20], [0.15, 0.20, 0.95]],
        dtype=torch.float32,
        device=device,
    )

    with torch.no_grad():
        tgt_img = _render(tgt_pos, attr, tri, res).detach()

    pos_gc = init_pos.clone().requires_grad_(True)
    attr_gc = attr.clone().requires_grad_(True)
    out = _render(pos_gc, attr_gc, tri, res)
    loss = torch.mean((out - tgt_img) ** 2)
    loss.backward()
    torch.npu.synchronize()

    ana_pos_grad = pos_gc.grad.detach().cpu()
    ana_attr_grad = attr_gc.grad.detach().cpu()

    eps = 2e-4
    max_pos_err = 0.0
    with torch.no_grad():
        for vi in range(3):
            for c in (0, 1, 3):  # x, y, w
                p_plus = init_pos.clone()
                p_plus[vi, c] += eps
                lp = torch.mean((_render(p_plus, attr, tri, res) - tgt_img) ** 2).item()
                p_minus = init_pos.clone()
                p_minus[vi, c] -= eps
                lm = torch.mean((_render(p_minus, attr, tri, res) - tgt_img) ** 2).item()
                fd = (lp - lm) / (2.0 * eps)
                max_pos_err = max(max_pos_err, abs(float(ana_pos_grad[vi, c]) - fd))

        max_attr_err = 0.0
        for vi in range(3):
            for c in range(3):
                a_plus = attr.clone()
                a_plus[vi, c] += eps
                lp = torch.mean((_render(init_pos, a_plus, tri, res) - tgt_img) ** 2).item()
                a_minus = attr.clone()
                a_minus[vi, c] -= eps
                lm = torch.mean((_render(init_pos, a_minus, tri, res) - tgt_img) ** 2).item()
                fd = (lp - lm) / (2.0 * eps)
                max_attr_err = max(max_attr_err, abs(float(ana_attr_grad[vi, c]) - fd))

    # 2) 100-step PyTorch Adam opt_pos on NPU (64x64)
    pos_opt = init_pos.clone().requires_grad_(True)
    opt = torch.optim.Adam([pos_opt], lr=0.02)
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.15, total_iters=100)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    init_loss = 0.0
    final_loss = 0.0
    for step in range(100):
        opt.zero_grad(set_to_none=True)
        out = _render(pos_opt, attr, tri, res)
        l = torch.mean((out - tgt_img) ** 2)
        if step == 0:
            init_loss = float(l.item())
        final_loss = float(l.item())
        l.backward()
        opt.step()
        sched.step()
    torch.npu.synchronize()
    opt_pos_ms = (time.perf_counter() - t0) * 1000.0
    with torch.no_grad():
        ndc_opt = pos_opt[:, :2] / pos_opt[:, 3:4]
        ndc_tgt = tgt_pos[:, :2] / tgt_pos[:, 3:4]
        max_ndc_err = float(torch.linalg.norm(ndc_opt - ndc_tgt, dim=-1).max().item())

    # 3) 80-step 3D Octahedron mesh optimization on NPU (8 tris, 128x128)
    mres = (128, 128)
    oct_tri = torch.tensor(
        [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1], [5, 2, 1], [5, 3, 2], [5, 4, 3], [5, 1, 4]],
        dtype=torch.int32,
        device=device,
    )
    oct_attr = torch.tensor(
        [
            [0.95, 0.20, 0.20],
            [0.20, 0.90, 0.25],
            [0.25, 0.30, 0.95],
            [0.90, 0.85, 0.15],
            [0.15, 0.85, 0.90],
            [0.40, 0.40, 0.40],
        ],
        dtype=torch.float32,
        device=device,
    )
    oct_tgt_pos = _make_octahedron(0.08, -0.06, 1.05, device)
    oct_cur_pos = _make_octahedron(-0.07, 0.08, 0.88, device).requires_grad_(True)
    with torch.no_grad():
        oct_tgt_img = _render(oct_tgt_pos, oct_attr, oct_tri, mres).detach()
    oct_opt = torch.optim.Adam([oct_cur_pos], lr=0.02)
    oct_sched = torch.optim.lr_scheduler.LinearLR(oct_opt, start_factor=1.0, end_factor=0.20, total_iters=80)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    oct_init_loss = 0.0
    oct_final_loss = 0.0
    for step in range(80):
        oct_opt.zero_grad(set_to_none=True)
        out = _render(oct_cur_pos, oct_attr, oct_tri, mres)
        l = torch.mean((out - oct_tgt_img) ** 2)
        if step == 0:
            oct_init_loss = float(l.item())
        oct_final_loss = float(l.item())
        l.backward()
        oct_opt.step()
        oct_sched.step()
    torch.npu.synchronize()
    oct_ms = (time.perf_counter() - t0) * 1000.0

    # 4) Latency benchmark of Python + Ascend C extension (fwd + bwd)
    bench = []
    for r in (16, 32, 64, 128, 256, 512):
        bres = (r, r)
        p_b = init_pos.clone().requires_grad_(True)
        a_b = attr.clone().requires_grad_(True)
        with torch.no_grad():
            t_b = _render(tgt_pos, attr, tri, bres).detach()
        for _ in range(3):
            out = _render(p_b, a_b, tri, bres)
            torch.mean((out - t_b) ** 2).backward()
            p_b.grad = None
            a_b.grad = None
        torch.npu.synchronize()
        fwd_times, bwd_times = [], []
        for _ in range(15):
            t0 = time.perf_counter()
            out = _render(p_b, a_b, tri, bres)
            torch.npu.synchronize()
            t1 = time.perf_counter()
            torch.mean((out - t_b) ** 2).backward()
            torch.npu.synchronize()
            t2 = time.perf_counter()
            p_b.grad = None
            a_b.grad = None
            fwd_times.append((t1 - t0) * 1000.0)
            bwd_times.append((t2 - t1) * 1000.0)
        bench.append(
            {
                "resolution": r,
                "py_ext_fwd_median_ms": statistics.median(fwd_times),
                "py_ext_bwd_median_ms": statistics.median(bwd_times),
            }
        )

    ok = (
        max_pos_err < 5e-3
        and max_attr_err < 5e-3
        and final_loss < init_loss * 0.03
        and max_ndc_err < 0.02
        and oct_final_loss < oct_init_loss * 0.03
    )
    report = {
        "torch_version": torch.__version__,
        "torch_npu_version": getattr(torch_npu, "__version__", "unknown"),
        "cxx11_abi": int(torch._C._GLIBCXX_USE_CXX11_ABI),
        "gradcheck_64": {
            "dpos_max_err": max_pos_err,
            "dattr_max_err": max_attr_err,
            "status": "PASS" if (max_pos_err < 5e-3 and max_attr_err < 5e-3) else "FAIL",
        },
        "opt_pos_64": {
            "initial_loss": init_loss,
            "final_loss": final_loss,
            "max_ndc_vertex_err": max_ndc_err,
            "total_100_steps_ms": opt_pos_ms,
            "avg_step_ms": opt_pos_ms / 100.0,
        },
        "opt_mesh_128": {
            "num_tris": 8,
            "initial_loss": oct_init_loss,
            "final_loss": oct_final_loss,
            "total_80_steps_ms": oct_ms,
            "avg_step_ms": oct_ms / 80.0,
        },
        "python_extension_benchmarks": bench,
        "status": "PASS" if ok else "FAIL",
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
