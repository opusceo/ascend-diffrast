"""Synthetic multi-view inverse texturing demo on Ascend 910C (ascend-diffrast v0.2.0).

Procedural checkerboard ground-truth (not a real-world capture). Reconstructs a
64x64 RGB texture on a 3D octahedron mesh from 8 camera views at 128x128 using
differentiable rasterize -> interpolate(UV) -> texture -> antialias + Adam.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Tuple

import torch

try:
    import torch_npu  # noqa: F401
except ImportError as exc:
    raise SystemExit(f"torch_npu required: {exc}")

import ascend_diffrast as dr


def make_gt_texture(Th: int, Tw: int, device: torch.device) -> torch.Tensor:
    """Create a procedural checkerboard + gradient RGB texture [3, Th, Tw]."""
    ys = torch.linspace(0.0, 1.0, Th, device=device)
    xs = torch.linspace(0.0, 1.0, Tw, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    checker = (((gx * 8).floor() + (gy * 8).floor()) % 2 == 0).to(torch.float32)
    r = 0.15 + 0.75 * gx * (0.4 + 0.6 * checker)
    g = 0.15 + 0.75 * gy * (1.0 - 0.5 * checker)
    b = 0.25 + 0.65 * checker
    return torch.stack([r, g, b], dim=0).contiguous()


def make_mesh_and_views(
    num_views: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create a 3D octahedron mesh with per-vertex UVs and B orbit camera MVPs."""
    verts = torch.tensor(
        [
            [0.0, 0.7, 0.0, 1.0],
            [-0.7, 0.0, 0.7, 1.0],
            [0.7, 0.0, 0.7, 1.0],
            [0.0, -0.7, 0.0, 1.0],
            [-0.7, 0.0, -0.7, 1.0],
            [0.7, 0.0, -0.7, 1.0],
        ],
        device=device,
        dtype=torch.float32,
    )
    tri = torch.tensor(
        [
            [0, 1, 2], [3, 2, 1], [0, 2, 5], [3, 5, 2],
            [0, 5, 4], [3, 4, 5], [0, 4, 1], [3, 1, 4],
        ],
        device=device,
        dtype=torch.int32,
    )
    uv_attr = torch.tensor(
        [
            [0.5, 0.1, 0.0],
            [0.1, 0.5, 0.0],
            [0.9, 0.5, 0.0],
            [0.5, 0.9, 0.0],
            [0.2, 0.8, 0.0],
            [0.8, 0.2, 0.0],
        ],
        device=device,
        dtype=torch.float32,
    )

    mvps = []
    for b in range(num_views):
        ang = 2.0 * math.pi * b / num_views
        c, s = math.cos(ang), math.sin(ang)
        rot = torch.tensor(
            [
                [c, 0.0, s, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-s, 0.0, c, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            device=device,
            dtype=torch.float32,
        )
        # Scale down slightly so all views stay well inside [-1, 1] NDC
        scale = torch.diag(torch.tensor([0.75, 0.75, 0.5, 1.0], device=device))
        mvps.append(scale @ rot)
    return verts, tri, uv_attr, torch.stack(mvps, dim=0)


def render_view(
    tex: torch.Tensor,
    pos_clip: torch.Tensor,
    tri: torch.Tensor,
    uv_attr: torch.Tensor,
    H: int,
    W: int,
) -> torch.Tensor:
    rast = dr.rasterize(pos_clip, tri, (H, W))
    uv_img = dr.interpolate(uv_attr, rast, tri, (H, W))
    tex_img = dr.texture(tex, uv_img[:2], rast, boundary_mode="wrap")
    return dr.antialias(tex_img, rast, pos_clip, tri, (H, W))


def main() -> None:
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    H, W, Th, Tw, num_views, steps = 128, 128, 64, 64, 8, 80

    gt_tex = make_gt_texture(Th, Tw, device)
    verts, tri, uv_attr, mvps = make_mesh_and_views(num_views, device)
    pos_views = torch.matmul(verts.unsqueeze(0), mvps.transpose(-1, -2))

    with torch.no_grad():
        targets = [render_view(gt_tex, pos_views[b], tri, uv_attr, H, W).detach() for b in range(num_views)]

    opt_tex = torch.full_like(gt_tex, 0.5, requires_grad=True)
    opt = torch.optim.Adam([opt_tex], lr=0.05)

    torch.npu.synchronize()
    t0 = time.perf_counter()
    loss0 = None
    loss_end = None
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)
        for b in range(num_views):
            pred = render_view(opt_tex, pos_views[b], tri, uv_attr, H, W)
            total_loss = total_loss + torch.mean((pred - targets[b]) ** 2) / num_views
        total_loss.backward()
        opt.step()
        if loss0 is None:
            loss0 = float(total_loss.item())
        loss_end = float(total_loss.item())

    torch.npu.synchronize()
    elapsed_s = time.perf_counter() - t0
    psnr = 10.0 * math.log10(1.0 / max(loss_end, 1e-12))

    result = {
        "views": num_views,
        "resolution": [H, W],
        "tex_resolution": [Th, Tw],
        "steps": steps,
        "initial_loss": loss0,
        "final_loss": loss_end,
        "loss_drop_x": round(loss0 / max(loss_end, 1e-12), 1),
        "psnr_db": round(psnr, 2),
        "elapsed_s": round(elapsed_s, 3),
        "status": "PASS" if loss_end < loss0 / 20.0 else "FAIL",
    }
    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "v02_texturing_demo_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    assert result["status"] == "PASS"


if __name__ == "__main__":
    main()
