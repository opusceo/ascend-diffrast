"""Self-contained Differentiable Geometry Deformation with SparseAA on Ascend NPU.

Demonstrates:
  - dr.rasterize + dr.interpolate + dr.antialias (SparseAA silhouette gradients)
  - Dynamic geometry optimization (vertex clip-space positions `requires_grad=True`)
  - dr.hybrid_autopilot (`NPUGraph` forward+loss+backward with eager Adam)

Usage:
    python examples/deform_sparse_aa.py
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch_npu  # noqa: F401
import ascend_diffrast as dr


def _make_polygon_mesh(radii: np.ndarray):
    n = len(radii)
    verts = [[0.0, 0.0, 0.0, 1.0]]
    colors = [[1.0, 0.92, 0.45]]
    tris = []
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        r = float(radii[i])
        verts.append([r * math.cos(ang), r * math.sin(ang), 0.0, 1.0])
        colors.append([0.2 + 0.7 * (i / max(n - 1, 1)), 0.45, 0.90 - 0.5 * (i / max(n - 1, 1))])
        tris.append([0, 1 + i, 1 + ((i + 1) % n)])
    return (
        np.array(verts, dtype=np.float32),
        np.array(tris, dtype=np.int32),
        np.array(colors, dtype=np.float32),
    )


def main():
    dev = torch.device("npu:0")
    H = W = 256
    N_VERTS = 16
    STEPS = 120

    # Target: star-shaped 16-gon
    target_radii = np.array([0.78 if i % 2 == 0 else 0.42 for i in range(N_VERTS)], dtype=np.float32)
    init_radii = np.full((N_VERTS,), 0.58, dtype=np.float32)

    pos_gt_np, tri_np, col_np = _make_polygon_mesh(target_radii)
    pos_init_np, _, _ = _make_polygon_mesh(init_radii)

    pos_gt = torch.tensor(pos_gt_np, device=dev, dtype=torch.float32)
    tri = torch.tensor(tri_np, device=dev, dtype=torch.int32)
    v_col = torch.tensor(col_np, device=dev, dtype=torch.float32)

    with torch.no_grad():
        rast_gt = dr.rasterize(pos_gt, tri, (H, W))
        img_gt = dr.interpolate(v_col, rast_gt, tri, (H, W))
        target = dr.antialias(img_gt, rast_gt, pos_gt, tri, (H, W))

    pos_opt = torch.tensor(pos_init_np, device=dev, dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.Adam([pos_opt], lr=0.025)

    def loss_fn():
        rast = dr.rasterize(pos_opt, tri, (H, W))
        img = dr.interpolate(v_col, rast, tri, (H, W))
        aa = dr.antialias(img, rast, pos_opt, tri, (H, W))
        diff = aa - target
        return (diff * diff).mean()

    step = dr.hybrid_autopilot(loss_fn, optimizer, warmup=3)

    torch.npu.synchronize()
    t0 = time.perf_counter()
    first_loss = None
    for idx in range(STEPS):
        loss = step()
        if idx == 0:
            first_loss = float(loss.item())
    torch.npu.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    with torch.no_grad():
        rast_fin = dr.rasterize(pos_opt, tri, (H, W))
        img_fin = dr.interpolate(v_col, rast_fin, tri, (H, W))
        pred_fin = dr.antialias(img_fin, rast_fin, pos_opt, tri, (H, W))
        vert_l2 = float(((pos_opt[:, :2] - pos_gt[:, :2]) ** 2).mean().sqrt().item())

    left = np.round(target.detach().cpu().numpy().T.clip(0.0, 1.0) * 255).astype(np.uint8).reshape(H, W, 3)
    right = np.round(pred_fin.detach().cpu().numpy().T.clip(0.0, 1.0) * 255).astype(np.uint8).reshape(H, W, 3)
    out_path = Path("deform_sparse_aa_output.png")
    Image.fromarray(np.hstack([left, right])).save(out_path)

    print(
        f"ascend_diffrast {dr.__version__} SparseAA deform | {STEPS} steps in {elapsed_ms:.1f} ms "
        f"({elapsed_ms / STEPS:.3f} ms/step) | loss {first_loss:.6f} -> {loss.item():.6f} | "
        f"vertex RMSE={vert_l2:.5f} | saved {out_path}"
    )


if __name__ == "__main__":
    main()
