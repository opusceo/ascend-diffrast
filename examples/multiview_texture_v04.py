"""Self-contained Multi-View Texture Optimization with ascend_diffrast v0.4.0.

Demonstrates:
  - Multi-view rendering (`4 x 256x256`) flattened to SoA [*, N]
  - `backend="v04"` (Shared Postman + 33x33 Tile-Swizzled + 80 KB UB Mode B)
  - `dr.create_trilinear_plan_cache(..., frozen_geometry=True)` (Temporal Plan Reuse)
  - `dr.hybrid_autopilot` (`NPUGraph` forward+loss+backward with eager Adam)

Usage:
    python examples/multiview_texture_v04.py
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


def _make_view_rays(pos_base: np.ndarray, tri: torch.Tensor, uv_attr: torch.Tensor, h: int, w: int, yaw: float):
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array(
        [
            [c, 0.0, s, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-s, 0.0, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    pos_v = pos_base @ rot.T
    pos_v[:, 2] = pos_v[:, 2] * 0.25 + 0.1
    pos_v[:, 3] = 1.6 + pos_v[:, 2] * 0.5
    pos_t = torch.tensor(pos_v, device=tri.device, dtype=torch.float32)
    rast = dr.rasterize(pos_t, tri, (h, w))
    uv_soa = dr.interpolate(uv_attr, rast, tri, (h, w))[:2].contiguous()
    return rast, uv_soa


def main():
    dev = torch.device("npu:0")
    H = W = 256
    VIEWS = 4
    TEX = 256
    STEPS = 120
    N = H * W * VIEWS

    pos_np = np.array(
        [
            [-0.75, -0.75, -0.2, 1.0],
            [0.75, -0.75, 0.2, 1.0],
            [0.75, 0.75, 0.2, 1.0],
            [-0.75, 0.75, -0.2, 1.0],
        ],
        dtype=np.float32,
    )
    tri = torch.tensor([[0, 1, 2], [0, 2, 3]], device=dev, dtype=torch.int32)
    uv_attr = torch.tensor(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0]],
        device=dev,
        dtype=torch.float32,
    )

    rasts, uvs = [], []
    for v_idx in range(VIEWS):
        yaw = -0.45 + 0.30 * v_idx
        r_v, uv_v = _make_view_rays(pos_np, tri, uv_attr, H, W, yaw)
        rasts.append(r_v)
        uvs.append(uv_v)

    rast_all = torch.cat(rasts, dim=1).contiguous()
    uv_all = torch.cat(uvs, dim=1).contiguous()
    mask = rast_all[3] > 0.5
    mask_f = mask.to(torch.float32)
    denom = mask_f.sum().clamp_min(1.0) * 3.0
    lod = torch.full((N,), 0.65, device=dev, dtype=torch.float32)

    # Procedural synthetic RGB target (rings + checkerboard, zero external assets)
    yy, xx = np.indices((TEX, TEX))
    rad = np.sqrt(((xx - TEX * 0.5) / TEX) ** 2 + ((yy - TEX * 0.5) / TEX) ** 2)
    rings = 0.5 + 0.5 * np.sin(rad * 42.0)
    check = ((xx // 16 + yy // 16) % 2).astype(np.float32)
    gt_np = np.stack([0.15 + 0.75 * check, 0.20 + 0.65 * rings, 0.85 - 0.55 * check], axis=0).astype(np.float32)
    gt_tex = torch.tensor(gt_np, device=dev, dtype=torch.float32).contiguous()

    dr.set_trilinear_backend("v04")
    plan_cache = dr.create_trilinear_plan_cache(
        (TEX, TEX), N, dev, boundary_mode="wrap", frozen_geometry=True
    )

    with torch.no_grad():
        target = dr.trilinear_texture(
            gt_tex, uv_all, rast_all, lod=lod, boundary_mode="wrap",
            backend="v04", plan_cache=plan_cache, frozen_geometry=True,
        )

    logits = torch.zeros((3, TEX, TEX), device=dev, dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=0.12)

    def loss_fn():
        tex = torch.sigmoid(logits)
        pred = dr.trilinear_texture(
            tex, uv_all, rast_all, lod=lod, boundary_mode="wrap",
            backend="v04", plan_cache=plan_cache, frozen_geometry=True,
        )
        diff = (pred - target) * mask_f
        return (diff * diff).sum() / denom

    step = dr.hybrid_autopilot(loss_fn, optimizer, warmup=3, plan_cache=plan_cache)

    torch.npu.synchronize()
    t0 = time.perf_counter()
    try:
        for _ in range(STEPS):
            loss = step()
        torch.npu.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        step.release()

    with torch.no_grad():
        pred = dr.trilinear_texture(
            torch.sigmoid(logits), uv_all, rast_all, lod=lod, boundary_mode="wrap",
            backend="v04", plan_cache=plan_cache, frozen_geometry=True,
        )
        mse = float(((pred[:, mask] - target[:, mask]) ** 2).mean().item())
        psnr = -10.0 * math.log10(max(mse, 1e-12))

    # Save 2x2 grid preview of the 4 optimized views
    tiles = []
    for v_idx in range(VIEWS):
        s = v_idx * H * W
        e = s + H * W
        rgb = pred[:, s:e].detach().cpu().numpy().T.clip(0.0, 1.0)
        m_v = mask[s:e].cpu().numpy()
        rgb[~m_v] = [0.06, 0.09, 0.13]
        tiles.append(np.round(rgb * 255).astype(np.uint8).reshape(H, W, 3))
    grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
    out_path = Path("multiview_v04_output.png")
    Image.fromarray(grid).save(out_path)

    print(
        f"ascend_diffrast {dr.__version__} (v04 + frozen_geometry) | {VIEWS}x{H}x{W} | "
        f"{STEPS} steps in {elapsed_ms:.1f} ms ({elapsed_ms / STEPS:.3f} ms/step) | "
        f"loss={loss.item():.6f} | PSNR={psnr:.2f} dB | saved {out_path}"
    )


if __name__ == "__main__":
    main()
