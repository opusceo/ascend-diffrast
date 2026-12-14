"""Minimal 2-minute Quickstart for ascend_diffrast v0.3.0 on Ascend NPU.

Demonstrates the public v0.3.0 API:
  - dr.rasterize + dr.interpolate
  - dr.trilinear_texture (area-weighted mipmap pyramid + trilinear filtering)
  - dr.hybrid_autopilot (NPUGraph forward+loss+backward with eager Adam)

Usage:
    python examples/quickstart_v03.py
"""
from pathlib import Path
import math
import time
import numpy as np
from PIL import Image
import torch
import torch_npu  # noqa: F401
import ascend_diffrast as dr


def main():
    dev = torch.device("npu:0")
    H = W = 256
    TEX = 256
    STEPS = 100

    # Oblique perspective quad (2 triangles) in clip space [V, 4]
    pos_np = np.array(
        [
            [-0.45 * 2.2, -0.78 * 2.2, 0.4 * 2.2, 2.2],
            [0.45 * 2.2, -0.78 * 2.2, 0.4 * 2.2, 2.2],
            [0.95, 0.82, -0.4, 1.0],
            [-0.95, 0.82, -0.4, 1.0],
        ],
        dtype=np.float32,
    )
    tri_np = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    uv_np = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 3.0, 0.0], [0.0, 3.0, 0.0]], dtype=np.float32)

    pos = torch.tensor(pos_np, device=dev)
    tri = torch.tensor(tri_np, device=dev)
    uv_attr = torch.tensor(uv_np, device=dev)

    # Rasterize once and interpolate UVs (SoA [2, H*W])
    rast = dr.rasterize(pos, tri, (H, W))
    uv_soa = dr.interpolate(uv_attr, rast, tri, (H, W))[:2].contiguous()
    tri_id = rast[3].to(torch.int32).contiguous()
    mask = tri_id > 0
    lod = torch.full((H * W,), 0.75, device=dev, dtype=torch.float32)

    # Synthetic ground-truth checkerboard target rendered with trilinear mipmaps
    yy, xx = np.indices((TEX, TEX))
    check = ((xx // 16 + yy // 16) % 2)[..., None]
    gt_np = np.where(check, [0.95, 0.78, 0.35], [0.10, 0.28, 0.38]).astype(np.float32)
    gt_tex = torch.tensor(gt_np.transpose(2, 0, 1), device=dev).contiguous()
    with torch.no_grad():
        target = dr.trilinear_texture(gt_tex, uv_soa, rast, lod=lod, boundary_mode="wrap")

    # Optimize texture from neutral gray (sigmoid(0) = 0.5) using HybridAutopilot
    logits = torch.zeros((3, TEX, TEX), device=dev, dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=0.12)
    mask_f = mask.to(torch.float32)
    denom = mask_f.sum().clamp_min(1.0) * 3.0

    def loss_fn():
        tex = torch.sigmoid(logits)
        pred = dr.trilinear_texture(tex, uv_soa, rast, lod=lod, boundary_mode="wrap")
        diff = (pred - target) * mask_f
        return (diff * diff).sum() / denom

    step = dr.hybrid_autopilot(loss_fn, optimizer, warmup=3)

    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(STEPS):
        loss = step()
    torch.npu.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    with torch.no_grad():
        pred = dr.trilinear_texture(torch.sigmoid(logits), uv_soa, rast, lod=lod, boundary_mode="wrap")
        mse = float(((pred[:, mask] - target[:, mask]) ** 2).mean().item())
        psnr = -10.0 * math.log10(max(mse, 1e-12))

    rgb = pred.detach().cpu().numpy().T.clip(0.0, 1.0)
    rgb[~mask.cpu().numpy()] = [0.08, 0.12, 0.16]
    out_path = Path("quickstart_v03_output.png")
    Image.fromarray(np.round(rgb * 255).astype(np.uint8).reshape(H, W, 3)).save(out_path)

    print(
        f"ascend_diffrast {dr.__version__} | {STEPS} steps in {elapsed_ms:.1f} ms "
        f"({elapsed_ms / STEPS:.3f} ms/step) | final loss={loss.item():.6f} | "
        f"PSNR={psnr:.2f} dB | saved {out_path}"
    )


if __name__ == "__main__":
    main()
