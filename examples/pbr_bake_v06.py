"""Multi-View PBR Texture Baking A/B example for ascend-diffrast v0.7.0 on Ascend 910C.

Compares:
  - Baseline (init_mode='gray', param_mode='flat', 60 steps)
  - Modern v0.7.0 (init_mode='adjoint', param_mode='laplacian', pull_push=True, 25 steps)

Supports C=8 PBR_FULL on a user-supplied Robot archive at 2048x2304 or 4096x4608
with held-out novel-view evaluation, or a procedural sphere by default.
"""

import argparse
import io
import math
import os
import time
import zipfile

import numpy as np
import torch

import ascend_diffrast as dr
from ascend_diffrast.baking import (
    CameraBatch,
    MultiViewPBRBaker,
    PBRChannelSpec,
    export_glb,
    export_pbr_maps,
    prepare_multiview_geometry,
)


def _procedural_sphere(subdiv: int = 3):
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ]
    faces = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ]
    verts = np.asarray(verts, dtype=np.float32)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    for _ in range(subdiv):
        mid_cache = {}
        new_verts = list(verts)
        new_faces = []

        def midpoint(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key in mid_cache:
                return mid_cache[key]
            m = (verts[a] + verts[b]) * 0.5
            m /= np.linalg.norm(m)
            idx = len(new_verts)
            new_verts.append(m)
            mid_cache[key] = idx
            return idx

        for f0, f1, f2 in faces:
            a = midpoint(f0, f1)
            b = midpoint(f1, f2)
            c = midpoint(f2, f0)
            new_faces.extend([[f0, a, c], [f1, b, a], [f2, c, b], [a, b, c]])
        verts = np.asarray(new_verts, dtype=np.float32)
        faces = new_faces
    faces = np.asarray(faces, dtype=np.int32)
    v_rgb = 0.5 + 0.5 * verts
    return verts, faces, v_rgb


def _load_mesh(robot_zip: str):
    if robot_zip and os.path.exists(robot_zip):
        with zipfile.ZipFile(robot_zip) as zf:
            data = {}
            for name in zf.namelist():
                if name.endswith(".npy"):
                    key = os.path.splitext(os.path.basename(name))[0]
                    data[key] = np.load(io.BytesIO(zf.read(name)))
            if not data:
                for name in zf.namelist():
                    if name.endswith(".npz"):
                        npz = np.load(io.BytesIO(zf.read(name)))
                        for k in npz.files:
                            data[k] = npz[k]
        pos = data.get("clip_positions", data.get("pos"))
        tri = data.get("triangles", data.get("tri"))
        v_rgb = data.get("vertex_rgb", data.get("v_rgb"))
        # If clip_positions [V, Nv, 4] was stored, extract view-0 proxy world coords when needed.
        if pos.ndim == 3:
            v_pos = pos[0, :, :3].astype(np.float32)
        else:
            v_pos = pos[:, :3].astype(np.float32)
        return v_pos, tri.astype(np.int32), v_rgb.astype(np.float32)
    return _procedural_sphere(subdiv=3)


def _look_at_mvp(eye: np.ndarray, target: np.ndarray, fov_deg: float = 45.0) -> np.ndarray:
    f = target - eye
    f /= np.linalg.norm(f) + 1e-8
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(f, up))) > 0.99:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    s = np.cross(f, up)
    s /= np.linalg.norm(s) + 1e-8
    u = np.cross(s, f)
    view = np.eye(4, dtype=np.float32)
    view[0, :3] = s
    view[1, :3] = u
    view[2, :3] = -f
    view[:3, 3] = -view[:3, :3] @ eye
    t = math.tan(math.radians(fov_deg) * 0.5)
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = 1.0 / t
    proj[1, 1] = 1.0 / t
    proj[2, 2] = -1.002
    proj[2, 3] = -0.2002
    proj[3, 2] = -1.0
    return proj @ view


def _build_cameras(num_views: int, resolution: int, device: torch.device) -> CameraBatch:
    mvps, eyes = [], []
    target = np.zeros(3, dtype=np.float32)
    for i in range(num_views):
        az = 2.0 * math.pi * i / float(num_views)
        el = 0.25 if (i % 2 == 0) else -0.15
        eye = np.array([2.5 * math.cos(az) * math.cos(el), 2.5 * math.sin(el), 2.5 * math.sin(az) * math.cos(el)], dtype=np.float32)
        eyes.append(eye)
        mvps.append(_look_at_mvp(eye, target))
    return CameraBatch(
        mvp=torch.from_numpy(np.stack(mvps, axis=0)).to(device=device, dtype=torch.float32),
        cam_pos=torch.from_numpy(np.stack(eyes, axis=0)).to(device=device, dtype=torch.float32),
        resolution=(resolution, resolution),
    )


def _compute_psnr(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    if not mask.any().item():
        raise ValueError("Empty evaluation mask")
    m = mask.unsqueeze(0).expand_as(pred)
    mse = float(torch.nn.functional.mse_loss(pred[m], target[m]).item())
    if not math.isfinite(mse):
        raise ValueError("Nonfinite MSE")
    return 10.0 * math.log10(1.0 / max(mse, 1e-12))


def _compare_direct(spec, train, novel, target, reference):
    baker = MultiViewPBRBaker(spec, train.atlas_shape, storage_dtype=train.storage_dtype, loss_type="mse")
    mask = novel.rast_soa[3] > 0.5
    for pair, order in enumerate(((False, True), (False, True), (True, False), (False, True))):
        outputs = []
        for direct in order:
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats()
            start = time.perf_counter()
            atlas = baker.adjoint_only(train, target) if direct else baker.bake(train, target, steps=0)[0]
            torch.npu.synchronize()
            ms = (time.perf_counter() - start) * 1000
            peak = torch.npu.max_memory_allocated()
            with torch.no_grad():
                pred = dr.trilinear_texture(atlas, novel.uv_soa, novel.rast_soa, lod=novel.lod,
                                            boundary_mode="wrap", backend=novel.backend)
                psnr = _compute_psnr(pred, reference, mask)
            if atlas.shape != (spec.channels, *train.atlas_shape) or atlas.dtype != target.dtype:
                raise RuntimeError("Unexpected atlas contract")
            print(f"direct_pair={pair} direct={int(direct)} ms={ms:.4f} peak={peak} psnr={psnr:.8f}")
            outputs.append((atlas.cpu(), psnr))
            del pred, atlas
        (a, qa), (b, qb) = outputs
        error = (a - b).abs().max().item()
        print(f"delta={error} psnr_delta={abs(qa - qb)}")
        if not math.isfinite(error):
            raise RuntimeError("Nonfinite atlas")
        del outputs, a, b


def main() -> None:
    parser = argparse.ArgumentParser(description="ascend-diffrast v0.7.0 Multi-View PBR Baker A/B benchmark")
    parser.add_argument("--robot-zip", type=str, default="")
    parser.add_argument("--atlas-h", type=int, default=2048)
    parser.add_argument("--atlas-w", type=int, default=2304)
    parser.add_argument("--res", type=int, default=512)
    parser.add_argument("--views", type=int, default=8)
    parser.add_argument("--baseline-steps", type=int, default=60)
    parser.add_argument("--modern-steps", type=int, default=25)
    parser.add_argument("--export-dir", type=str, default="")
    parser.add_argument("--ablation", action="store_true", help="Compare zero and 25 optimizer updates")
    parser.add_argument("--scene", choices=["robot", "sphere", "ellipsoid"], default="sphere")
    parser.add_argument("--storage", choices=["fp32", "bf16", "fp16"], default="fp32")
    parser.add_argument("--compare-direct", action="store_true")
    args = parser.parse_args()
    if args.compare_direct:
        args.ablation = True
    if args.views < 4:
        parser.error("At least four views required for disjoint evaluation")
    if args.scene == "robot" and not os.path.isfile(args.robot_zip):
        parser.error("--scene robot requires --robot-zip")

    if args.scene == "robot":
        import hashlib
        with open(args.robot_zip, "rb") as stream:
            print("Robot SHA-256", hashlib.file_digest(stream, "sha256").hexdigest())
    import torch_npu  # noqa: F401

    device = torch.device("npu:0")
    spec = PBRChannelSpec.PBR_FULL
    v_pos_np, tri_np, v_rgb_np = _load_mesh(args.robot_zip if args.scene == "robot" else "")
    if args.scene == "ellipsoid":
        v_pos_np *= np.array([1.0, 0.6, 0.75], dtype=np.float32)

    # Simple deterministic planar/spherical UV parameterization per vertex
    v_norm_np = v_pos_np / (np.linalg.norm(v_pos_np, axis=1, keepdims=True) + 1e-8)
    u_v = 0.5 + np.arctan2(v_norm_np[:, 2], v_norm_np[:, 0]) / (2.0 * math.pi)
    v_v = 0.5 - np.arcsin(np.clip(v_norm_np[:, 1], -0.999, 0.999)) / math.pi
    vtx_uv_np = np.stack([u_v, v_v], axis=1).astype(np.float32)

    pos_t = torch.from_numpy(v_pos_np).to(device=device, dtype=torch.float32)
    tri_t = torch.from_numpy(tri_np).to(device=device, dtype=torch.int32)
    uv_t = torch.from_numpy(vtx_uv_np).to(device=device, dtype=torch.float32)
    nrm_t = torch.from_numpy(v_norm_np).to(device=device, dtype=torch.float32)

    all_cams = _build_cameras(args.views, args.res, device)
    train_idx = [i for i in range(args.views) if i % 4 != 3]
    novel_idx = [i for i in range(args.views) if i % 4 == 3] or [args.views - 1]

    train_cams = CameraBatch(all_cams.mvp[train_idx], all_cams.cam_pos[train_idx], all_cams.resolution)
    novel_cams = CameraBatch(all_cams.mvp[novel_idx], all_cams.cam_pos[novel_idx], all_cams.resolution)

    geom_train = prepare_multiview_geometry(
        pos_t, tri_t, uv_t, nrm_t, train_cams, (args.atlas_h, args.atlas_w), spec, boundary_mode="wrap", storage_dtype=args.storage
    )
    geom_novel = prepare_multiview_geometry(
        pos_t, tri_t, uv_t, nrm_t, novel_cams, (args.atlas_h, args.atlas_w), spec, boundary_mode="wrap", storage_dtype=args.storage
    )

    # Build synthetic ground-truth C=8 PBR atlas
    ys = torch.linspace(0.0, 1.0, args.atlas_h, device=device)
    xs = torch.linspace(0.0, 1.0, args.atlas_w, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gt_atlas = torch.stack(
        [
            0.5 + 0.4 * torch.sin(gx * 12.0),
            0.5 + 0.4 * torch.cos(gy * 12.0),
            0.3 + 0.5 * ((gx + gy) * 0.5),
            torch.sin(gx * 6.0) * 0.25,
            torch.cos(gy * 6.0) * 0.25,
            torch.ones_like(gx) * 0.9,
            0.2 + 0.6 * gx,
            0.1 + 0.8 * gy,
        ],
        dim=0,
    ).contiguous()

    with torch.no_grad():
        target_train = dr.trilinear_texture(
            gt_atlas, geom_train.uv_soa, geom_train.rast_soa,
            lod=geom_train.lod, boundary_mode=geom_train.backend and "wrap", backend=geom_train.backend,
        )
        target_novel = dr.trilinear_texture(
            gt_atlas, geom_novel.uv_soa, geom_novel.rast_soa,
            lod=geom_novel.lod, boundary_mode="wrap", backend=geom_novel.backend,
        )
    novel_mask = geom_novel.rast_soa[3] > 0.5

    variants = [
        ("baseline_gray_flat", "gray", "flat", False, args.baseline_steps),
        ("modern_v06_adjoint_laplacian", "adjoint", "laplacian", True, args.modern_steps),
    ]
    if args.ablation:
        variants = [(f"pair_{i // 2}", "adjoint", "laplacian", True, n)
                    for i, n in enumerate((0, 25, 0, 25, 25, 0, 0, 25))]
        print("triangles", len(tri_np), "train", train_idx, "novel", novel_idx)
        if not (geom_train.view_weights.sum().item() > 0):
            raise ValueError("Empty training weights")
    if args.compare_direct:
        _compare_direct(spec, geom_train, geom_novel, target_train, target_novel)
        return
    for label, init_mode, param_mode, pull_push, steps in variants:
        baker = MultiViewPBRBaker(
            spec, (args.atlas_h, args.atlas_w),
            storage_dtype=args.storage, init_mode=init_mode, param_mode=param_mode, pull_push=pull_push, lr=0.05,
            loss_type="mse" if init_mode == "adjoint" else "l1",
            keep_best=init_mode == "adjoint", cosine_decay=init_mode == "adjoint",
        )
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        t0 = time.perf_counter()
        baked_atlas, stats = baker.bake(geom_train, target_train, steps=steps)
        torch.npu.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        peak = torch.npu.max_memory_allocated()
        with torch.no_grad():
            pred_train = dr.trilinear_texture(
                baked_atlas, geom_train.uv_soa, geom_train.rast_soa,
                lod=geom_train.lod, boundary_mode="wrap", backend=geom_train.backend,
            )
            train_psnr = _compute_psnr(pred_train, target_train, geom_train.rast_soa[3] > 0.5)
            pred_novel = dr.trilinear_texture(
                baked_atlas, geom_novel.uv_soa, geom_novel.rast_soa,
                lod=geom_novel.lod, boundary_mode="wrap", backend=geom_novel.backend,
            )
            novel_psnr = _compute_psnr(pred_novel, target_novel, novel_mask)
            nan_cnt = int(torch.isnan(baked_atlas).sum().item() + torch.isinf(baked_atlas).sum().item())
        if nan_cnt or not all(math.isfinite(stats[k]) for k in ("loss_start", "loss_end")):
            raise RuntimeError("Invalid baking result")
        if init_mode == "adjoint":
            # Weighted MSE matches the optimizer objective; novel-view PSNR is separate.
            step0_psnr = -10.0 * math.log10(max(stats["loss_start"], 1e-12))
            final_psnr = -10.0 * math.log10(max(stats["loss_end"], 1e-12))
            if final_psnr + 1e-7 < step0_psnr:
                raise RuntimeError("Modern training PSNR degraded")
            print(f"[{label}] best_step={stats['best_step']} "
                  f"step0_train_weighted_psnr={step0_psnr:.2f}dB "
                  f"final_train_weighted_psnr={final_psnr:.2f}dB")
        print(
            f"[{label}] steps={steps} total_ms={elapsed_ms:.2f} peak_bytes={peak} train_psnr={train_psnr:.6f} "
            f"novel_psnr={novel_psnr:.6f}dB loss={stats['loss_start']:.9g}->{stats['loss_end']:.9g} nan_inf={nan_cnt}"
        )
        if args.export_dir and label == "modern_v06_adjoint_laplacian":
            export_pbr_maps(baked_atlas, spec, args.export_dir)
            try:
                export_glb(v_pos_np, tri_np, vtx_uv_np, baked_atlas, spec, os.path.join(args.export_dir, "baked.glb"))
            except ImportError as exc:
                print(f"GLB export unavailable: {exc}")
        del pred_train, pred_novel, baked_atlas


if __name__ == "__main__":
    main()
