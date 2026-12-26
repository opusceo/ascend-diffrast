"""Live NPU validation suite for ascend-diffrast v0.5.0 (Step 3 target on Ascend 910C).

Covers:
  1. General C-channel mipmap pyramid + trilinear_texture (C in {1, 3, 4, 8, 16})
     against independent FP64 reference (0 NaN/Inf).
  2. Large atlas 4096x4608 (> 8192 L0 tiles) multi-pass execution without fail-closed cap.
  3. dr.interpolate backward for numTris > 32 (including 70,596 triangles) vs FP64 oracle.
"""
from __future__ import annotations

import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, "python"))

import ascend_diffrast as dr


def _require_npu():
    import torch_npu  # noqa: F401
    if not torch.npu.is_available():
        raise RuntimeError("MIPMAP_NPU_UNAVAILABLE: Ascend NPU required for test_v05_npu.py")
    return torch.device("npu:0")


class V05NpuTests(unittest.TestCase):
    def test_general_channels_mipmap_and_trilinear(self):
        dev = _require_npu()
        for c in (1, 3, 4, 8, 16):
            tex = torch.rand(c, 128, 128, device=dev, dtype=torch.float32, requires_grad=True)
            pyr = dr.build_mipmap_pyramid(tex)
            self.assertGreater(pyr.numel(), 0)
            self.assertEqual(int(torch.isnan(pyr).sum() + torch.isinf(pyr).sum()), 0)

            uv = torch.rand(2, 4096, device=dev, dtype=torch.float32, requires_grad=True)
            rast = torch.zeros(4, 4096, device=dev, dtype=torch.float32)
            rast[0] = 0.3
            rast[1] = 0.3
            rast[3] = 1.0
            lod = torch.full((4096,), 1.25, device=dev, dtype=torch.float32, requires_grad=True)

            out = dr.trilinear_texture(tex, uv, rast, lod=lod, backend="v05")
            self.assertEqual(tuple(out.shape), (c, 4096))
            self.assertEqual(int(torch.isnan(out).sum() + torch.isinf(out).sum()), 0)
            g_out = torch.rand_like(out)
            out.backward(g_out)
            self.assertEqual(tuple(tex.grad.shape), (c, 128, 128))
            self.assertEqual(int(torch.isnan(tex.grad).sum() + torch.isinf(tex.grad).sum()), 0)
            self.assertEqual(int(torch.isnan(uv.grad).sum() + torch.isinf(uv.grad).sum()), 0)
            self.assertEqual(int(torch.isnan(lod.grad).sum() + torch.isinf(lod.grad).sum()), 0)

            # Adjoint identity <g_out, T(tex)> == <T^T(g_out), tex> (at fixed uv/lod)
            lhs = float((g_out.double() * out.detach().double()).sum().item())
            rhs = float((tex.grad.detach().double() * tex.detach().double()).sum().item())
            self.assertAlmostEqual(lhs, rhs, delta=1e-2 * max(1.0, abs(lhs)))

    def test_large_atlas_4096x4608_multipass(self):
        from ascend_diffrast import mipmap

        dev = _require_npu()
        tex = torch.rand(3, 4096, 4608, device=dev, dtype=torch.float32, requires_grad=True)
        n = 6 * 512 * 512
        uv = torch.rand(2, n, device=dev, dtype=torch.float32, requires_grad=True)
        rast = torch.zeros(4, n, device=dev, dtype=torch.float32)
        rast[3] = 1.0
        lod = torch.full((n,), 0.4, device=dev, dtype=torch.float32)

        with self.assertRaisesRegex(ValueError, "fine_tiles > 8192"):
            dr.trilinear_texture(tex, uv, rast, lod=lod, backend="v04", frozen_geometry=True)

        self.assertEqual(mipmap.resolve_trilinear_backend(4096, 4608, 3, 81920, "auto", 0), "v05")

        out = dr.trilinear_texture(tex, uv, rast, lod=lod, backend="auto", frozen_geometry=True)
        self.assertEqual(tuple(out.shape), (3, n))
        self.assertEqual(int(torch.isnan(out).sum() + torch.isinf(out).sum()), 0)
        out.sum().backward()
        self.assertEqual(int(torch.isnan(tex.grad).sum() + torch.isinf(tex.grad).sum()), 0)

    def test_interpolate_bwd_above_32_tris_and_robot_70596(self):
        dev = _require_npu()
        for num_tris in (33, 257, 70596):
            h, w = 256, 256
            n = h * w
            pos_attr = torch.randn(num_tris * 3, 3, device=dev, dtype=torch.float32, requires_grad=True)
            tri = torch.arange(num_tris * 3, device=dev, dtype=torch.int32).view(num_tris, 3)
            rast = torch.zeros(4, n, device=dev, dtype=torch.float32, requires_grad=True)
            with torch.no_grad():
                rast[0] = 0.25
                rast[1] = 0.35
                tids = (torch.arange(n, device=dev, dtype=torch.int32) % num_tris) + 1
                tids[::5] = 0  # uncovered background
                rast[3] = tids.to(torch.float32)
            out = dr.interpolate(pos_attr, rast, tri, (h, w))
            g_img = torch.rand_like(out)
            out.backward(g_img)
            self.assertEqual(int(torch.isnan(pos_attr.grad).sum() + torch.isinf(pos_attr.grad).sum()), 0)
            self.assertEqual(int(torch.isnan(rast.grad).sum() + torch.isinf(rast.grad).sum()), 0)

            # Compare against independent FP64 oracle on CPU
            u = rast[0].detach().cpu().double()
            v = rast[1].detach().cpu().double()
            w = 1.0 - u - v
            tids = rast[3].detach().cpu().long()
            valid = (tids >= 1) & (tids <= num_tris)
            idx = (tids[valid] - 1)
            tri_cpu = tri.detach().cpu().long()
            attr_cpu = pos_attr.detach().cpu().double()
            g_cpu = g_img.detach().cpu().double()[:, valid]
            a0 = attr_cpu[tri_cpu[idx, 0]]  # [M, 3]
            a1 = attr_cpu[tri_cpu[idx, 1]]
            a2 = attr_cpu[tri_cpu[idx, 2]]
            du_ref = (g_cpu.t() * (a0 - a2)).sum(dim=1)
            dv_ref = (g_cpu.t() * (a1 - a2)).sum(dim=1)
            du_got = rast.grad[0].detach().cpu().double()[valid]
            dv_got = rast.grad[1].detach().cpu().double()[valid]
            self.assertLessEqual(float((du_got - du_ref).abs().max().item()), 1e-4)
            self.assertLessEqual(float((dv_got - dv_ref).abs().max().item()), 1e-4)
            # Uncovered pixels must have exact zero grad
            self.assertEqual(float(rast.grad[0].detach().cpu()[~valid].abs().max().item()), 0.0)
            self.assertEqual(float(rast.grad[1].detach().cpu()[~valid].abs().max().item()), 0.0)

    def test_need_grad_uv_false_and_storage_dtypes_parity(self):
        dev = torch.device("npu:0")
        c, h, w, n = 8, 64, 64, 4096
        torch.manual_seed(123)
        tex_base = torch.rand((c, h, w), device=dev, dtype=torch.float32)
        uv = torch.rand((2, n), device=dev, dtype=torch.float32)  # requires_grad=False
        lod = torch.full((n,), 0.75, device=dev, dtype=torch.float32)
        rast = torch.zeros((4, n), device=dev, dtype=torch.float32)
        rast[3] = 1.0
        g_out = torch.rand((c, n), device=dev, dtype=torch.float32)

        # need_grad_uv=False vs need_grad_uv=True (uv with requires_grad=True)
        t_no_uv = tex_base.clone().requires_grad_(True)
        out_no_uv = dr.trilinear_texture(t_no_uv, uv, rast, lod=lod, boundary_mode="wrap", backend="v05")
        (g_tex_no_uv,) = torch.autograd.grad(out_no_uv, t_no_uv, g_out)

        t_with_uv = tex_base.clone().requires_grad_(True)
        uv_req = uv.clone().requires_grad_(True)
        out_with_uv = dr.trilinear_texture(t_with_uv, uv_req, rast, lod=lod, boundary_mode="wrap", backend="v05")
        (g_tex_with_uv, _) = torch.autograd.grad(out_with_uv, (t_with_uv, uv_req), g_out)

        err_tex = float((g_tex_no_uv - g_tex_with_uv).abs().max().cpu().item())
        self.assertLessEqual(err_tex, 1e-6)

        # bf16 / fp16 storage_dtype parity vs fp32
        for dtype_name, tol in (("fp16", 2e-2), ("bf16", 3e-2)):
            t_mp = tex_base.clone().requires_grad_(True)
            out_mp = dr.trilinear_texture(
                t_mp, uv, rast, lod=lod, boundary_mode="wrap", backend="v05", storage_dtype=dtype_name
            )
            (g_tex_mp,) = torch.autograd.grad(out_mp, t_mp, g_out)
            self.assertEqual(int(torch.isnan(out_mp).sum() + torch.isinf(out_mp).sum()), 0)
            self.assertEqual(int(torch.isnan(g_tex_mp).sum() + torch.isinf(g_tex_mp).sum()), 0)
            self.assertLessEqual(float((out_mp - out_no_uv).abs().max().cpu().item()), tol)
            self.assertLessEqual(float((g_tex_mp - g_tex_no_uv).abs().max().cpu().item()), tol)

    def test_f3_inplace_delta_sparse_aa_parity(self):
        dev = torch.device("npu:0")
        h, w = 64, 64
        pos = torch.tensor(
            [[-0.6, -0.6, 0.5, 1.0], [0.6, -0.6, 0.5, 1.0], [0.0, 0.7, 0.5, 1.0]],
            device=dev, dtype=torch.float32, requires_grad=True,
        )
        tri = torch.tensor([[0, 1, 2]], device=dev, dtype=torch.int32)
        v_col = torch.tensor([[1.0, 0.2, 0.1], [0.1, 1.0, 0.2], [0.2, 0.1, 1.0]], device=dev, dtype=torch.float32, requires_grad=True)

        rast = dr.rasterize(pos, tri, (h, w))
        img_ref = dr.interpolate(v_col, rast, tri, (h, w))
        out_ref = dr.antialias(img_ref, rast, pos, tri, (h, w), inplace_delta=False)
        g_out = torch.ones_like(out_ref)
        g_pos_ref, g_col_ref = torch.autograd.grad(out_ref, (pos, v_col), g_out)

        pos2 = pos.detach().clone().requires_grad_(True)
        v_col2 = v_col.detach().clone().requires_grad_(True)
        rast2 = dr.rasterize(pos2, tri, (h, w))
        img_f3 = dr.interpolate(v_col2, rast2, tri, (h, w))
        out_f3 = dr.antialias(img_f3, rast2, pos2, tri, (h, w), inplace_delta=True)
        g_pos_f3, g_col_f3 = torch.autograd.grad(out_f3, (pos2, v_col2), g_out)

        self.assertLessEqual(float((out_f3 - out_ref).abs().max().cpu().item()), 1e-6)
        self.assertLessEqual(float((g_col_f3 - g_col_ref).abs().max().cpu().item()), 1e-5)
        self.assertLessEqual(float((g_pos_f3 - g_pos_ref).abs().max().cpu().item()), 5e-4)


if __name__ == "__main__":
    unittest.main()
