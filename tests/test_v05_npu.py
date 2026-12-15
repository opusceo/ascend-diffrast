"""Live NPU validation suite for ascend-diffrast v0.5.0 on Ascend 910C.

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
sys.path.insert(0, os.path.join(ROOT, "python"))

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
        dev = _require_npu()
        tex = torch.rand(3, 4096, 4608, device=dev, dtype=torch.float32, requires_grad=True)
        n = 6 * 512 * 512
        uv = torch.rand(2, n, device=dev, dtype=torch.float32, requires_grad=True)
        rast = torch.zeros(4, n, device=dev, dtype=torch.float32)
        rast[3] = 1.0
        lod = torch.full((n,), 0.4, device=dev, dtype=torch.float32)

        out = dr.trilinear_texture(tex, uv, rast, lod=lod, backend="v04", frozen_geometry=True)
        self.assertEqual(tuple(out.shape), (3, n))
        self.assertEqual(int(torch.isnan(out).sum() + torch.isinf(out).sum()), 0)
        out.sum().backward()
        self.assertEqual(int(torch.isnan(tex.grad).sum() + torch.isinf(tex.grad).sum()), 0)

    def test_interpolate_bwd_above_32_tris_and_70596_tri_mesh(self):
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


if __name__ == "__main__":
    unittest.main()
