"""NPU acceptance tests for the V03-NATIVE-03 trilinear sampling kernels.

The operators are NPU-only with zero CPU fallback. When torch_npu or the
compiled extension is unavailable, the suite skips with MIPMAP_NPU_UNAVAILABLE.

Run on a qualified Ascend host:
    python -m pytest tests/test_trilinear_npu.py -q
"""
from __future__ import annotations

import json
import pathlib
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

try:
    import torch_npu  # noqa: F401
except ImportError:  # pragma: no cover
    torch_npu = None


VECTORS_DIR = pathlib.Path(__file__).resolve().parents[3] / "research" / "reference" / "mipmap" / "vectors"


def _npu_available() -> bool:
    if torch is None or torch_npu is None or np is None:
        return False
    try:
        return bool(torch.npu.is_available())
    except Exception:
        return False


def _import_trilinear():
    try:
        from ascend_diffrast.mipmap import (
            CLAMP,
            WRAP,
            MipmapUnavailableError,
            build_mipmap_pyramid,
            pullback_mipmap_pyramid,
            trilinear_backward,
            trilinear_forward,
            trilinear_texture,
        )
    except Exception:
        return None
    return {
        "WRAP": WRAP,
        "CLAMP": CLAMP,
        "unavailable": MipmapUnavailableError,
        "build": build_mipmap_pyramid,
        "pullback": pullback_mipmap_pyramid,
        "fwd": trilinear_forward,
        "bwd": trilinear_backward,
        "tex_fn": trilinear_texture,
    }


def _check_forward(tc: unittest.TestCase, got: "np.ndarray", want: "np.ndarray", label: str) -> None:
    tc.assertEqual(got.shape, want.shape, label)
    tc.assertTrue(np.all(np.isfinite(got)), f"{label}: non-finite forward")
    err = float(np.max(np.abs(got.astype(np.float64) - want.astype(np.float64)))) if got.size else 0.0
    tc.assertLessEqual(err, 1e-5, f"{label}: forward L_inf={err:.3e} > 1e-5")


def _check_backward(tc: unittest.TestCase, got: "np.ndarray", want: "np.ndarray", label: str) -> None:
    tc.assertEqual(got.shape, want.shape, label)
    tc.assertTrue(np.all(np.isfinite(got)), f"{label}: non-finite backward")
    if got.size == 0:
        return
    g64 = got.astype(np.float64)
    w64 = want.astype(np.float64)
    abs_err = np.abs(g64 - w64)
    abs_w = np.abs(w64)
    large = abs_w > 1e-6
    if np.any(large):
        rel = float(np.max(abs_err[large] / abs_w[large]))
        tc.assertLessEqual(rel, 1e-4, f"{label}: backward rtol={rel:.3e} > 1e-4")
    small = ~large
    if np.any(small):
        ae = float(np.max(abs_err[small]))
        tc.assertLessEqual(ae, 1e-6, f"{label}: backward atol={ae:.3e} > 1e-6")


def _level_sizes(h: int, w: int):
    sizes = [(h, w)]
    while sizes[-1] != (1, 1):
        sizes.append(((sizes[-1][0] + 1) // 2, (sizes[-1][1] + 1) // 2))
    return sizes


def _unpack_levels(flat: "np.ndarray", h: int, w: int):
    out = []
    offset = 0
    for lh, lw in _level_sizes(h, w):
        elems = 3 * lh * lw
        out.append(flat[offset : offset + elems].reshape(3, lh, lw))
        aligned_bytes = ((elems * 4 + 511) // 512) * 512
        offset += aligned_bytes // 4
    return out


class TrilinearNpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not _npu_available():
            raise unittest.SkipTest(
                "MIPMAP_NPU_UNAVAILABLE: torch_npu or an NPU device is not available; no CPU fallback is attempted"
            )
        cls.api = _import_trilinear()
        if cls.api is None:
            raise unittest.SkipTest(
                "MIPMAP_NPU_UNAVAILABLE: the compiled ascend_diffrast extension with trilinear ops is not importable"
            )

    def test_all_13_reference_vectors(self):
        manifest = json.loads((VECTORS_DIR / "vectors_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["vectors"]), 13)
        for item in manifest["vectors"]:
            vec = json.loads((VECTORS_DIR / item["file"]).read_text(encoding="utf-8"))
            with self.subTest(vector=vec["name"]):
                _, h, w = vec["texture"]["shape"]
                tex_np = np.array(vec["texture"]["data"], dtype=np.float32).reshape(3, h, w)
                uv_np = np.array(vec["uv"], dtype=np.float32)
                lod_np = np.array(vec["lod"], dtype=np.float32)
                cov_np = np.array(vec["coverage"], dtype=np.int32)
                boundary = self.api["WRAP"] if vec["boundary"] == "wrap" else self.api["CLAMP"]

                tex_t = torch.from_numpy(tex_np).to("npu")
                uv_t = torch.from_numpy(uv_np).to("npu")
                lod_t = torch.from_numpy(lod_np).to("npu")
                cov_t = torch.from_numpy(cov_np).to("npu")

                pyr = self.api["build"](tex_t)
                got_levels = _unpack_levels(pyr.detach().cpu().numpy(), h, w)
                for l, want_l in enumerate(vec["expected"]["levels"]):
                    _check_forward(self, got_levels[l], np.array(want_l), f"{vec['name']}.levels[{l}]")

                out = self.api["fwd"](pyr, (h, w), uv_t, cov_t, lod=lod_t, boundary_mode=boundary)
                _check_forward(self, out.detach().cpu().numpy(), np.array(vec["expected"]["out"]), f"{vec['name']}.out")

                if vec["mode"] != "inference":
                    grad_np = np.array(vec["grad_out"], dtype=np.float32)
                    grad_t = torch.from_numpy(grad_np).to("npu")
                    with_lod = vec["mode"] == "backward_lod"
                    d_levels, d_uv, d_lod, d_uv_da = self.api["bwd"](
                        pyr, (h, w), uv_t, cov_t, grad_t, lod=lod_t, boundary_mode=boundary, with_lod=with_lod
                    )
                    self.assertIsNone(d_uv_da)
                    got_dlevels = _unpack_levels(d_levels.detach().cpu().numpy(), h, w)
                    for l, want_dl in enumerate(vec["expected"]["d_levels"]):
                        _check_backward(self, got_dlevels[l], np.array(want_dl), f"{vec['name']}.d_levels[{l}]")
                    d_base = self.api["pullback"](d_levels, (h, w))
                    _check_backward(self, d_base.detach().cpu().numpy(), np.array(vec["expected"]["d_base"]), f"{vec['name']}.d_base")
                    _check_backward(self, d_uv.detach().cpu().numpy(), np.array(vec["expected"]["d_uv"]), f"{vec['name']}.d_uv")
                    if with_lod:
                        self.assertIsNotNone(d_lod)
                        _check_backward(self, d_lod.detach().cpu().numpy(), np.array(vec["expected"]["d_lod"]), f"{vec['name']}.d_lod")

    def test_uv_da_zero_rho2_and_lod_boundaries(self):
        h, w, n = 63, 65, 8
        rng = np.random.default_rng(77)
        tex = torch.from_numpy(rng.standard_normal((3, h, w)).astype(np.float32)).to("npu")
        uv = torch.from_numpy(rng.uniform(-0.2, 1.2, size=(2, n)).astype(np.float32)).to("npu")
        # Sample 0: rho^2 == 0 (degenerate triangle)
        # Sample 1: rho^2 == 0.25 -> negative LOD -> inactive d_lod / d_uv_da
        # Sample 2: rho^2 == 1.0 -> exact lod == 0 -> right derivative requires level 1
        # Sample 3: rho^2 == 1e6 -> saturated LOD >= L - 1 -> inactive
        uv_da_np = np.zeros((4, n), dtype=np.float32)
        uv_da_np[0, 1] = 0.5 / w
        uv_da_np[0, 2] = 1.0 / w
        uv_da_np[0, 3] = 1000.0 / w
        uv_da_np[0, 4:] = rng.uniform(0.5, 4.0, size=(n - 4,)) / w
        uv_da_np[3, 4:] = rng.uniform(0.5, 4.0, size=(n - 4,)) / h
        uv_da = torch.from_numpy(uv_da_np).to("npu")

        tri_id = torch.tensor([1, 1, 1, 1, 0, -1, 2, 3], dtype=torch.int32, device="npu")
        pyr = self.api["build"](tex)
        for boundary in (self.api["WRAP"], self.api["CLAMP"]):
            out = self.api["fwd"](pyr, (h, w), uv, tri_id, uv_da=uv_da, boundary_mode=boundary)
            self.assertTrue(torch.isfinite(out).all())
            self.assertTrue(torch.all(out[:, 4] == 0.0))
            self.assertTrue(torch.all(out[:, 5] == 0.0))

            grad_out = torch.ones((3, n), dtype=torch.float32, device="npu")
            d_levels, d_uv, d_lod, d_uv_da = self.api["bwd"](
                pyr, (h, w), uv, tri_id, grad_out, uv_da=uv_da, boundary_mode=boundary, with_lod=True
            )
            for tensor in (d_levels, d_uv, d_lod, d_uv_da):
                self.assertTrue(torch.isfinite(tensor).all())
            # Degenerate rho2 == 0, sub-texel (neg LOD), saturated LOD, uncovered (4,5) -> d_uv_da == 0
            for idx in (0, 1, 3, 4, 5):
                self.assertTrue(torch.all(d_uv_da[:, idx] == 0.0))
            self.assertEqual(float(d_lod[1].cpu()), 0.0)
            self.assertEqual(float(d_lod[3].cpu()), 0.0)
            self.assertEqual(float(d_lod[4].cpu()), 0.0)
            self.assertEqual(float(d_lod[5].cpu()), 0.0)
            # Exact lod == 0 (sample 2) has active right derivative
            self.assertNotEqual(float(d_lod[2].cpu()), 0.0)

    def test_pot_npot_large_and_1d_adjoint(self):
        rng = np.random.default_rng(123)
        for h, w in [(1, 1), (1, 17), (17, 1), (8, 8), (63, 65), (255, 257), (511, 513)]:
            n = 64
            tex = torch.from_numpy(rng.standard_normal((3, h, w)).astype(np.float32)).to("npu")
            uv = torch.from_numpy(rng.uniform(-0.1, 1.1, size=(2, n)).astype(np.float32)).to("npu")
            lod = torch.from_numpy(rng.uniform(-0.5, 4.0, size=(n,)).astype(np.float32)).to("npu")
            tri_id = torch.ones((n,), dtype=torch.int32, device="npu")
            tri_id[::7] = 0
            grad_out = torch.from_numpy(rng.standard_normal((3, n)).astype(np.float32)).to("npu")
            for boundary in (self.api["WRAP"], self.api["CLAMP"]):
                pyr = self.api["build"](tex)
                out = self.api["fwd"](pyr, (h, w), uv, tri_id, lod=lod, boundary_mode=boundary)
                d_levels, _, _, _ = self.api["bwd"](
                    pyr, (h, w), uv, tri_id, grad_out, lod=lod, boundary_mode=boundary, with_lod=False
                )
                d_base = self.api["pullback"](d_levels, (h, w))
                lhs = float((out.cpu().double() * grad_out.cpu().double()).sum())
                rhs = float((d_base.cpu().double() * tex.cpu().double()).sum())
                scale = max(1.0, abs(lhs), abs(rhs))
                self.assertLessEqual(abs(lhs - rhs), 5e-5 * scale)

    def test_partial_grid(self):
        h, w, n = 63, 65, 1031
        rng = np.random.default_rng(20261214)
        tex = torch.from_numpy(rng.random((3, h, w), dtype=np.float32)).to("npu")
        uv = torch.from_numpy(rng.random((2, n), dtype=np.float32)).to("npu")
        lod = torch.from_numpy(rng.random(n, dtype=np.float32)).to("npu")
        ids = torch.ones(n, dtype=torch.int32, device="npu")
        grad = torch.ones((3, n), device="npu")
        for blocks in (32, 1, 7):
            pyr = self.api["build"](tex, block_dim=blocks)
            args = dict(lod=lod, boundary_mode=self.api["WRAP"], block_dim=blocks)
            out = self.api["fwd"](pyr, (h, w), uv, ids, **args)
            levels, duv, dlod, _ = self.api["bwd"](pyr, (h, w), uv, ids, grad, with_lod=True, **args)
            base = self.api["pullback"](levels, (h, w), block_dim=blocks)
            values = [x.cpu() for x in (out, duv, dlod, base)]
            if blocks == 32:
                reference = values
            else:
                for actual, expected in zip(values, reference):
                    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)

    def test_trilinear_texture_autograd(self):
        tex = torch.randn((3, 15, 17), dtype=torch.float32, device="npu", requires_grad=True)
        uv = torch.rand((2, 32), dtype=torch.float32, device="npu", requires_grad=True)
        lod = torch.full((32,), 0.5, dtype=torch.float32, device="npu", requires_grad=True)
        rast = torch.ones((4, 32), dtype=torch.float32, device="npu")
        rast[3, :4] = 0.0
        out = self.api["tex_fn"](tex, uv, rast, lod=lod, boundary_mode="wrap")
        loss = out.sum()
        loss.backward()
        self.assertIsNotNone(tex.grad)
        self.assertIsNotNone(uv.grad)
        self.assertIsNotNone(lod.grad)
        self.assertTrue(torch.all(lod.grad[:4] == 0.0))

    def test_cpu_tensor_rejected_without_fallback(self):
        pyr = torch.zeros((16,), dtype=torch.float32, device="cpu")
        uv = torch.zeros((2, 4), dtype=torch.float32, device="cpu")
        lod = torch.zeros((4,), dtype=torch.float32, device="cpu")
        tri_id = torch.ones((4,), dtype=torch.int32, device="cpu")
        with self.assertRaises(self.api["unavailable"]):
            self.api["fwd"](pyr, (2, 2), uv, tri_id, lod=lod)


if __name__ == "__main__":
    unittest.main()
