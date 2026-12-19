"""V07-07 extended NPU boundary matrix for the v0.7.0 release candidate.

Adds NPOT shapes, texel centers +/- 1 ulp in FP32, seam crossings and storage
dtypes beyond the V07-06.2 G1 matrix. Criteria reuse _check_forward and
_check_backward unchanged (forward L_inf <= 1e-5, backward rtol <= 1e-4,
atol <= 1e-6 where the reference is near zero).
"""
import unittest

import numpy as np
import torch
from test_trilinear_v04_npu import _npu_available, _import_api, _check_forward, _check_backward
from test_v07062_boundaries_npu import reference


def _axis_points(n):
    idx = sorted({min(i, n - 1) for i in (0, 1, 31, 32, n // 2, n - 1)})
    values = []
    for i in idx:
        center = np.float32((i + 0.5) / n)
        values.extend([
            float(np.nextafter(center, np.float32(-2.0))),
            float(center),
            float(np.nextafter(center, np.float32(2.0))),
        ])
    values.extend([-0.1, 0.0, 1.0, 1.1])
    return sorted(set(values))


def boundary_pairs(h, w):
    xs, ys = _axis_points(w), _axis_points(h)
    pairs = []
    for i in range(max(len(xs), len(ys))):
        pairs.append((xs[i % len(xs)], ys[i % len(ys)]))
        pairs.append((xs[i % len(xs)], ys[(i + 3) % len(ys)]))
    border = (-0.1, 0.0, 1.0, 1.1)
    for x in border:
        for y in border:
            pairs.append((x, y))
    if w > 32:
        pairs.append(((31.5 + 0.5) / w, (31.5 + 0.5) / h if h > 32 else 0.5))
        pairs.append(((31.75 + 0.5) / w, (32.25 + 0.5) / h if h > 32 else 0.5))
    # Deduplicate while preserving order.
    return list(dict.fromkeys(pairs))


def _non_kink(uv_np, h, w, tol=1e-3):
    """Mask UV samples away from texel-center kinks where the UV derivative jumps."""
    sx = uv_np[0].astype(np.float64) * w - 0.5
    sy = uv_np[1].astype(np.float64) * h - 0.5
    dx = np.abs(sx - np.round(sx))
    dy = np.abs(sy - np.round(sy))
    return (dx > tol) & (dy > tol)


class V0707BoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not _npu_available():
            raise unittest.SkipTest("Ascend NPU is required")
        cls.api = _import_api()
        if cls.api is None:
            raise RuntimeError("Native extension unavailable")

    def test_extended_npot_centers_and_seams(self):
        rng = np.random.default_rng(7071)
        for h, w in ((1, 33), (33, 33), (65, 67), (127, 65)):
            pairs = boundary_pairs(h, w)
            uv_np = np.asarray(pairs, dtype=np.float32).T.copy()
            n = uv_np.shape[1]
            tex_np = rng.uniform(-0.5, 0.5, (3, h, w)).astype(np.float32)
            grad_np = rng.uniform(-0.5, 0.5, (3, n)).astype(np.float32)
            for mode in ("clamp", "wrap"):
                for budget in (0, 81920):
                    with self.subTest(shape=(h, w), boundary=mode, budget=budget):
                        tex_cpu = torch.from_numpy(tex_np).double().requires_grad_()
                        uv_cpu = torch.from_numpy(uv_np).double().requires_grad_()
                        want = reference(tex_cpu, uv_cpu, mode)
                        wt, wu = torch.autograd.grad(
                            want, (tex_cpu, uv_cpu), torch.from_numpy(grad_np).double()
                        )
                        tex = torch.from_numpy(tex_np).to("npu").requires_grad_()
                        uv = torch.from_numpy(uv_np).to("npu").requires_grad_()
                        rast = torch.zeros((4, n), device="npu", dtype=torch.float32)
                        rast[3] = 1.0
                        lod = torch.zeros(n, device="npu", dtype=torch.float32)
                        got = self.api["tex_fn"](
                            tex, uv, rast, lod=lod, boundary_mode=mode,
                            backend="v05", coarse_budget_bytes=budget,
                        )
                        gt, gu = torch.autograd.grad(
                            got, (tex, uv), torch.from_numpy(grad_np).to("npu")
                        )
                        _check_forward(self, got.detach().cpu().numpy(), want.detach().numpy(), "extended forward")
                        _check_backward(self, gt.detach().cpu().numpy(), wt.detach().numpy(), "extended texture gradient")
                        # The trilinear UV derivative is discontinuous at texel centres;
                        # centers and +/-1 ulp probes are validated by the forward pass.
                        mask = _non_kink(uv_np, h, w)
                        self.assertTrue(mask.any(), "no non-kink probe in boundary matrix")
                        _check_backward(self, gu.detach().cpu().numpy()[:, mask],
                                        wu.detach().numpy()[:, mask], "extended UV gradient")

    def test_extended_storage_boundary_parity(self):
        rng = np.random.default_rng(7072)
        for h, w in ((33, 65), (65, 67)):
            pairs = boundary_pairs(h, w)
            uv_np = np.asarray(pairs, dtype=np.float32).T.copy()
            # Keep the storage comparison small while retaining centers and seams.
            if uv_np.shape[1] > 32:
                keep = np.linspace(0, uv_np.shape[1] - 1, 32).round().astype(int)
                uv_np = uv_np[:, keep].copy()
            n = uv_np.shape[1]
            tex_np = rng.uniform(-0.25, 0.25, (3, h, w)).astype(np.float32)
            grad = torch.tensor(rng.uniform(-0.25, 0.25, (3, n)), device="npu", dtype=torch.float32)
            for mode in ("clamp", "wrap"):
                for dtype, tol in (("fp16", 2e-2), ("bf16", 3e-2)):
                    with self.subTest(shape=(h, w), boundary=mode, dtype=dtype):
                        outputs = []
                        for storage in ("fp32", dtype):
                            tex = torch.from_numpy(tex_np).to("npu").requires_grad_()
                            uv = torch.from_numpy(uv_np).to("npu").requires_grad_()
                            rast = torch.zeros((4, n), device="npu", dtype=torch.float32)
                            rast[3] = 1.0
                            lod = torch.full((n,), 0.25, device="npu", dtype=torch.float32)
                            y = self.api["tex_fn"](
                                tex, uv, rast, lod=lod, boundary_mode=mode, backend="v05",
                                coarse_budget_bytes=0, storage_dtype=storage,
                            )
                            gt, gu = torch.autograd.grad(y, (tex, uv), grad)
                            outputs.append((y.detach().cpu(), gt.detach().cpu(), gu.detach().cpu()))
                        mask = _non_kink(uv_np, h, w)
                        for a, b in zip(*outputs):
                            self.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all())
                            self.assertLessEqual(float((a - b).abs().max()), tol)
                        self.assertTrue(mask.any(), "no non-kink probe in storage matrix")
                        self.assertLessEqual(
                            float((outputs[0][2][:, mask] - outputs[1][2][:, mask]).abs().max()), tol
                        )


if __name__ == "__main__":
    unittest.main()
