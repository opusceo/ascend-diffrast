"""NPU acceptance tests for the V03 area-weighted mipmap operator.

The operator itself is NPU-only. The FP64 oracle below runs on the host for
comparison; it is never used as a fallback execution path. When torch_npu or
the compiled extension is unavailable the suite skips with an explicit reason.

Run on a qualified Ascend host:
    python -m pytest tests/test_mipmap_npu.py -q
"""
from __future__ import annotations

import math
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - test environment dependency
    np = None

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

try:
    import torch_npu  # noqa: F401
except ImportError:  # pragma: no cover
    torch_npu = None


def _npu_available() -> bool:
    if torch is None or torch_npu is None or np is None:
        return False
    try:
        return bool(torch.npu.is_available())
    except Exception:
        return False


def _import_operator():
    try:
        from ascend_diffrast.mipmap import (
            MipmapUnavailableError,
            mipmap_level,
            mipmap_level_backward,
        )
    except Exception:
        return None, None, None
    return mipmap_level, mipmap_level_backward, MipmapUnavailableError


# FP32 acceptance tolerance before any NPU measurement.
#
# Each output is a convex combination of at most nine FP32 inputs (three taps
# per axis). With u = 2^-24 the standard accumulation bound is
# gamma_9 = 9u / (1 - 9u) ~= 5.4e-7 times the sum of |w_i x_i|, and the weights
# sum to one. We therefore allow 2 * gamma_9 of the input magnitude scale plus
# one unit of absolute slack. This is deliberately not the FP64 1e-12 tolerance.
FP32_GAMMA_9 = 9 * 2.0 ** -24 / (1.0 - 9 * 2.0 ** -24)


def _tol(scale: float) -> float:
    return 2.0 * FP32_GAMMA_9 * max(1.0, float(scale)) + 1e-6


def _area_axis(n: int, m: int) -> "np.ndarray":
    """FP64 row-stochastic exact area matrix for the host oracle only."""
    a = np.zeros((m, n), dtype=np.float64)
    step = float(n) / float(m)
    for j in range(m):
        lo_out = j * step
        hi_out = (j + 1) * step
        for i in range(n):
            overlap = min(hi_out, i + 1.0) - max(lo_out, float(i))
            if overlap > 0.0:
                a[j, i] = overlap / step
    return a


def _oracle_level(tex: "np.ndarray") -> "np.ndarray":
    _, h, w = tex.shape
    oh, ow = (h + 1) // 2, (w + 1) // 2
    ah = _area_axis(h, oh)
    aw = _area_axis(w, ow)
    return np.einsum("jh,chw,iw->cji", ah, tex.astype(np.float64), aw, optimize=True)


def _patterns(h: int, w: int):
    y = np.arange(h, dtype=np.float64)[:, None] + 0.5
    x = np.arange(w, dtype=np.float64)[None, :] + 0.5
    base = np.stack([np.full((h, w), 0.25), np.full((h, w), 1.0), np.full((h, w), -2.0)])
    linear = np.stack([0.5 * y + 0.125 * x, -0.25 * y + 0.5 * x, 2.0 + 0.01 * y - 0.02 * x])
    checker = np.indices((h, w)).sum(axis=0) % 2
    checker = np.stack([checker, 1.0 - checker, checker * 0.5 - 0.25])
    rng = np.random.default_rng(0x5630_0001 + h * 131 + w)
    random = rng.standard_normal((3, h, w))
    return {"constant": base, "linear": linear, "checker": checker, "random": random}


class MipmapNpuTests(unittest.TestCase):
    SIZES = [(1, 1), (1, 17), (17, 1), (2, 2), (3, 5), (7, 9), (8, 8), (63, 65), (255, 257), (511, 513)]

    @classmethod
    def setUpClass(cls):
        if not _npu_available():
            raise unittest.SkipTest(
                "MIPMAP_NPU_UNAVAILABLE: torch_npu or an NPU device is not available; no CPU fallback is attempted"
            )
        op, bwd, cls.unavailable = _import_operator()
        if op is None or bwd is None:
            raise unittest.SkipTest(
                "MIPMAP_NPU_UNAVAILABLE: the compiled ascend_diffrast extension is not importable; no CPU fallback is attempted"
            )
        cls.op = staticmethod(op)
        cls.bwd = staticmethod(bwd)

    def _run(self, pattern: "np.ndarray", block_dim: int = 32):
        tex = torch.from_numpy(pattern.astype(np.float32)).to("npu")
        out = self.op(tex, block_dim=block_dim)
        self.assertEqual(tuple(out.shape), (3, (pattern.shape[1] + 1) // 2, (pattern.shape[2] + 1) // 2))
        return out.detach().cpu().numpy(), _oracle_level(pattern)

    def test_shapes_and_values(self):
        for h, w in self.SIZES:
            for name, pattern in _patterns(h, w).items():
                with self.subTest(h=h, w=w, pattern=name):
                    got, want = self._run(pattern)
                    scale = float(np.max(np.abs(pattern)))
                    err = float(np.max(np.abs(got - want)))
                    self.assertLessEqual(err, _tol(scale), f"max_abs_error={err:.3e}")

    def test_constant_and_mean(self):
        for h, w in self.SIZES:
            pattern = _patterns(h, w)["constant"]
            got, want = self._run(pattern)
            self.assertTrue(np.allclose(got, want, atol=2e-6, rtol=0.0))
            self.assertTrue(np.allclose(got.mean(axis=(1, 2)), pattern.mean(axis=(1, 2)), atol=2e-6, rtol=0.0))

    def test_backward_matches_fp64_transpose(self):
        for h, w in self.SIZES:
            grad = _patterns((h + 1) // 2, (w + 1) // 2)["linear"]
            with self.subTest(h=h, w=w):
                want = np.einsum(
                    "jy,cji,ix->cyx",
                    _area_axis(h, (h + 1) // 2),
                    grad.astype(np.float64),
                    _area_axis(w, (w + 1) // 2),
                    optimize=True,
                )
                gout = torch.from_numpy(grad.astype(np.float32)).to("npu")
                got = self.bwd(gout, (h, w)).detach().cpu().numpy()
                self.assertEqual(tuple(got.shape), (3, h, w))
                scale = float(np.max(np.abs(grad)))
                err = float(np.max(np.abs(got - want)))
                self.assertLessEqual(err, _tol(scale), f"max_abs_error={err:.3e}")

    def test_backward_adjoint_identity(self):
        for h, w in self.SIZES:
            pattern = _patterns(h, w)["random"]
            grad = _patterns((h + 1) // 2, (w + 1) // 2)["linear"]
            with self.subTest(h=h, w=w):
                tex = torch.from_numpy(pattern.astype(np.float32)).to("npu")
                gout = torch.from_numpy(grad.astype(np.float32)).to("npu")
                out = self.op(tex)
                d_in = self.bwd(gout, (h, w))
                lhs = float((out.detach().cpu().double() * gout.detach().cpu().double()).sum())
                rhs = float((d_in.detach().cpu().double() * tex.detach().cpu().double()).sum())
                scale = max(1.0, abs(lhs), abs(rhs))
                self.assertLessEqual(abs(lhs - rhs), 5e-5 * scale, f"lhs={lhs:.6g} rhs={rhs:.6g}")

    def test_backward_constant_loss_and_impulse(self):
        h, w = 63, 65
        oh, ow = (h + 1) // 2, (w + 1) // 2

        ones = torch.ones((3, oh, ow), dtype=torch.float32, device="npu")
        d_const = self.bwd(ones, (h, w)).detach().cpu().numpy()
        want_const = np.einsum("jy,cji,ix->cyx", _area_axis(h, oh), np.ones((3, oh, ow)),
                               _area_axis(w, ow), optimize=True)
        self.assertTrue(np.allclose(d_const, want_const, atol=2e-6, rtol=0.0))

        impulse = torch.zeros((3, oh, ow), dtype=torch.float32, device="npu")
        impulse[1, oh // 2, ow // 2] = 1.0
        d_imp = self.bwd(impulse, (h, w)).detach().cpu().numpy()
        self.assertAlmostEqual(float(d_imp.sum()), 1.0, places=6)
        want_imp = np.einsum("jy,cji,ix->cyx", _area_axis(h, oh), impulse.cpu().numpy(),
                             _area_axis(w, ow), optimize=True)
        self.assertTrue(np.allclose(d_imp, want_imp, atol=2e-6, rtol=0.0))

    def test_backward_max_size(self):
        h, w = 1023, 1025
        pattern = _patterns(h, w)["random"]
        grad = _patterns((h + 1) // 2, (w + 1) // 2)["constant"]
        oh, ow = (h + 1) // 2, (w + 1) // 2
        want = np.einsum("jy,cji,ix->cyx", _area_axis(h, oh), grad.astype(np.float64),
                         _area_axis(w, ow), optimize=True)
        tex = torch.from_numpy(pattern.astype(np.float32)).to("npu")
        gout = torch.from_numpy(grad.astype(np.float32)).to("npu")
        got = self.bwd(gout, (h, w)).detach().cpu().numpy()
        self.assertEqual(tuple(got.shape), (3, h, w))
        self.assertLessEqual(float(np.max(np.abs(got - want))), _tol(float(np.max(np.abs(grad)))))

    def test_backward_invalid_inputs(self):
        grad = torch.zeros((3, 4, 4), dtype=torch.float32, device="npu")
        with self.assertRaises(ValueError):
            self.bwd(grad, (9, 8))  # wrong OH/OW
        with self.assertRaises(ValueError):
            self.bwd(grad.reshape(2, 4, 6), (8, 8))
        with self.assertRaises(ValueError):
            self.bwd(grad, (0, 8))
        with self.assertRaises(ValueError):
            self.bwd(grad, (8, 8), block_dim=33)
        with self.assertRaises(self.unavailable):
            self.bwd(torch.zeros((3, 4, 4), dtype=torch.float32, device="cpu"), (8, 8))

    def test_block_dim_one_and_32(self):
        pattern = _patterns(63, 65)["random"]
        one, want = self._run(pattern, block_dim=1)
        full, _ = self._run(pattern, block_dim=32)
        self.assertTrue(np.allclose(one, full, atol=1e-7, rtol=0.0))
        self.assertLessEqual(float(np.max(np.abs(one - want))), _tol(float(np.max(np.abs(pattern)))))

    def test_invalid_inputs(self):
        tex = torch.zeros((3, 4, 4), dtype=torch.float32, device="npu")
        with self.assertRaises(ValueError):
            self.op(tex.reshape(12, 4), block_dim=32)
        with self.assertRaises(ValueError):
            self.op(tex.to(torch.float16), block_dim=32)
        with self.assertRaises(ValueError):
            self.op(tex, block_dim=0)
        with self.assertRaises(ValueError):
            self.op(tex, block_dim=33)

    def test_cpu_tensor_is_explicitly_unavailable(self):
        tex = torch.zeros((3, 4, 4), dtype=torch.float32, device="cpu")
        with self.assertRaises(self.unavailable):
            self.op(tex, block_dim=32)


if __name__ == "__main__":
    unittest.main()
