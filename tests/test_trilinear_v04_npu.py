"""NPU acceptance tests and A/B benchmark for ascend-diffrast v0.4.0 trilinear kernels.

The operators are NPU-only with zero CPU fallback. When torch_npu or the
compiled extension is unavailable, the suite skips with MIPMAP_NPU_UNAVAILABLE.

Run on an Ascend 910C host:
    python -m pytest tests/test_trilinear_v04_npu.py -q
    python tests/test_trilinear_v04_npu.py --bench
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import time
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


def _import_api():
    try:
        import ascend_diffrast as dr
        from ascend_diffrast.mipmap import (
            CLAMP,
            WRAP,
            MipmapUnavailableError,
            build_mipmap_pyramid,
            create_trilinear_plan_cache,
            get_trilinear_backend,
            pullback_mipmap_pyramid,
            set_trilinear_backend,
            trilinear_backward,
            trilinear_forward,
            trilinear_texture,
        )
    except Exception:
        return None
    return {
        "dr": dr,
        "WRAP": WRAP,
        "CLAMP": CLAMP,
        "unavailable": MipmapUnavailableError,
        "build": build_mipmap_pyramid,
        "pullback": pullback_mipmap_pyramid,
        "create_cache": create_trilinear_plan_cache,
        "get_backend": get_trilinear_backend,
        "set_backend": set_trilinear_backend,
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


def _check_allclose_bwd(tc: unittest.TestCase, got: "np.ndarray", want: "np.ndarray", label: str) -> None:
    tc.assertEqual(got.shape, want.shape, label)
    tc.assertTrue(np.all(np.isfinite(got)), f"{label}: non-finite backward")
    if got.size == 0:
        return
    g64 = got.astype(np.float64)
    w64 = want.astype(np.float64)
    abs_err = np.abs(g64 - w64)
    tol = 1e-6 + 1e-4 * np.abs(w64)
    if np.any(abs_err > tol):
        idx = int(np.argmax(abs_err - tol))
        tc.fail(
            f"{label}: max abs_err={abs_err.flat[idx]:.3e} > tol={tol.flat[idx]:.3e} "
            f"(got={g64.flat[idx]:.6g}, want={w64.flat[idx]:.6g})"
        )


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


class TrilinearV04NpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not _npu_available():
            raise unittest.SkipTest(
                "MIPMAP_NPU_UNAVAILABLE: torch_npu or an NPU device is not available; no CPU fallback is attempted"
            )
        cls.api = _import_api()
        if cls.api is None:
            raise unittest.SkipTest(
                "MIPMAP_NPU_UNAVAILABLE: the compiled ascend_diffrast extension with v0.4.0 ops is not importable"
            )

    def test_all_13_reference_vectors_all_3_regimes(self):
        manifest = json.loads((VECTORS_DIR / "vectors_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["vectors"]), 13)
        for budget in (81920, 0, 128):
            for item in manifest["vectors"]:
                vec = json.loads((VECTORS_DIR / item["file"]).read_text(encoding="utf-8"))
                with self.subTest(vector=vec["name"], coarse_budget_bytes=budget):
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
                    cache = self.api["create_cache"](
                        (h, w),
                        int(lod_t.numel()),
                        tex_t.device,
                        boundary_mode=boundary,
                        coarse_budget_bytes=budget,
                    )
                    out = self.api["fwd"](
                        pyr,
                        (h, w),
                        uv_t,
                        cov_t,
                        lod=lod_t,
                        boundary_mode=boundary,
                        backend="v04",
                        plan_cache=cache,
                        coarse_budget_bytes=budget,
                    )
                    _check_forward(self, out.detach().cpu().numpy(), np.array(vec["expected"]["out"]), f"{vec['name']}.out")

                    if vec["mode"] != "inference":
                        grad_np = np.array(vec["grad_out"], dtype=np.float32)
                        grad_t = torch.from_numpy(grad_np).to("npu")
                        with_lod = vec["mode"] == "backward_lod"
                        d_levels, d_uv, d_lod, d_uv_da = self.api["bwd"](
                            pyr,
                            (h, w),
                            uv_t,
                            cov_t,
                            grad_t,
                            lod=lod_t,
                            boundary_mode=boundary,
                            with_lod=with_lod,
                            backend="v04",
                            plan_cache=cache,
                            coarse_budget_bytes=budget,
                        )
                        self.assertIsNone(d_uv_da)
                        got_dlevels = _unpack_levels(d_levels.detach().cpu().numpy(), h, w)
                        for l, want_dl in enumerate(vec["expected"]["d_levels"]):
                            _check_backward(self, got_dlevels[l], np.array(want_dl), f"{vec['name']}.d_levels[{l}]")
                        d_base = self.api["pullback"](d_levels, (h, w))
                        _check_backward(self, d_base.detach().cpu().numpy(), np.array(vec["expected"]["d_base"]), f"{vec['name']}.d_base")
                        _check_backward(self, d_uv.detach().cpu().numpy(), np.array(vec["expected"]["d_uv"]), f"{vec['name']}.d_uv")
                        if with_lod:
                            _check_backward(self, d_lod.detach().cpu().numpy(), np.array(vec["expected"]["d_lod"]), f"{vec['name']}.d_lod")

    def test_v04_vs_v03_tile_boundaries_pot_npot_wrap_clamp(self):
        rng = np.random.default_rng(42)
        for h, w in ((64, 64), (65, 67), (128, 128)):
            for boundary in (self.api["WRAP"], self.api["CLAMP"]):
                for use_uv_da in (False, True):
                    with self.subTest(shape=(h, w), boundary=boundary, uv_da=use_uv_da):
                        n = 256
                        tex_np = rng.uniform(-1.0, 1.0, size=(3, h, w)).astype(np.float32)
                        uv_np = rng.uniform(-0.15, 1.15, size=(2, n)).astype(np.float32)
                        # Pin tile boundaries 31->32 and wrap seams W-1->0
                        uv_np[0, :6] = np.array([31.5 / w, 31.99 / w, 32.0 / w, (w - 0.25) / w, 0.0, 1.0], dtype=np.float32)
                        uv_np[1, :6] = np.array([31.5 / h, 32.0 / h, 31.75 / h, (h - 0.25) / h, 0.0, 1.0], dtype=np.float32)

                        rast_np = np.zeros((4, n), dtype=np.float32)
                        rast_np[3, :] = 1.0
                        rast_np[3, ::17] = 0.0  # partial coverage
                        grad_np = rng.uniform(-1.0, 1.0, size=(3, n)).astype(np.float32)

                        tex03 = torch.from_numpy(tex_np).to("npu").requires_grad_(True)
                        tex04 = torch.from_numpy(tex_np).to("npu").requires_grad_(True)
                        uv03 = torch.from_numpy(uv_np).to("npu").requires_grad_(True)
                        uv04 = torch.from_numpy(uv_np).to("npu").requires_grad_(True)
                        rast_t = torch.from_numpy(rast_np).to("npu")
                        grad_t = torch.from_numpy(grad_np).to("npu")

                        if use_uv_da:
                            da_np = rng.uniform(0.002, 0.05, size=(4, n)).astype(np.float32)
                            da03 = torch.from_numpy(da_np).to("npu").requires_grad_(True)
                            da04 = torch.from_numpy(da_np).to("npu").requires_grad_(True)
                            out03 = self.api["tex_fn"](tex03, uv03, rast_t, uv_da=da03, boundary_mode=boundary, backend="v03")
                            out04 = self.api["tex_fn"](tex04, uv04, rast_t, uv_da=da04, boundary_mode=boundary, backend="v04")
                        else:
                            lod_np = rng.uniform(-0.2, 3.2, size=(n,)).astype(np.float32)
                            lod03 = torch.from_numpy(lod_np).to("npu").requires_grad_(True)
                            lod04 = torch.from_numpy(lod_np).to("npu").requires_grad_(True)
                            out03 = self.api["tex_fn"](tex03, uv03, rast_t, lod=lod03, boundary_mode=boundary, backend="v03")
                            out04 = self.api["tex_fn"](tex04, uv04, rast_t, lod=lod04, boundary_mode=boundary, backend="v04")

                        out03.backward(grad_t)
                        out04.backward(grad_t)

                        _check_forward(self, out04.detach().cpu().numpy(), out03.detach().cpu().numpy(), "v04_vs_v03.out")
                        _check_allclose_bwd(self, tex04.grad.detach().cpu().numpy(), tex03.grad.detach().cpu().numpy(), "v04_vs_v03.d_tex")
                        _check_allclose_bwd(self, uv04.grad.detach().cpu().numpy(), uv03.grad.detach().cpu().numpy(), "v04_vs_v03.d_uv")
                        if use_uv_da:
                            _check_allclose_bwd(self, da04.grad.detach().cpu().numpy(), da03.grad.detach().cpu().numpy(), "v04_vs_v03.d_uv_da")
                        else:
                            _check_allclose_bwd(self, lod04.grad.detach().cpu().numpy(), lod03.grad.detach().cpu().numpy(), "v04_vs_v03.d_lod")

    def test_temporal_plan_reuse_frozen_geometry(self):
        rng = np.random.default_rng(7)
        h, w, n = 96, 95, 512
        tex_a = torch.from_numpy(rng.uniform(0.0, 1.0, size=(3, h, w)).astype(np.float32)).to("npu")
        tex_b = torch.from_numpy(rng.uniform(0.0, 1.0, size=(3, h, w)).astype(np.float32)).to("npu")
        uv = torch.from_numpy(rng.uniform(0.0, 1.0, size=(2, n)).astype(np.float32)).to("npu")
        lod = torch.from_numpy(rng.uniform(0.0, 2.5, size=(n,)).astype(np.float32)).to("npu")
        cov = torch.ones((n,), device="npu", dtype=torch.int32)
        grad_out = torch.from_numpy(rng.uniform(-1.0, 1.0, size=(3, n)).astype(np.float32)).to("npu")

        cache = self.api["create_cache"]((h, w), n, tex_a.device, boundary_mode="wrap", frozen_geometry=True)
        pyr_a = self.api["build"](tex_a)
        _ = self.api["fwd"](pyr_a, (h, w), uv, cov, lod=lod, backend="v04", plan_cache=cache, frozen_geometry=True)
        self.assertTrue(cache.valid)

        # Update texture only, reuse cached Postman CSR without re-binning
        pyr_b = self.api["build"](tex_b)
        out_reused = self.api["fwd"](pyr_b, (h, w), uv, cov, lod=lod, backend="v04", plan_cache=cache, frozen_geometry=True)
        dl_reused, duv_reused, dlod_reused, _ = self.api["bwd"](
            pyr_b, (h, w), uv, cov, grad_out, lod=lod, backend="v04", plan_cache=cache
        )

        # Fresh plan on tex_b must match bit-identically
        out_fresh = self.api["fwd"](pyr_b, (h, w), uv, cov, lod=lod, backend="v04")
        dl_fresh, duv_fresh, dlod_fresh, _ = self.api["bwd"](
            pyr_b, (h, w), uv, cov, grad_out, lod=lod, backend="v04"
        )
        self.assertTrue(torch.equal(out_reused, out_fresh))
        self.assertTrue(torch.equal(dl_reused, dl_fresh))
        self.assertTrue(torch.equal(duv_reused, duv_fresh))
        self.assertTrue(torch.equal(dlod_reused, dlod_fresh))

    def test_hybrid_autopilot_npugraph(self):
        dr = self.api["dr"]
        h, w = 64, 64
        n = h * w
        ys, xs = torch.meshgrid(
            torch.linspace(0.05, 0.95, h, device="npu"),
            torch.linspace(0.05, 0.95, w, device="npu"),
            indexing="ij",
        )
        uv = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=0).contiguous()
        rast = torch.zeros((4, n), device="npu", dtype=torch.float32)
        rast[3] = 1.0
        lod = torch.full((n,), 0.5, device="npu", dtype=torch.float32)
        target = torch.full((3, n), 0.75, device="npu", dtype=torch.float32)

        for frozen in (False, True):
            with self.subTest(frozen_geometry=frozen):
                tex_param = torch.nn.Parameter(torch.full((3, h, w), 0.25, device="npu", dtype=torch.float32))
                plan_cache = self.api["create_cache"](
                    (h, w), n, tex_param.device, boundary_mode="wrap", frozen_geometry=frozen
                )
                if frozen:
                    # Pre-populate Postman plan once before NPUGraph capture
                    with torch.no_grad():
                        _ = self.api["tex_fn"](
                            tex_param, uv, rast, lod=lod, backend="v04",
                            plan_cache=plan_cache, frozen_geometry=True,
                        )
                opt = torch.optim.Adam([tex_param], lr=0.05)

                def loss_fn():
                    pred = self.api["tex_fn"](
                        tex_param,
                        uv,
                        rast,
                        lod=lod,
                        backend="v04",
                        plan_cache=plan_cache,
                        frozen_geometry=frozen,
                    )
                    return torch.mean((pred - target) ** 2)

                step_fn = dr.hybrid_autopilot(loss_fn, opt, warmup=2, plan_cache=plan_cache)
                losses = []
                try:
                    for _ in range(10):
                        val = step_fn()
                        losses.append(float(val.item()))
                finally:
                    step_fn.release()
                self.assertTrue(all(np.isfinite(losses)))
                self.assertLess(losses[-1], losses[0])


def run_benchmark(warmup: int = 3, iters: int = 10):
    if not _npu_available():
        raise SystemExit("MIPMAP_NPU_UNAVAILABLE: cannot run benchmark without NPU")
    api = _import_api()
    if api is None:
        raise SystemExit("MIPMAP_NPU_UNAVAILABLE: compiled extension missing")

    h, w = 512, 512
    configs = [
        ("256x256x16", 256 * 256 * 16),
        ("512x512x8", 512 * 512 * 8),
        ("512x512x1", 512 * 512),
    ]
    rng = np.random.default_rng(1234)
    tex_base = torch.from_numpy(rng.uniform(0.0, 1.0, size=(3, h, w)).astype(np.float32)).to("npu")

    print("=== ascend-diffrast Trilinear A/B Benchmark (Ascend 910C) ===")
    for label, n in configs:
        uv = torch.from_numpy(rng.uniform(0.0, 1.0, size=(2, n)).astype(np.float32)).to("npu")
        lod = torch.from_numpy(rng.uniform(0.0, 4.5, size=(n,)).astype(np.float32)).to("npu")
        cov = torch.ones((n,), device="npu", dtype=torch.int32)
        grad_out = torch.from_numpy(rng.uniform(-1.0, 1.0, size=(3, n)).astype(np.float32)).to("npu")
        pyr = api["build"](tex_base)

        def bench_mode(mode_name: str, backend: str, frozen: bool):
            cache = api["create_cache"]((h, w), n, tex_base.device, frozen_geometry=frozen) if backend == "v04" else None
            if frozen and cache is not None:
                _ = api["fwd"](pyr, (h, w), uv, cov, lod=lod, backend="v04", plan_cache=cache, frozen_geometry=True)

            fwd_ms, bwd_ms = [], []
            for i in range(warmup + iters):
                torch.npu.synchronize()
                t0 = time.perf_counter()
                _ = api["fwd"](pyr, (h, w), uv, cov, lod=lod, backend=backend, plan_cache=cache, frozen_geometry=frozen)
                torch.npu.synchronize()
                t1 = time.perf_counter()
                _ = api["bwd"](pyr, (h, w), uv, cov, grad_out, lod=lod, backend=backend, plan_cache=cache)
                torch.npu.synchronize()
                t2 = time.perf_counter()
                if i >= warmup:
                    fwd_ms.append((t1 - t0) * 1000.0)
                    bwd_ms.append((t2 - t1) * 1000.0)
            mf = statistics.median(fwd_ms)
            mb = statistics.median(bwd_ms)
            print(f"{label:12s} | {mode_name:18s} | Fwd={mf:7.2f} ms | Bwd={mb:7.2f} ms | Total={mf + mb:7.2f} ms")
            return mf, mb

        f3, b3 = bench_mode("v03", "v03", False)
        f4, b4 = bench_mode("v04", "v04", False)
        f4f, b4f = bench_mode("v04+frozen_geom", "v04", True)
        print(
            f"{label:12s} | speedup v04/v03    | Fwd={f3 / max(f4, 1e-6):6.2f}x   | "
            f"Bwd={b3 / max(b4, 1e-6):6.2f}x   | Total={(f3 + b3) / max(f4 + b4, 1e-6):6.2f}x"
        )
        print(
            f"{label:12s} | speedup frozen/v03 | Fwd={f3 / max(f4f, 1e-6):6.2f}x   | "
            f"Bwd={b3 / max(b4f, 1e-6):6.2f}x   | Total={(f3 + b3) / max(f4f + b4f, 1e-6):6.2f}x"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true", help="Run A/B benchmark on NPU")
    args, remaining = parser.parse_known_args()
    if args.bench:
        run_benchmark()
    else:
        unittest.main(argv=[sys.argv[0]] + remaining)
