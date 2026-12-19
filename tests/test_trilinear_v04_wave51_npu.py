"""Wave 5.1 live NPU regressions for cache ownership, streams and graph parity.

Prepared only in the offline Wave 5.1 change.  Run inside the approved NPU
preflight; a missing NPU is an explicit skip that strict preflight rejects.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import pathlib
import unittest

import numpy as np
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:  # pragma: no cover
    torch_npu = None

try:
    import ascend_diffrast as dr
    from ascend_diffrast import _ascend_diffrast_c as _C
except Exception:  # pragma: no cover
    dr = None
    _C = None


ROOT = pathlib.Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
if str(BENCH) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(BENCH))
import wave5_ab  # noqa: E402


def _close(testcase, got, want, label, *, atol=2e-5, rtol=1e-4):
    testcase.assertTrue(torch.isfinite(got).all().item(), f"{label}: non-finite")
    torch.testing.assert_close(got.detach().cpu(), want.detach().cpu(), atol=atol, rtol=rtol, msg=label)


@unittest.skipUnless(torch is not None and torch_npu is not None and torch.npu.is_available()
                     and dr is not None and _C is not None,
                     "MIPMAP_NPU_UNAVAILABLE: Wave 5.1 NPU regression requires real NPU and compiled extension")
class TrilinearV04Wave51NpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("npu:0")
        torch.npu.set_device(cls.device)
        torch.set_num_threads(1)

    def _inputs(self, h=32, w=32, n=64, seed=51):
        rng = np.random.default_rng(seed)
        tex = torch.from_numpy(rng.uniform(0.1, 0.9, size=(3, h, w)).astype(np.float32)).to(self.device)
        uv = torch.from_numpy(rng.uniform(0.05, 0.95, size=(2, n)).astype(np.float32)).to(self.device)
        ids = torch.ones((n,), dtype=torch.int32, device=self.device)
        lod = torch.linspace(0.25, 3.0, n, device=self.device, dtype=torch.float32)
        uv_da = torch.full((4, n), 0.05, device=self.device, dtype=torch.float32)
        grad = torch.from_numpy(rng.uniform(-1.0, 1.0, size=(3, n)).astype(np.float32)).to(self.device)
        return tex, uv, ids, lod, uv_da, grad

    def _cache(self, h=32, w=32, n=64, *, frozen=True):
        return dr.create_trilinear_plan_cache(
            (h, w), n, self.device, boundary_mode="wrap", frozen_geometry=frozen
        )

    def _fresh_forward(self, pyr, h, w, uv, ids, lod=None, uv_da=None):
        return dr.trilinear_forward(
            pyr, (h, w), uv, ids, lod=lod, uv_da=uv_da, backend="v04", frozen_geometry=False
        )

    def _fresh_backward(self, pyr, h, w, uv, ids, grad, lod=None, uv_da=None):
        return dr.trilinear_backward(
            pyr, (h, w), uv, ids, grad, lod=lod, uv_da=uv_da, backend="v04",
            with_lod=lod is not None,
        )

    def _capture_forward_backward(self, cache, tex, uv, ids, lod, grad_out, *, stream, build_pyramid=False):
        graph = torch.npu.NPUGraph()
        lease = cache.claim_for_graph(graph)
        with torch.npu.stream(stream):
            with lease.capture():
                graph.capture_begin()
                try:
                    pyr = dr.build_mipmap_pyramid(tex) if build_pyramid else self._pyramid
                    out = dr.trilinear_forward(
                        pyr, (32, 32), uv, ids, lod=lod, backend="v04",
                        plan_cache=cache, frozen_geometry=True,
                    )
                    d_levels, d_uv, d_lod, _ = dr.trilinear_backward(
                        pyr, (32, 32), uv, ids, grad_out, lod=lod, backend="v04",
                        plan_cache=cache, with_lod=True,
                    )
                except BaseException:
                    try:
                        graph.capture_end()
                    except Exception:
                        pass
                    raise
                graph.capture_end()
        torch.npu.synchronize()
        return graph, lease, out, d_levels, d_uv, d_lod

    def test_cache_invalidates_uv_lod_uv_da_tri_id_changes(self):
        h, w, n = 32, 32, 64
        tex, uv, ids, lod, uv_da, _ = self._inputs(h, w, n)
        pyr = dr.build_mipmap_pyramid(tex)
        cache = self._cache(h, w, n)

        for mutation in ("uv", "lod", "tri_id", "uv_da"):
            with self.subTest(mutation=mutation):
                if mutation == "uv_da":
                    got = dr.trilinear_forward(
                        pyr, (h, w), uv, ids, uv_da=uv_da, backend="v04",
                        plan_cache=cache, frozen_geometry=True,
                    )
                    want = self._fresh_forward(pyr, h, w, uv, ids, uv_da=uv_da)
                    _close(self, got, want, "initial uv_da")
                    uv_da.add_(0.02)
                    got = dr.trilinear_forward(
                        pyr, (h, w), uv, ids, uv_da=uv_da, backend="v04",
                        plan_cache=cache, frozen_geometry=True,
                    )
                    want = self._fresh_forward(pyr, h, w, uv, ids, uv_da=uv_da)
                else:
                    if mutation == "uv":
                        uv.add_(0.01)
                    elif mutation == "lod":
                        lod.add_(0.25)
                    else:
                        ids.fill_(2)
                    got = dr.trilinear_forward(
                        pyr, (h, w), uv, ids, lod=lod, backend="v04",
                        plan_cache=cache, frozen_geometry=True,
                    )
                    want = self._fresh_forward(pyr, h, w, uv, ids, lod=lod)
                _close(self, got, want, mutation)
        cache.invalidate()
        got = dr.trilinear_forward(
            pyr, (h, w), uv, ids, lod=lod, backend="v04", plan_cache=cache, frozen_geometry=True
        )
        _close(self, got, self._fresh_forward(pyr, h, w, uv, ids, lod=lod), "explicit invalidation")

    def test_multiple_inflight_forward_backward_operations(self):
        h, w, n = 32, 32, 64
        tex, uv_a, ids, lod_a, _, grad = self._inputs(h, w, n, seed=61)
        uv_b = (uv_a + 0.05).contiguous()
        lod_b = (lod_a + 0.4).contiguous()
        pyr = dr.build_mipmap_pyramid(tex)
        cache = self._cache(h, w, n)

        out_a = dr.trilinear_forward(pyr, (h, w), uv_a, ids, lod=lod_a, backend="v04",
                                     plan_cache=cache, frozen_geometry=True)
        bwd_a = dr.trilinear_backward(pyr, (h, w), uv_a, ids, grad, lod=lod_a, backend="v04",
                                      plan_cache=cache, with_lod=True)
        out_b = dr.trilinear_forward(pyr, (h, w), uv_b, ids, lod=lod_b, backend="v04",
                                     plan_cache=cache, frozen_geometry=True)
        bwd_b = dr.trilinear_backward(pyr, (h, w), uv_b, ids, grad, lod=lod_b, backend="v04",
                                      plan_cache=cache, with_lod=True)
        torch.npu.synchronize()

        _close(self, out_a, self._fresh_forward(pyr, h, w, uv_a, ids, lod=lod_a), "out_a")
        _close(self, out_b, self._fresh_forward(pyr, h, w, uv_b, ids, lod=lod_b), "out_b")
        for got, want, label in zip(bwd_a, self._fresh_backward(pyr, h, w, uv_a, ids, grad, lod=lod_a),
                                    ("a.d_levels", "a.d_uv", "a.d_lod")):
            _close(self, got, want, label)
        for got, want, label in zip(bwd_b, self._fresh_backward(pyr, h, w, uv_b, ids, grad, lod=lod_b),
                                    ("b.d_levels", "b.d_uv", "b.d_lod")):
            _close(self, got, want, label)

    def test_cache_shared_between_streams(self):
        h, w, n = 32, 32, 64
        tex, uv, ids, lod, _, grad = self._inputs(h, w, n, seed=71)
        pyr = dr.build_mipmap_pyramid(tex)
        cache = self._cache(h, w, n)
        expected_out = self._fresh_forward(pyr, h, w, uv, ids, lod=lod)
        expected_bwd = self._fresh_backward(pyr, h, w, uv, ids, grad, lod=lod)
        torch.npu.synchronize()

        def run_worker():
            stream = torch.npu.Stream()
            with torch.npu.stream(stream):
                out = dr.trilinear_forward(pyr, (h, w), uv, ids, lod=lod, backend="v04",
                                           plan_cache=cache, frozen_geometry=True)
                bwd = dr.trilinear_backward(pyr, (h, w), uv, ids, grad, lod=lod, backend="v04",
                                            plan_cache=cache, with_lod=True)
                stream.synchronize()
                return out.cpu(), tuple(x.cpu() for x in bwd[:3])

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: run_worker(), range(2)))
        for out, bwd in results:
            _close(self, out, expected_out, "shared-cache output")
            for got, want, label in zip(bwd, expected_bwd[:3], ("d_levels", "d_uv", "d_lod")):
                _close(self, got, want, f"shared-cache {label}")

    def test_multiple_graphs_same_stream_are_rejected(self):
        h, w, n = 32, 32, 64
        tex, uv, ids, lod, _, grad = self._inputs(h, w, n, seed=81)
        pyr = dr.build_mipmap_pyramid(tex)
        cache = self._cache(h, w, n)
        eager = dr.trilinear_forward(pyr, (h, w), uv, ids, lod=lod, backend="v04",
                                     plan_cache=cache, frozen_geometry=True)
        torch.npu.synchronize()
        self._pyramid = pyr
        stream = torch.npu.Stream()
        graph1, lease1, out, d_levels, d_uv, d_lod = self._capture_forward_backward(
            cache, tex, uv, ids, lod, grad, stream=stream
        )
        try:
            graph2 = torch.npu.NPUGraph()
            with self.assertRaisesRegex(RuntimeError, "GRAPH_OWNED"):
                cache.claim_for_graph(graph2)
            lease1.replay()
            torch.npu.synchronize()
            _close(self, out, eager, "graph1 output")
        finally:
            lease1.reset()

    def test_captured_workspace_cannot_be_overwritten_eager_or_native(self):
        h, w, n = 32, 32, 64
        tex, uv, ids, lod, _, grad = self._inputs(h, w, n, seed=91)
        pyr = dr.build_mipmap_pyramid(tex)
        cache = self._cache(h, w, n)
        with torch.no_grad():
            dr.trilinear_forward(pyr, (h, w), uv, ids, lod=lod, backend="v04",
                                 plan_cache=cache, frozen_geometry=True)
        torch.npu.synchronize()
        self._pyramid = pyr
        stream = torch.npu.Stream()
        graph, lease, *_ = self._capture_forward_backward(cache, tex, uv, ids, lod, grad, stream=stream)
        try:
            with self.assertRaisesRegex(RuntimeError, "GRAPH_OWNED"):
                dr.trilinear_forward(pyr, (h, w), uv, ids, lod=lod, backend="v04",
                                     plan_cache=cache, frozen_geometry=True)
            with self.assertRaisesRegex(RuntimeError, "GRAPH_OWNED"):
                cache.invalidate()
            with self.assertRaisesRegex(RuntimeError, "GRAPH_OWNED"):
                cache._native.invalidate()
            with self.assertRaisesRegex(RuntimeError, "GRAPH_OWNED"):
                _C.trilinear_v04_forward(
                    pyr.contiguous(), h, w, uv.contiguous(), ids.contiguous(), lod.contiguous(), None,
                    0, 32, cache._native, True, 81920, 0,
                )
        finally:
            lease.reset()

    def test_graph_replay_checks_geometry_but_allows_texture_change(self):
        h, w, n = 32, 32, 64
        tex, uv, ids, lod, _, grad = self._inputs(h, w, n, seed=101)
        cached = dr.create_trilinear_plan_cache((h, w), n, self.device, boundary_mode="wrap", frozen_geometry=True)
        with torch.no_grad():
            dr.build_mipmap_pyramid(tex)
            dr.trilinear_forward(dr.build_mipmap_pyramid(tex), (h, w), uv, ids, lod=lod,
                                 backend="v04", plan_cache=cached, frozen_geometry=True)
        torch.npu.synchronize()
        self._pyramid = dr.build_mipmap_pyramid(tex)
        stream = torch.npu.Stream()
        graph, lease, out, d_levels, d_uv, d_lod = self._capture_forward_backward(
            cached, tex, uv, ids, lod, grad, stream=stream, build_pyramid=True
        )
        try:
            tex.add_(0.1)
            torch.npu.synchronize()
            lease.replay()
            torch.npu.synchronize()
            fresh = self._fresh_forward(dr.build_mipmap_pyramid(tex), h, w, uv, ids, lod=lod)
            _close(self, out, fresh, "texture-only graph replay")
            uv.add_(0.01)
            with self.assertRaisesRegex(RuntimeError, "GRAPH_GEOMETRY_CHANGED"):
                lease.replay()
        finally:
            lease.reset()

    def test_numerical_parity_eager_vs_npugraph_texture_gradients_multistep(self):
        h, w, n = 32, 32, 64
        tex_init, uv, _, lod, _, _ = self._inputs(h, w, n, seed=111)
        rng = np.random.default_rng(112)
        rast = torch.zeros((4, n), dtype=torch.float32, device=self.device)
        rast[3] = 1.0
        target = torch.from_numpy(rng.uniform(0.0, 1.0, size=(3, n)).astype(np.float32)).to(self.device)
        eager_cache = self._cache(h, w, n)
        graph_cache = self._cache(h, w, n)
        with torch.no_grad():
            dr.trilinear_texture(tex_init, uv, rast, lod=lod, backend="v04",
                                 plan_cache=graph_cache, frozen_geometry=True)
        torch.npu.synchronize()

        p_ref = tex_init.clone().requires_grad_(True)
        p_graph = tex_init.clone().requires_grad_(True)
        opt_ref = torch.optim.SGD([p_ref], lr=0.01)
        opt_graph = torch.optim.SGD([p_graph], lr=0.01)

        def loss_fn():
            out = dr.trilinear_texture(
                p_graph, uv, rast, lod=lod, backend="v04",
                plan_cache=graph_cache, frozen_geometry=True,
            )
            return ((out - target) ** 2).mean()

        step = dr.hybrid_autopilot(loss_fn, opt_graph, warmup=2, plan_cache=graph_cache)
        try:
            for iteration in range(3):
                opt_ref.zero_grad(set_to_none=False)
                out_ref = dr.trilinear_texture(
                    p_ref, uv, rast, lod=lod, backend="v04",
                    plan_cache=eager_cache, frozen_geometry=True,
                )
                loss_ref = ((out_ref - target) ** 2).mean()
                loss_ref.backward()
                loss_graph = step()
                torch.npu.synchronize()
                _close(self, loss_graph, loss_ref.detach(), f"step {iteration} loss")
                _close(self, p_graph.grad, p_ref.grad, f"step {iteration} d_texture")
                opt_ref.step()
                _close(self, p_graph, p_ref, f"step {iteration} parameter")
        finally:
            step.release()

    def test_interpolate_trilinear_gradients_texture_vertex_uv_bary_lod(self):
        h, w, n = 32, 32, 32
        _, _, _, _, _, _ = self._inputs(h, w, n, seed=121)
        rng = np.random.default_rng(122)
        tex0 = torch.from_numpy(rng.uniform(0.1, 0.9, size=(3, h, w)).astype(np.float32)).to(self.device)
        vertex_uv0 = torch.from_numpy(rng.uniform(0.0, 1.0, size=(4, 2)).astype(np.float32)).to(self.device)
        rast0 = torch.zeros((4, n), dtype=torch.float32, device=self.device)
        rast0[0] = 0.2
        rast0[1] = 0.3
        rast0[3] = 1.0
        lod0 = torch.full((n,), 0.5, dtype=torch.float32, device=self.device)
        tri = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32, device=self.device)
        target = torch.from_numpy(rng.uniform(0.0, 1.0, size=(3, n)).astype(np.float32)).to(self.device)

        eager_cache = self._cache(h, w, n)
        graph_cache = self._cache(h, w, n)
        tex_ref = tex0.clone().requires_grad_(True)
        uv_ref = vertex_uv0.clone().requires_grad_(True)
        rast_ref = rast0.clone().requires_grad_(True)
        lod_ref = lod0.clone().requires_grad_(True)
        out_ref = dr.interpolate_trilinear(
            tex_ref, uv_ref, rast_ref, tri, lod=lod_ref, backend="v04",
            plan_cache=eager_cache, frozen_geometry=True,
        )
        loss_ref = ((out_ref - target) ** 2).mean()
        grads_ref = torch.autograd.grad(loss_ref, (tex_ref, uv_ref, rast_ref, lod_ref), retain_graph=False)

        tex_g = tex0.clone().requires_grad_(True)
        uv_g = vertex_uv0.clone().requires_grad_(True)
        rast_g = rast0.clone().requires_grad_(True)
        lod_g = lod0.clone().requires_grad_(True)
        with torch.no_grad():
            dr.interpolate_trilinear(
                tex_g, uv_g, rast_g, tri, lod=lod_g, backend="v04",
                plan_cache=graph_cache, frozen_geometry=True,
            )
        torch.npu.synchronize()
        optimizer = torch.optim.SGD([tex_g, uv_g, rast_g, lod_g], lr=1e-6)

        def loss_fn():
            out = dr.interpolate_trilinear(
                tex_g, uv_g, rast_g, tri, lod=lod_g, backend="v04",
                plan_cache=graph_cache, frozen_geometry=True,
            )
            return ((out - target) ** 2).mean()

        step = dr.hybrid_autopilot(loss_fn, optimizer, warmup=2, plan_cache=graph_cache)
        try:
            loss_graph = step()
            torch.npu.synchronize()
            _close(self, loss_graph, loss_ref.detach(), "interpolate loss")
            for got, want, label in zip(
                (tex_g.grad, uv_g.grad, rast_g.grad, lod_g.grad), grads_ref,
                ("d_texture", "d_vertex_uv", "d_bary", "d_lod"),
            ):
                _close(self, got, want, label)
            self.assertEqual(torch.count_nonzero(rast_g.grad[3]).item(), 0)
        finally:
            step.release()

    def test_uv_da_gradient_parity_graph(self):
        h, w, n = 32, 32, 64
        tex_init, uv, _, _, uv_da0, _ = self._inputs(h, w, n, seed=131)
        rng = np.random.default_rng(132)
        rast = torch.zeros((4, n), dtype=torch.float32, device=self.device)
        rast[3] = 1.0
        target = torch.from_numpy(rng.uniform(0.0, 1.0, size=(3, n)).astype(np.float32)).to(self.device)
        eager_cache = self._cache(h, w, n)
        graph_cache = self._cache(h, w, n)
        tex_ref = tex_init.clone().requires_grad_(True)
        da_ref = uv_da0.clone().requires_grad_(True)
        out_ref = dr.trilinear_texture(
            tex_ref, uv, rast, uv_da=da_ref, backend="v04",
            plan_cache=eager_cache, frozen_geometry=True,
        )
        loss_ref = ((out_ref - target) ** 2).mean()
        g_tex_ref, g_da_ref = torch.autograd.grad(loss_ref, (tex_ref, da_ref))

        tex_g = tex_init.clone().requires_grad_(True)
        da_g = uv_da0.clone().requires_grad_(True)
        with torch.no_grad():
            dr.trilinear_texture(tex_g, uv, rast, uv_da=da_g, backend="v04",
                                 plan_cache=graph_cache, frozen_geometry=True)
        torch.npu.synchronize()
        optimizer = torch.optim.SGD([tex_g, da_g], lr=1e-6)

        def loss_fn():
            out = dr.trilinear_texture(
                tex_g, uv, rast, uv_da=da_g, backend="v04",
                plan_cache=graph_cache, frozen_geometry=True,
            )
            return ((out - target) ** 2).mean()

        step = dr.hybrid_autopilot(loss_fn, optimizer, warmup=2, plan_cache=graph_cache)
        try:
            loss_graph = step()
            torch.npu.synchronize()
            _close(self, loss_graph, loss_ref.detach(), "uv_da loss")
            _close(self, tex_g.grad, g_tex_ref, "uv_da d_texture")
            _close(self, da_g.grad, g_da_ref, "uv_da gradient")
        finally:
            step.release()

    def test_s5_dynamic_multistep_parity_v04_vs_v03(self):
        scene_v03 = wave5_ab._build_scene("S5", "v03", False, self.device, torch, np, dr)
        scene_v04 = wave5_ab._build_scene("S5", "v04", False, self.device, torch, np, dr)
        logits_v03 = torch.tensor(scene_v03["init_logits"], device=self.device,
                                  dtype=torch.float32, requires_grad=True)
        logits_v04 = torch.tensor(scene_v04["init_logits"], device=self.device,
                                  dtype=torch.float32, requires_grad=True)
        opt_v03 = torch.optim.Adam([logits_v03], lr=0.02)
        opt_v04 = torch.optim.Adam([logits_v04], lr=0.02)
        for step_index in range(3):
            opt_v03.zero_grad(set_to_none=False)
            opt_v04.zero_grad(set_to_none=False)
            out_v03 = scene_v03["render"](torch.sigmoid(logits_v03), step_index)
            out_v04 = scene_v04["render"](torch.sigmoid(logits_v04), step_index)
            loss_v03 = ((out_v03 - scene_v03["target"]) ** 2).mean()
            loss_v04 = ((out_v04 - scene_v04["target"]) ** 2).mean()
            loss_v03.backward()
            loss_v04.backward()
            torch.npu.synchronize()
            _close(self, out_v04, out_v03, f"S5 step {step_index} output")
            _close(self, loss_v04, loss_v03, f"S5 step {step_index} loss")
            _close(self, logits_v04.grad, logits_v03.grad, f"S5 step {step_index} grad")
            opt_v03.step()
            opt_v04.step()


if __name__ == "__main__":
    unittest.main()
