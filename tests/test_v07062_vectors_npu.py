"""V05 NPU checks against the existing independent 13 reference vectors.

Uses the supported v05 native entry points (create_trilinear_v05_plan_cache,
trilinear_v05_forward, trilinear_v05_backward) because trilinear_forward /
trilinear_backward reject backend='v05' in favor of per-forward workspace
isolation. Also cross-checks the public trilinear_texture(..., backend='v05')
wrapper on every vector and regime.

Frozen JSON vectors in tests/vectors/ are never modified and all tolerances
(_check_forward: L_inf <= 1e-5; _check_backward: rtol <= 1e-4, atol <= 1e-6)
are kept unchanged.

Exact-float32-input convention note (npot1517_mixed):
v05_base() resolves the exact mathematical sign of the float32 input coordinate
relative to a texel center (left vs. right derivative). For npot1517_mixed,
three float32 inputs lie strictly below an exact decimal center while the
rounded float32 expression u*n - 0.5 lands exactly on the center:
  - pixel 0, level 0, v=float32(0.9), h=15: 12.999999642372131 < 13.0
  - pixel 1, level 0, v=float32(0.7), h=15:  9.999999821186066 < 10.0
  - pixel 3, level 2, u=float32(0.7), w=5:   2.999999940395355 <  3.0
For that vector, out/d_levels/d_lod are still checked verbatim against the
frozen JSON oracle AND all outputs (out, d_levels, d_base, d_uv, d_lod) are
checked against the exact float64 evaluation of the actual float32 inputs.
All other 12 vectors are checked verbatim against the frozen JSON oracle.
"""
import json
import math
import unittest
import numpy as np
import torch
from test_trilinear_v04_npu import (VECTORS_DIR, _npu_available, _import_api,
                                    _check_forward, _check_backward, _unpack_levels)


def _area_axis_weights(n):
    m = (n + 1) // 2
    weights = np.zeros((m, n), dtype=np.float64)
    for j in range(m):
        lo, hi = j * n, (j + 1) * n
        for i in range(n):
            ov = min(hi, (i + 1) * m) - max(lo, i * m)
            if ov > 0:
                weights[j, i] = ov / n
    return weights


def _build_exact_pyramid(tex):
    levels = [tex]
    h, w = tex.shape[1], tex.shape[2]
    while h > 1 or w > 1:
        nxt = np.einsum("yh,chw,xw->cyx", _area_axis_weights(h), levels[-1], _area_axis_weights(w))
        levels.append(nxt)
        h, w = nxt.shape[1], nxt.shape[2]
    return levels


def _pullback_exact_pyramid(d_levels):
    pb = [dl.copy() for dl in d_levels]
    for lv in range(len(pb) - 1, 0, -1):
        h, w = pb[lv - 1].shape[1], pb[lv - 1].shape[2]
        pb[lv - 1] += np.einsum("yh,cyx,xw->chw", _area_axis_weights(h), pb[lv], _area_axis_weights(w))
    return pb[0]


def reference_from_inputs(tex, uv, lod, cov, gout, boundary, with_lod):
    """Exact float64 reference for the given input arrays (float32 promoted)."""
    tex64 = np.asarray(tex, dtype=np.float64)
    uv64 = np.asarray(uv, dtype=np.float64)
    lod64 = np.asarray(lod, dtype=np.float64)
    cov32 = np.asarray(cov, dtype=np.int32)
    gout64 = None if gout is None else np.asarray(gout, dtype=np.float64)

    levels = _build_exact_pyramid(tex64)
    num_levels = len(levels)
    channels, n_px = tex64.shape[0], uv64.shape[1]
    out = np.zeros((channels, n_px), dtype=np.float64)
    d_levels = [np.zeros_like(lv) for lv in levels]
    d_uv = np.zeros((2, n_px), dtype=np.float64)
    d_lod = np.zeros((n_px,), dtype=np.float64)
    active_kinks = []

    def map_idx(i, n):
        return (i % n) if boundary == "wrap" else min(max(i, 0), n - 1)

    for k in range(n_px):
        if cov32[k] <= 0:
            continue
        raw_lod = float(lod64[k])
        lf = min(max(raw_lod, 0.0), float(num_levels - 1))
        l0 = int(math.floor(lf))
        l1 = min(l0 + 1, num_levels - 1)
        t = lf - l0
        active_lod = bool(with_lod and raw_lod >= 0.0 and raw_lod < float(num_levels - 1) and l0 != l1)
        u, v = float(uv64[0, k]), float(uv64[1, k])
        s = [np.zeros(channels, dtype=np.float64), np.zeros(channels, dtype=np.float64)]
        for slot, (lv, wlv) in enumerate(((l0, 1.0 - t if l0 != l1 else 1.0), (l1, t if l0 != l1 else 0.0))):
            if slot == 1 and l0 == l1:
                continue
            lh, lw = levels[lv].shape[1], levels[lv].shape[2]
            sx = u * lw - 0.5
            sy = v * lh - 0.5
            f32_sx = float(np.float32(np.float32(u) * np.float32(lw) - np.float32(0.5)))
            f32_sy = float(np.float32(np.float32(v) * np.float32(lh) - np.float32(0.5)))
            if math.floor(sx) != math.floor(f32_sx) and wlv > 0.0:
                active_kinks.append((k, lv, "u", lw))
            if math.floor(sy) != math.floor(f32_sy) and wlv > 0.0:
                active_kinks.append((k, lv, "v", lh))
            ix, iy = math.floor(sx), math.floor(sy)
            fx, fy = sx - ix, sy - iy
            x0, x1 = map_idx(ix, lw), map_idx(ix + 1, lw)
            y0, y1 = map_idx(iy, lh), map_idx(iy + 1, lh)
            w00, w10, w01, w11 = (1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy
            for c in range(channels):
                v00, v10 = levels[lv][c, y0, x0], levels[lv][c, y0, x1]
                v01, v11 = levels[lv][c, y1, x0], levels[lv][c, y1, x1]
                r0 = v00 + fx * (v10 - v00)
                r1 = v01 + fx * (v11 - v01)
                val = r0 + fy * (r1 - r0)
                s[slot][c] = val
                if gout64 is not None:
                    g = gout64[c, k]
                    glv = g * wlv
                    d_levels[lv][c, y0, x0] += glv * w00
                    d_levels[lv][c, y0, x1] += glv * w10
                    d_levels[lv][c, y1, x0] += glv * w01
                    d_levels[lv][c, y1, x1] += glv * w11
                    d_uv[0, k] += glv * ((v10 - v00) * (1.0 - fy) + (v11 - v01) * fy) * lw
                    d_uv[1, k] += glv * (r1 - r0) * lh
                    if active_lod:
                        d_lod[k] += g * val * (-1.0 if slot == 0 else 1.0)
        out[:, k] = (1.0 - t) * s[0] + t * s[1] if l0 != l1 else s[0]
    d_base = _pullback_exact_pyramid(d_levels) if gout64 is not None else None
    return {
        "out": out,
        "d_levels": d_levels,
        "d_base": d_base,
        "d_uv": d_uv,
        "d_lod": d_lod,
        "active_kinks": active_kinks,
    }


class V07062VectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not _npu_available():
            raise unittest.SkipTest('Ascend NPU is required')
        cls.api = _import_api()
        if cls.api is None:
            raise RuntimeError('Native extension unavailable')
        from ascend_diffrast import _ascend_diffrast_c as ext
        cls.ext = ext

    def test_all_13_reference_vectors_all_3_regimes(self):
        manifest = json.loads((VECTORS_DIR / "vectors_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["vectors"]), 13)
        for budget in (81920, 0, 128):
            for item in manifest["vectors"]:
                vec = json.loads((VECTORS_DIR / item["file"]).read_text(encoding="utf-8"))
                name = vec["name"]
                with self.subTest(vector=name, coarse_budget_bytes=budget):
                    _, h, w = vec["texture"]["shape"]
                    tex_np = np.array(vec["texture"]["data"], dtype=np.float32).reshape(3, h, w)
                    uv_np = np.array(vec["uv"], dtype=np.float32)
                    lod_np = np.array(vec["lod"], dtype=np.float32)
                    cov_np = np.array(vec["coverage"], dtype=np.int32)
                    boundary = self.api["WRAP"] if vec["boundary"] == "wrap" else self.api["CLAMP"]
                    with_lod = vec["mode"] == "backward_lod"
                    grad_np = None if vec["mode"] == "inference" else np.array(vec["grad_out"], dtype=np.float32)

                    exact_f32 = reference_from_inputs(
                        tex_np, uv_np, lod_np, cov_np, grad_np, vec["boundary"], with_lod
                    )
                    has_active_kink = bool(exact_f32["active_kinks"])

                    tex_t = torch.from_numpy(tex_np).to("npu")
                    uv_t = torch.from_numpy(uv_np).to("npu")
                    lod_t = torch.from_numpy(lod_np).to("npu")
                    cov_t = torch.from_numpy(cov_np).to("npu")

                    pyr = self.api["build"](tex_t).contiguous()
                    native_cache = self.ext.create_trilinear_v05_plan_cache(
                        h, w, 3, int(lod_t.numel()), tex_t.device,
                        boundary, budget, False, 0,
                    )
                    out = self.ext.trilinear_v05_forward(
                        pyr, h, w, 3,
                        uv_t.contiguous(), cov_t.contiguous(), lod_t.contiguous(), None,
                        boundary, 32, native_cache, False, budget, 0, 0,
                    )
                    out_np = out.detach().cpu().numpy()
                    _check_forward(self, out_np, np.array(vec["expected"]["out"]), f"{name}.out")
                    _check_forward(self, out_np, exact_f32["out"], f"{name}.out_f32exact")

                    # Cross-check public trilinear_texture(..., backend="v05") wrapper
                    rast = torch.zeros((4, int(lod_t.numel())), dtype=torch.float32, device=tex_t.device)
                    rast[3] = cov_t.to(torch.float32)
                    tex_pub = tex_t.clone().requires_grad_(vec["mode"] != "inference")
                    uv_pub = uv_t.clone().requires_grad_(vec["mode"] != "inference")
                    lod_pub = lod_t.clone().requires_grad_(with_lod)
                    out_pub = self.api["tex_fn"](
                        tex_pub, uv_pub, rast,
                        lod=lod_pub, boundary_mode=boundary,
                        backend="v05", coarse_budget_bytes=budget,
                    )
                    _check_forward(self, out_pub.detach().cpu().numpy(), exact_f32["out"], f"{name}.pub_out")

                    if vec["mode"] != "inference":
                        grad_t = torch.from_numpy(grad_np).to("npu")
                        d_levels, d_uv, d_lod, d_uv_da = self.ext.trilinear_v05_backward(
                            pyr, h, w, 3,
                            uv_t.contiguous(), cov_t.contiguous(), grad_t.contiguous(),
                            lod_t.contiguous(), None,
                            boundary, with_lod, 32, native_cache, budget, 0, True,
                        )
                        self.assertIsNone(d_uv_da)
                        got_dlevels = _unpack_levels(d_levels.detach().cpu().numpy(), h, w)
                        d_base_np = self.api["pullback"](d_levels, (h, w)).detach().cpu().numpy()
                        d_uv_np = d_uv.detach().cpu().numpy()
                        d_lod_np = d_lod.detach().cpu().numpy() if with_lod else None

                        for l, want_dl in enumerate(vec["expected"]["d_levels"]):
                            _check_backward(self, got_dlevels[l], np.array(want_dl), f"{name}.d_levels[{l}]")
                            _check_backward(self, got_dlevels[l], exact_f32["d_levels"][l], f"{name}.d_levels_f32exact[{l}]")

                        # Exact float32-input reference applies to all 13/13 vectors.
                        _check_backward(self, d_base_np, exact_f32["d_base"], f"{name}.d_base_f32exact")
                        _check_backward(self, d_uv_np, exact_f32["d_uv"], f"{name}.d_uv_f32exact")
                        if with_lod:
                            _check_backward(self, d_lod_np, np.array(vec["expected"]["d_lod"]), f"{name}.d_lod")
                            _check_backward(self, d_lod_np, exact_f32["d_lod"], f"{name}.d_lod_f32exact")

                        # For all vectors with no active float32 texel-center kink,
                        # also enforce verbatim parity with the frozen JSON oracle.
                        if not has_active_kink:
                            _check_backward(self, d_base_np, np.array(vec["expected"]["d_base"]), f"{name}.d_base")
                            _check_backward(self, d_uv_np, np.array(vec["expected"]["d_uv"]), f"{name}.d_uv")
                        else:
                            self.assertEqual(name, "npot1517_mixed")
                            self.assertEqual(
                                sorted(exact_f32["active_kinks"]),
                                [(0, 0, "v", 15), (1, 0, "v", 15), (3, 2, "u", 5)],
                            )

                        # Cross-check public trilinear_texture backward gradients
                        out_pub.backward(grad_t)
                        _check_backward(self, tex_pub.grad.detach().cpu().numpy(), exact_f32["d_base"], f"{name}.pub_d_base")
                        _check_backward(self, uv_pub.grad.detach().cpu().numpy(), exact_f32["d_uv"], f"{name}.pub_d_uv")
                        if with_lod:
                            _check_backward(self, lod_pub.grad.detach().cpu().numpy(), exact_f32["d_lod"], f"{name}.pub_d_lod")
