"""Offline checks of ``ascend_diffrast.self_test()``.

The native Ascend C kernels cannot run on a CPU host, so this module verifies
the *logic* of the self test instead: it installs an independent, explicitly
looped implementation of the four low level operators as the native extension
and checks that ``self_test()`` accepts a faithful implementation and rejects
implementations with a controlled forward or backward defect.

The loop implementation is written from the documented contract of the
operators and shares no code with the vectorised float64 reference inside
``ascend_diffrast.selftest``, so the two also cross-check each other.

Passing these tests says nothing about the real Ascend kernels; that is the
job of the native qualification in V071-04.
"""
import importlib
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = ROOT / "python" / "ascend_diffrast"
PRIVATE_NAME = "ascend_diffrast_under_test"


def _load_package():
    """Load the real package sources under a private module name.

    ``ascend_diffrast.selftest`` resolves the native extension through a
    relative import at call time, so it must be loaded together with its own
    parent package. Older offline test modules register a bare stub under the
    name ``ascend_diffrast`` in ``sys.modules``; a plain ``import
    ascend_diffrast`` would hand this module that stub, which has neither
    ``_C`` nor ``NATIVE_EXTENSION_AVAILABLE``, and the outcome would then
    depend on the collection order instead of on the code under test. Loading
    the sources under a private name keeps this module self-contained and
    leaves ``sys.modules`` untouched for every other test module.
    """
    spec = importlib.util.spec_from_file_location(
        PRIVATE_NAME,
        PACKAGE_DIR / "__init__.py",
        submodule_search_locations=[str(PACKAGE_DIR)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[PRIVATE_NAME] = module
    spec.loader.exec_module(module)
    return module, importlib.import_module(PRIVATE_NAME + ".selftest")


dr, st = _load_package()

HEIGHT, WIDTH = st.RESOLUTION


def _pack(pos, tri, height, width):
    """Independent float64 packing of the screen-space triangle parameters."""
    va, vb, vc = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    qa, qb, qc = 1.0 / va[:, 3], 1.0 / vb[:, 3], 1.0 / vc[:, 3]
    ax = (va[:, 0] * qa + 1.0) * (width * 0.5)
    ay = (va[:, 1] * qa + 1.0) * (height * 0.5)
    bx = (vb[:, 0] * qb + 1.0) * (width * 0.5)
    by = (vb[:, 1] * qb + 1.0) * (height * 0.5)
    cx = (vc[:, 0] * qc + 1.0) * (width * 0.5)
    cy = (vc[:, 1] * qc + 1.0) * (height * 0.5)
    area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    usable = area.abs() > 1e-12
    safe = torch.where(usable, area, torch.ones_like(area))
    inverse = torch.where(usable, 1.0 / safe, torch.zeros_like(area))

    def top(x0, y0, x1, y1):
        dx = x1 - x0
        dy = y1 - y0
        return ((dy > 0.0) | ((dy == 0.0) & (dx < 0.0))).to(pos.dtype)

    return torch.stack(
        [
            ax, ay, bx, by, cx, cy, inverse, qa, qb, qc,
            va[:, 2] * qa, vb[:, 2] * qb, vc[:, 2] * qc,
            top(bx, by, cx, cy), top(cx, cy, ax, ay), top(ax, ay, bx, by),
        ],
        dim=-1,
    )


def _grid(height, width):
    ys = torch.arange(height, dtype=torch.float64) + 0.5
    xs = torch.arange(width, dtype=torch.float64) + 0.5
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return gx.reshape(-1), gy.reshape(-1)


def _scalar_rasterize_fwd(packed, gx, gy, height, width, enable_cull):
    rows = packed.tolist()
    gxs = gx.tolist()
    gys = gy.tolist()
    n = height * width
    out_u = [0.0] * n
    out_v = [0.0] * n
    out_z = [0.0] * n
    out_id = [0.0] * n
    for p in range(n):
        px = gxs[p]
        py = gys[p]
        best_z = 2.0
        best_u = 0.0
        best_v = 0.0
        best_id = 0.0
        for index, row in enumerate(rows):
            ax, ay, bx, by, cx, cy, inv = row[0], row[1], row[2], row[3], row[4], row[5], row[6]
            if inv == 0.0:
                continue
            e0 = (cx - bx) * (py - by) - (cy - by) * (px - bx)
            e1 = (ax - cx) * (py - cy) - (ay - cy) * (px - cx)
            e2 = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
            if not (
                (e0 > 0.0 or (e0 == 0.0 and row[13] > 0.5))
                and (e1 > 0.0 or (e1 == 0.0 and row[14] > 0.5))
                and (e2 > 0.0 or (e2 == 0.0 and row[15] > 0.5))
            ):
                continue
            b0 = e0 * inv
            b1 = e1 * inv
            b2 = e2 * inv
            zz = b0 * row[10] + b1 * row[11] + b2 * row[12]
            if zz < -1.0 - 1e-7 or zz > 1.0 + 1e-7 or not zz < best_z:
                continue
            w0 = b0 * row[7]
            w1 = b1 * row[8]
            w2 = b2 * row[9]
            total = w0 + w1 + w2
            best_z = zz
            best_u = w0 / total
            best_v = w1 / total
            best_id = float(index + 1)
        if best_id == 0.0:
            best_z = 0.0
        out_u[p] = best_u
        out_v[p] = best_v
        out_z[p] = best_z
        out_id[p] = best_id
    return torch.tensor([out_u, out_v, out_z, out_id], dtype=packed.dtype, device=packed.device)


def _scalar_rasterize_bwd(packed, gx, gy, rast, d_rast_uv, height, width):
    rows = packed.tolist()
    count = len(rows)
    n = height * width
    acc = [[0.0] * 16 for _ in range(count)]
    gxs = gx.tolist()
    gys = gy.tolist()
    us = rast[0].tolist()
    vs = rast[1].tolist()
    ids = rast[3].tolist()
    du = d_rast_uv[0].tolist()
    dv = d_rast_uv[1].tolist()
    for p in range(n):
        t = int(round(ids[p]))
        if t < 1 or t > count:
            continue
        row = rows[t - 1]
        ax, ay, bx, by, cx, cy, inv = row[0], row[1], row[2], row[3], row[4], row[5], row[6]
        qa, qb, qc = row[7], row[8], row[9]
        px = gxs[p]
        py = gys[p]
        b0 = ((cx - bx) * (py - by) - (cy - by) * (px - bx)) * inv
        b1 = ((ax - cx) * (py - cy) - (ay - cy) * (px - cx)) * inv
        b2 = ((bx - ax) * (py - ay) - (by - ay) * (px - ax)) * inv
        wsum = b0 * qa + b1 * qb + b2 * qc
        dw2 = -(us[p] * du[p] + vs[p] * dv[p]) / wsum
        dw0 = du[p] / wsum + dw2
        dw1 = dv[p] / wsum + dw2
        target = acc[t - 1]
        target[6] += dw0 * b0
        target[7] += dw1 * b1
        target[8] += dw2 * b2
        db0 = dw0 * qa
        db1 = dw1 * qb
        db2 = dw2 * qc
        dot = b0 * db0 + b1 * db1 + b2 * db2
        de0 = (db0 - dot) * inv
        de1 = (db1 - dot) * inv
        de2 = (db2 - dot) * inv
        target[0] += de1 * (py - cy) + de2 * (by - py)
        target[1] += de1 * (cx - px) + de2 * (px - bx)
        target[2] += de2 * (py - ay) + de0 * (cy - py)
        target[3] += de2 * (ax - px) + de0 * (px - cx)
        target[4] += de0 * (py - by) + de1 * (ay - py)
        target[5] += de0 * (bx - px) + de1 * (px - ax)
    return torch.tensor(acc, dtype=packed.dtype, device=packed.device)


def _scalar_interpolate_fwd(rast, tri_attr, height, width):
    rows = tri_attr.tolist()
    count = len(rows)
    n = height * width
    out = [[0.0] * n for _ in range(3)]
    us = rast[0].tolist()
    vs = rast[1].tolist()
    ids = rast[3].tolist()
    for p in range(n):
        t = int(round(ids[p]))
        if t < 1 or t > count:
            continue
        row = rows[t - 1]
        w2 = 1.0 - us[p] - vs[p]
        for c in range(3):
            out[c][p] = us[p] * row[c] + vs[p] * row[3 + c] + w2 * row[6 + c]
    return torch.tensor(out, dtype=tri_attr.dtype, device=tri_attr.device)


def _scalar_interpolate_bwd(rast, d_img, tri_attr, height, width):
    rows = tri_attr.tolist()
    count = len(rows)
    n = height * width
    acc = [[0.0] * 16 for _ in range(count)]
    du = [0.0] * n
    dv = [0.0] * n
    us = rast[0].tolist()
    vs = rast[1].tolist()
    ids = rast[3].tolist()
    grads = [d_img[c].tolist() for c in range(3)]
    for p in range(n):
        t = int(round(ids[p]))
        if t < 1 or t > count:
            continue
        row = rows[t - 1]
        w2 = 1.0 - us[p] - vs[p]
        sum_u = 0.0
        sum_v = 0.0
        target = acc[t - 1]
        for c in range(3):
            g = grads[c][p]
            target[c] += g * us[p]
            target[3 + c] += g * vs[p]
            target[6 + c] += g * w2
            sum_u += g * (row[c] - row[6 + c])
            sum_v += g * (row[3 + c] - row[6 + c])
        du[p] = sum_u
        dv[p] = sum_v
    return (
        torch.tensor(acc, dtype=tri_attr.dtype, device=tri_attr.device),
        torch.tensor([du, dv], dtype=tri_attr.dtype, device=tri_attr.device),
    )


class _StandInExtension:
    """Stand-in for ``_ascend_diffrast_c`` with optional injected defects."""

    def __init__(self, defects=()):
        self.defects = set(defects)

    def rasterize_fwd(self, packed, gx, gy, height, width, block_dim, enable_cull):
        out = _scalar_rasterize_fwd(packed, gx, gy, height, width, enable_cull)
        if "rasterize_forward" in self.defects:
            out[0] = out[0] * 1.001
        return out

    def rasterize_bwd(self, packed, gx, gy, rast, d_rast_uv, height, width, block_dim):
        out = _scalar_rasterize_bwd(packed, gx, gy, rast, d_rast_uv, height, width)
        if "rasterize_backward" in self.defects:
            out = out * 1.05
        if "rasterize_backward_small" in self.defects:
            out = out * 1.001
        return out

    def interpolate_fwd(self, rast, tri_attr, height, width, block_dim):
        out = _scalar_interpolate_fwd(rast, tri_attr, height, width)
        if "interpolate_forward" in self.defects:
            out = out + 1e-3
        return out

    def interpolate_bwd(self, rast, d_img, tri_attr, height, width, block_dim):
        d_attr, d_uv = _scalar_interpolate_bwd(rast, d_img, tri_attr, height, width)
        if "interpolate_backward" in self.defects:
            d_attr = d_attr * 1.05
        if "interpolate_backward_small" in self.defects:
            d_attr = d_attr * 1.001
        return d_attr, d_uv


class _BrokenExtension:
    """Stand-in whose forward pass raises, to exercise the error reporting."""

    def rasterize_fwd(self, packed, gx, gy, height, width, block_dim, enable_cull):
        raise RuntimeError("simulated kernel launch failure")


class _WrongShapeExtension(_StandInExtension):
    """Stand-in whose rasterize output carries one row too many."""

    def rasterize_fwd(self, packed, gx, gy, height, width, block_dim, enable_cull):
        out = super().rasterize_fwd(packed, gx, gy, height, width, block_dim, enable_cull)
        return torch.cat([out, torch.zeros_like(out[:1])], dim=0)


class _NonFiniteExtension(_StandInExtension):
    """Stand-in that writes a non-finite value into the rasterize output."""

    def __init__(self, value):
        super().__init__()
        self.value = value

    def rasterize_fwd(self, packed, gx, gy, height, width, block_dim, enable_cull):
        out = super().rasterize_fwd(packed, gx, gy, height, width, block_dim, enable_cull)
        out = out.clone()
        out[0, 0] = self.value
        return out


def _run_self_test(defects=(), **kwargs):
    with mock.patch.object(dr, "_C", _StandInExtension(defects)), mock.patch.object(
        dr, "NATIVE_EXTENSION_AVAILABLE", True
    ), dr._cpu_self_test_context():
        return dr.self_test(device="cpu", **kwargs)


class PackageLoadingTests(unittest.TestCase):
    """Guard against silently testing a stub instead of the real sources."""

    def test_the_real_package_sources_are_loaded(self):
        self.assertEqual(Path(dr.__file__).resolve(), (PACKAGE_DIR / "__init__.py").resolve())
        self.assertEqual(st.__name__, PRIVATE_NAME + ".selftest")
        self.assertIs(dr.self_test, st.self_test)
        self.assertTrue(hasattr(dr, "_C"))
        self.assertTrue(hasattr(dr, "NATIVE_EXTENSION_AVAILABLE"))

    def test_loading_leaves_the_public_module_name_untouched(self):
        # Other test modules rely on their own entry in sys.modules; loading
        # the real sources here must neither replace nor remove it.
        public = sys.modules.get("ascend_diffrast")
        self.assertEqual(dr.__name__, PRIVATE_NAME)
        self.assertIs(sys.modules.get(PRIVATE_NAME), dr)
        self.assertIsNot(public, dr)
        if public is not None:
            self.assertNotEqual(getattr(public, "__name__", None), PRIVATE_NAME)


class SceneTests(unittest.TestCase):
    def setUp(self):
        # The reference is evaluated on the float32 values the kernels receive.
        self.pos = torch.tensor(st.SCENE_POSITIONS, dtype=torch.float32).to(torch.float64)
        self.tri = torch.tensor(st.SCENE_TRIANGLES, dtype=torch.int64)
        self.attr = torch.tensor(st.SCENE_ATTRIBUTES, dtype=torch.float32).to(torch.float64)

    def test_resolution_is_accepted_by_the_native_guards(self):
        self.assertEqual((HEIGHT * WIDTH) % 64, 0)
        self.assertLessEqual(HEIGHT * WIDTH, 0x1FFFFFFF)
        self.assertLessEqual(self.tri.shape[0], 32)

    def test_both_triangles_are_visible(self):
        rast = st._reference_rasterize(self.pos, self.tri, HEIGHT, WIDTH)
        ids = set(rast[3].tolist())
        self.assertEqual(ids, {0.0, 1.0, 2.0})
        self.assertGreater(int((rast[3] > 0.5).sum()), 0)

    def test_scene_margin_is_admissible(self):
        margin = st._min_edge_margin(self.pos, self.tri, HEIGHT, WIDTH)
        self.assertGreater(margin, 1e-3)
        self.assertTrue(
            st._coverage_is_invariant(self.pos, self.tri, HEIGHT, WIDTH, st.FINITE_DIFFERENCE_EPS)
        )

    def test_reference_matches_the_loop_implementation(self):
        packed = _pack(self.pos, self.tri, HEIGHT, WIDTH)
        gx, gy = _grid(HEIGHT, WIDTH)
        loop = _scalar_rasterize_fwd(packed, gx, gy, HEIGHT, WIDTH, True)
        vector = st._reference_rasterize(self.pos, self.tri, HEIGHT, WIDTH)
        torch.testing.assert_close(vector, loop, atol=1e-12, rtol=0)

    def test_reference_backward_matches_finite_differences(self):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(0)
        noise = torch.rand((3, HEIGHT * WIDTH), generator=generator, dtype=torch.float32)
        grad_out = (
            torch.tensor(st.GRADIENT_BASE, dtype=torch.float32).unsqueeze(1)
            + st.GRADIENT_NOISE * noise
        ).to(torch.float64)
        rast = st._reference_rasterize(self.pos, self.tri, HEIGHT, WIDTH)
        g_pos, _ = st._reference_backward(
            self.pos, self.tri, self.attr, rast, grad_out, HEIGHT, WIDTH
        )
        fd = st._finite_difference(
            self.pos, self.tri, self.attr, grad_out, HEIGHT, WIDTH, st.FINITE_DIFFERENCE_EPS
        )
        metrics = st._backward_metrics(g_pos, fd)
        self.assertTrue(metrics["ok"], metrics)


class SelfTestTests(unittest.TestCase):
    def test_passes_with_a_faithful_implementation(self):
        report = _run_self_test()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["failures"], [])
        self.assertTrue(report["forward"]["ok"])
        self.assertTrue(report["backward"]["ok"])
        self.assertTrue(report["finite_difference"]["ok"])

    def test_rejects_a_rasterize_forward_defect(self):
        report = _run_self_test(("rasterize_forward",))
        self.assertFalse(report["ok"])
        self.assertFalse(report["forward"]["ok"])
        self.assertTrue(any("rasterize forward" in item for item in report["failures"]), report)

    def test_rejects_an_interpolate_forward_defect(self):
        report = _run_self_test(("interpolate_forward",))
        self.assertFalse(report["ok"])
        self.assertFalse(report["forward"]["ok"])
        self.assertTrue(any("interpolate forward" in item for item in report["failures"]), report)

    def test_rejects_a_position_backward_defect(self):
        report = _run_self_test(("rasterize_backward",))
        self.assertFalse(report["ok"])
        self.assertFalse(report["backward"]["pos"]["ok"])
        self.assertTrue(any("rasterize backward" in item for item in report["failures"]), report)

    def test_rejects_an_attribute_backward_defect(self):
        report = _run_self_test(("interpolate_backward",))
        self.assertFalse(report["ok"])
        self.assertFalse(report["backward"]["attr"]["ok"])
        self.assertTrue(any("interpolate backward" in item for item in report["failures"]), report)

    def test_detects_a_backward_defect_of_one_part_in_a_thousand(self):
        report = _run_self_test(("rasterize_backward_small",))
        self.assertFalse(report["ok"])
        self.assertFalse(report["backward"]["pos"]["ok"])

    def test_detects_a_small_attribute_backward_defect(self):
        report = _run_self_test(("interpolate_backward_small",))
        self.assertFalse(report["ok"])
        self.assertFalse(report["backward"]["attr"]["ok"])

    def test_gradient_is_well_conditioned(self):
        report = _run_self_test()
        self.assertGreater(report["min_abs_gradient"], 1e-2)
        self.assertGreater(report["min_edge_margin"], 1e-3)

    def test_reports_a_native_exception_instead_of_raising(self):
        with mock.patch.object(dr, "_C", _BrokenExtension()), mock.patch.object(
            dr, "NATIVE_EXTENSION_AVAILABLE", True
        ), dr._cpu_self_test_context():
            report = dr.self_test(device="cpu")
        self.assertFalse(report["ok"])
        self.assertIn("RuntimeError", report["error"])

    def test_requires_the_native_extension(self):
        with mock.patch.object(dr, "NATIVE_EXTENSION_AVAILABLE", False):
            with self.assertRaises(dr.NativeExtensionUnavailable):
                dr.self_test(device="cpu")

    def test_rejects_invalid_arguments(self):
        for kwargs in ({"block_dim": 0}, {"block_dim": 33}, {"block_dim": True}, {"seed": 1.5}):
            with self.assertRaises(ValueError):
                dr.self_test(device="cpu", **kwargs)

    def test_is_deterministic_for_a_fixed_seed(self):
        first = _run_self_test()
        second = _run_self_test()
        self.assertEqual(first, second)

    def test_seed_changes_the_upstream_gradient(self):
        first = _run_self_test()
        second = _run_self_test(seed=7)
        self.assertNotEqual(first, second)
        self.assertTrue(first["ok"] and second["ok"])

    def test_finite_difference_can_be_disabled(self):
        report = _run_self_test(check_finite_difference=False)
        self.assertTrue(report["ok"])
        self.assertEqual(report["finite_difference"], {"enabled": False})

    def test_wrong_output_shape_is_reported_not_raised(self):
        with mock.patch.object(dr, "_C", _WrongShapeExtension()), mock.patch.object(
            dr, "NATIVE_EXTENSION_AVAILABLE", True
        ), dr._cpu_self_test_context():
            report = dr.self_test(device="cpu")
        self.assertFalse(report["ok"])
        self.assertTrue(any("shape" in item for item in report["failures"]), report)
        # A wrong shape must not be confused with an exception of the operators.
        self.assertNotIn("error", report)

    def test_coverage_invariance_is_always_reported(self):
        self.assertTrue(_run_self_test()["coverage_invariant"])

    def test_coverage_invariance_is_reported_when_the_finite_difference_is_disabled(self):
        with mock.patch.object(st, "_coverage_is_invariant", return_value=False):
            report = _run_self_test(check_finite_difference=False)
        # The invariance is a property of the scene, so it is always measured,
        # but it only decides the outcome when the finite difference is used.
        self.assertFalse(report["coverage_invariant"])
        self.assertTrue(report["ok"])
        self.assertEqual(report["finite_difference"], {"enabled": False})

    def test_changing_coverage_fails_the_finite_difference_check(self):
        with mock.patch.object(st, "_coverage_is_invariant", return_value=False):
            report = _run_self_test()
        self.assertFalse(report["ok"])
        self.assertFalse(report["finite_difference"]["ok"])

    def test_report_is_json_serialisable(self):
        report = _run_self_test()
        self.assertEqual(json.loads(json.dumps(report)), report)

    def test_nan_output_is_reported_and_json_serialisable(self):
        with mock.patch.object(dr, "_C", _NonFiniteExtension(float("nan"))), mock.patch.object(
            dr, "NATIVE_EXTENSION_AVAILABLE", True
        ), dr._cpu_self_test_context():
            report = dr.self_test(device="cpu")
        self.assertFalse(report["ok"])
        self.assertTrue(any("non-finite" in item for item in report["failures"]), report)
        encoded = json.dumps(report, allow_nan=False)
        self.assertEqual(json.loads(encoded)["ok"], False)

    def test_inf_output_is_reported_and_json_serialisable(self):
        with mock.patch.object(dr, "_C", _NonFiniteExtension(float("inf"))), mock.patch.object(
            dr, "NATIVE_EXTENSION_AVAILABLE", True
        ), dr._cpu_self_test_context():
            report = dr.self_test(device="cpu")
        self.assertFalse(report["ok"])
        self.assertTrue(any("non-finite" in item for item in report["failures"]), report)
        json.dumps(report, allow_nan=False)

    def test_public_signature_stays_keyword_only(self):
        import inspect

        signature = inspect.signature(dr.self_test)
        self.assertEqual(
            list(signature.parameters),
            ["device", "block_dim", "seed", "check_finite_difference"],
        )
        for parameter in signature.parameters.values():
            self.assertEqual(parameter.kind, inspect.Parameter.KEYWORD_ONLY)


def tearDownModule():
    for name in list(sys.modules):
        if name == PRIVATE_NAME or name.startswith(PRIVATE_NAME + "."):
            sys.modules.pop(name, None)


if __name__ == "__main__":
    unittest.main()
