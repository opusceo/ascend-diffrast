import importlib.util
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG_DIR = os.path.join(ROOT, "python", "ascend_diffrast")
if "ascend_diffrast" not in sys.modules:
    pkg = types.ModuleType("ascend_diffrast")
    pkg.__path__ = [PKG_DIR]
    sys.modules["ascend_diffrast"] = pkg

from ascend_diffrast import mipmap as mm
from ascend_diffrast.baking import (
    CameraBatch,
    LaplacianTexturePyramid,
    MultiViewPBRBaker,
    PBRChannelSpec,
    VectorAdam,
    adjoint_warm_start,
    compute_view_weights,
    export_pbr_maps,
    filter_triangles_for_view,
    prepare_multiview_geometry,
    pull_push_uv_pad,
    unpack_pbr_atlas,
    uv_tv_loss,
    view_weighted_loss,
)


class V06BakingOfflineTests(unittest.TestCase):
    def test_pbr_channel_spec_valid_and_invalid(self):
        self.assertEqual(PBRChannelSpec.RGB.channels, 3)
        self.assertEqual(PBRChannelSpec.RGBA.channels, 4)
        self.assertEqual(PBRChannelSpec.PBR_MR.channels, 5)
        self.assertEqual(PBRChannelSpec.PBR_FULL.channels, 8)
        for c in (1, 3, 4, 5, 8, 16):
            spec = PBRChannelSpec.custom(c)
            spec.validate_for_v05(2048, 2304)
        for bad_c in (0, -1, 17, 32, True):
            with self.assertRaises(ValueError):
                PBRChannelSpec.custom(bad_c)

    def test_view_weighted_loss_edge_cases_and_backward(self):
        n = 16
        normals = torch.tensor(
            [
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [1.0, -1.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        ).repeat(1, 4)
        view_dirs = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 0.0],
            ],
            dtype=torch.float32,
        ).repeat(1, 4)
        tri_id = torch.ones((n,), dtype=torch.float32)
        w = compute_view_weights(normals, view_dirs, tri_id, power=2.0, min_cos=0.1)
        self.assertEqual(w.shape, (n,))
        self.assertTrue(torch.isfinite(w).all())
        self.assertAlmostEqual(float(w[0]), 1.0, places=5)
        self.assertEqual(float(w[1]), 0.0)  # back-facing
        self.assertEqual(float(w[2]), 0.0)  # orthogonal
        self.assertEqual(float(w[3]), 0.0)  # zero normal & zero view

        pred = torch.rand((8, n), requires_grad=True)
        target = torch.rand((8, n))
        for lt in ("l1", "mse", "huber"):
            loss = view_weighted_loss(pred, target, w, loss_type=lt)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(torch.isfinite(pred.grad).all())
            pred.grad.zero_()

        # Empty mask must yield 0.0 and valid zero gradients (no NaN/Inf)
        empty_w = torch.zeros((n,), dtype=torch.float32)
        loss_empty = view_weighted_loss(pred, target, empty_w, loss_type="l1")
        self.assertEqual(float(loss_empty.detach()), 0.0)
        loss_empty.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertEqual(float(pred.grad.abs().max()), 0.0)

    def test_adjoint_warm_start_synthetic_linear_operator(self):
        c, h, w = 5, 16, 20
        torch.manual_seed(7)
        gt_tex = torch.rand((c, h, w), dtype=torch.float32)

        # Synthetic bilinear/nearest splat matrix A: N=200 samples hitting a subset of texels
        n_samples = 200
        ys = torch.randint(0, h - 2, (n_samples,))
        xs = torch.randint(0, w - 2, (n_samples,))
        target_img = gt_tex[:, ys, xs]  # [C, N]
        weights = torch.rand((n_samples,), dtype=torch.float32) + 0.1

        def synthetic_adjoint(grad_out: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((c, h, w), dtype=grad_out.dtype)
            for ci in range(c):
                out[ci].index_put_((ys, xs), grad_out[ci], accumulate=True)
            return out

        t_init, cov_mask = adjoint_warm_start(
            target_img, weights, (h, w), adjoint_fn=synthetic_adjoint, eps=1e-7
        )
        self.assertEqual(t_init.shape, (c, h, w))
        self.assertEqual(cov_mask.shape, (1, h, w))
        self.assertTrue(torch.isfinite(t_init).all())

        # Exact recovery on all covered texels in 1 pass
        covered = cov_mask.squeeze(0) > 0.5
        self.assertTrue(covered.any())
        self.assertTrue(torch.allclose(t_init[:, covered], gt_tex[:, covered], atol=1e-5))
        self.assertTrue(torch.allclose(t_init[:, ~covered], torch.zeros_like(t_init[:, ~covered])))

    def test_direct_autograd_and_padding(self):
        from ascend_diffrast import baking
        from types import SimpleNamespace
        geom = SimpleNamespace(channels=8, atlas_shape=(16, 16), storage_dtype="bf16", backend="v04", uv_soa=torch.zeros(2, 255),
            rast_soa=torch.ones(4, 255), lod=None, uv_da=None, boundary_mode="wrap", plan_cache=None,
            coarse_budget_bytes=0, view_weights=torch.ones(255))
        target = torch.full((8, 255), 0.4)
        def render(atlas, *args, **kwargs):
            self.assertTrue(torch.is_grad_enabled())
            self.assertEqual(kwargs["backend"], "v05")
            self.assertEqual(kwargs["storage_dtype"], "bf16")
            return atlas.flatten(1)[:, :-1]
        spec = PBRChannelSpec.PBR_FULL
        with patch.object(baking, "trilinear_texture", side_effect=render) as op, torch.no_grad():
            for pad in (False, True):
                baker = MultiViewPBRBaker(spec, (16, 16), pull_push=pad)
                atlas = baker.adjoint_only(geom, target)
                self.assertFalse(atlas.requires_grad)
                torch.testing.assert_close(atlas.flatten(1)[:, :-1], target)
                self.assertAlmostEqual(atlas[0, -1, -1].item(), 0.4 if pad else 0., places=5)
            self.assertEqual(op.call_count, 2)
            with self.assertRaises(ValueError):
                baker.adjoint_only(geom, target[:3])
            with self.assertRaises(ValueError):
                baker.adjoint_only(geom, target[:, :-1])
            with self.assertRaises(ValueError):
                MultiViewPBRBaker(spec, (16, 20)).adjoint_only(geom, target)
            with self.assertRaises(ValueError):
                MultiViewPBRBaker(spec, (16, 16), init_mode="gray").adjoint_only(geom, target)

    def test_masked_psnr(self):
        module = importlib.util.spec_from_file_location("benchmark", os.path.join(ROOT, "examples", "pbr_bake_v06.py"))
        bench = importlib.util.module_from_spec(module)
        module.loader.exec_module(bench)
        pred = torch.tensor([[0.5, 100.], [0.5, 100.]])
        mask = torch.tensor([True, False])
        self.assertAlmostEqual(bench._compute_psnr(pred, pred * 0, mask), 6.020599913)
        with self.assertRaises(ValueError):
            bench._compute_psnr(pred, pred, mask & False)
        with self.assertRaises(ValueError):
            bench._compute_psnr(pred * float("nan"), pred, mask)

    @unittest.skipUnless(importlib.util.find_spec("trimesh") and importlib.util.find_spec("PIL"), "GLB extras")
    def test_glb_roundtrip(self):
        import numpy as np
        import trimesh
        from ascend_diffrast.baking import export_glb
        vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        uv = [[0, 0], [1, 0], [0, 1]]
        atlas = torch.tensor([1., 0., 0., 0., 0., 1., 0.25, 0.75])[:, None, None].repeat(1, 2, 3)
        atlas[:3, 1, 2] = torch.tensor([0., 1., 0.])
        with tempfile.TemporaryDirectory() as path:
            filename = export_glb(vertices, [[0, 1, 2]], uv, atlas, PBRChannelSpec.PBR_FULL,
                                  os.path.join(path, "mesh.glb"))
            mesh = trimesh.load_mesh(filename, process=False)
            np.testing.assert_allclose(mesh.vertices, vertices)
            np.testing.assert_array_equal(mesh.faces, [[0, 1, 2]])
            np.testing.assert_allclose(mesh.visual.uv, uv)
            mat = mesh.visual.material
            self.assertEqual(mat.baseColorTexture.getpixel((2, 1))[:3], (0, 255, 0))
            self.assertEqual(mat.baseColorTexture.getpixel((2, 0))[:3], (255, 0, 0))
            for tex, rgb in [(mat.baseColorTexture, (255, 0, 0)), (mat.normalTexture, (128, 128, 255)),
                             (mat.metallicRoughnessTexture, (255, 64, 191))]:
                self.assertEqual(tex.size, (3, 2))
                self.assertEqual(tex.getpixel((0, 0))[:3], rgb)

    def test_adjoint_laplacian_non_degrading(self):
        from types import SimpleNamespace
        from ascend_diffrast import baking
        torch.manual_seed(42)
        c, h, w = 8, 16, 20
        target = torch.rand(c, h * w) * 0.8 + 0.1
        # Biased measurements yield an initial PSNR above 30 dB without an exact optimum.
        measured = target + 0.01
        weights = torch.ones(h * w)
        def adjoint(x):
            return x.reshape(c, h, w)
        init, _ = adjoint_warm_start(measured, weights, (h, w), adjoint_fn=adjoint)
        step0_mse = (init.reshape(c, -1) - target).square().mean().item()
        self.assertGreater(-10 * __import__("math").log10(step0_mse), 30)
        geom = SimpleNamespace(channels=c, atlas_shape=(h, w), storage_dtype="fp32", backend="v05", uv_soa=None,
            rast_soa=None, lod=None, uv_da=None, boundary_mode="clamp", plan_cache=None,
            coarse_budget_bytes=0, view_weights=weights)
        def warm(*args, **kwargs):
            return init.clone(), torch.ones(1, h, w)
        def render(atlas, *args, **kwargs):
            return atlas.reshape(c, -1)
        for vector in (False, True):
            baker = MultiViewPBRBaker(PBRChannelSpec.PBR_FULL, (h, w),
                pull_push=False, loss_type="mse", lr=0.02,
                use_vector_adam_for_normals=vector)
            with patch.object(baking, "adjoint_warm_start", side_effect=warm), \
                 patch.object(baking, "trilinear_texture", side_effect=render):
                with torch.no_grad(), patch.object(baking, "LaplacianTexturePyramid", side_effect=AssertionError), \
                     patch.object(baking, "VectorAdam", side_effect=AssertionError), \
                     patch.object(baking, "trilinear_texture", side_effect=AssertionError):
                    direct = baker.adjoint_only(geom, target)
                    self.assertFalse(direct.requires_grad)
                    torch.testing.assert_close(direct, init)
                zero, initial = baker.bake(geom, target, steps=0)
                self.assertEqual(initial["best_step"], 0)
                torch.testing.assert_close(zero, init)
                self.assertAlmostEqual(initial["loss_end"], step0_mse)
                final, stats = baker.bake(geom, target, steps=25)
                baker.lr = 100.0
                restored, overshoot = baker.bake(geom, target, steps=1)
                self.assertEqual(overshoot["best_step"], 0)
                torch.testing.assert_close(restored, zero)
            final_mse = (final.reshape(c, -1) - target).square().mean().item()
            self.assertLessEqual(final_mse, step0_mse + 1e-9)
            self.assertGreaterEqual(-10 * __import__("math").log10(max(final_mse, 1e-12)),
                                    -10 * __import__("math").log10(step0_mse) - 1e-5)
            self.assertTrue(torch.isfinite(final).all())
            self.assertAlmostEqual(stats["lr_eff"], 0.02 * 0.15 / stats["num_levels"])
            self.assertLessEqual(stats["loss_end"], stats["loss_start"])

    def test_laplacian_pyramid_identity_and_gradients_npot(self):
        for c, h, w in [(3, 37, 53), (8, 64, 72), (1, 16, 16)]:
            torch.manual_seed(11)
            tex = torch.rand((c, h, w), dtype=torch.float32)
            pyr = LaplacianTexturePyramid(c, h, w, min_size=4)
            pyr.init_from_texture(tex)
            rec = pyr.reconstruct()
            self.assertEqual(rec.shape, (c, h, w))
            err = float((rec - tex).abs().max().item())
            self.assertLess(err, 1e-5, f"Identity failed for {(c, h, w)}: max_err={err}")

            loss = rec.pow(2).mean()
            loss.backward()
            for lv in pyr.levels:
                self.assertIsNotNone(lv.grad)
                self.assertTrue(torch.isfinite(lv.grad).all())

    def test_pull_push_uv_pad_exact_covered_and_no_holes(self):
        for c, h, w in [(8, 37, 53), (4, 64, 72)]:
            torch.manual_seed(23)
            atlas = torch.rand((c, h, w), dtype=torch.float32) * 0.8 + 0.1
            mask = torch.zeros((1, h, w), dtype=torch.float32)
            # Sparse islands separated by wide uncovered gaps
            mask[:, 3:10, 4:12] = 1.0
            mask[:, h - 10 : h - 3, w - 12 : w - 4] = 1.0
            masked_atlas = atlas * mask

            padded = pull_push_uv_pad(masked_atlas, mask)
            self.assertEqual(padded.shape, (c, h, w))
            self.assertTrue(torch.isfinite(padded).all())
            # 100% covered texel preservation
            cov = mask.squeeze(0) > 0.5
            self.assertTrue(torch.allclose(padded[:, cov], atlas[:, cov], atol=1e-7))
            # 100% gutter filled (no black holes)
            self.assertGreater(float(padded.min().item()), 0.05)

        # Edge cases: all-covered and all-empty masks
        full_mask = torch.ones((1, 16, 16), dtype=torch.float32)
        a16 = torch.rand((3, 16, 16), dtype=torch.float32)
        self.assertTrue(torch.allclose(pull_push_uv_pad(a16, full_mask), a16))

        empty_mask = torch.zeros((1, 16, 16), dtype=torch.float32)
        res_empty = pull_push_uv_pad(a16, empty_mask)
        self.assertTrue(torch.isfinite(res_empty).all())
        self.assertEqual(float(res_empty.abs().max().item()), 0.0)

    def test_tv_unpack_export_and_fail_closed_npu(self):
        spec = PBRChannelSpec.PBR_FULL
        atlas = torch.rand((8, 32, 32), dtype=torch.float32)
        # Set normal slice (3:6) to non-zero vectors in [-1, 1]
        atlas[3:6] = atlas[3:6] * 2.0 - 1.0
        tv = uv_tv_loss(atlas)
        self.assertTrue(torch.isfinite(tv))

        maps = unpack_pbr_atlas(atlas, spec)
        self.assertIn("albedo", maps)
        self.assertIn("normal", maps)
        self.assertIn("roughness", maps)
        self.assertIn("metallic", maps)
        self.assertIn("metallicRoughness", maps)
        for t in maps.values():
            self.assertGreaterEqual(float(t.min().item()), 0.0)
            self.assertLessEqual(float(t.max().item()), 1.0)

        try:
            import PIL  # noqa: F401
            has_pil = True
        except ImportError:
            has_pil = False
        if has_pil:
            with tempfile.TemporaryDirectory() as tmpdir:
                written = export_pbr_maps(atlas, spec, tmpdir)
                self.assertIn("albedo", written)
                self.assertTrue(os.path.exists(written["albedo"]))

        # Fail-closed check: NPU operators must reject CPU tensors without fallback
        cams = CameraBatch(torch.eye(4).unsqueeze(0), torch.zeros((1, 3)), (16, 16))
        with self.assertRaises(RuntimeError) as ctx:
            prepare_multiview_geometry(
                torch.zeros((3, 3)),
                torch.zeros((1, 3), dtype=torch.int32),
                torch.zeros((3, 2)),
                torch.zeros((3, 3)),
                cams,
                (32, 32),
                spec,
            )
        self.assertIn("MIPMAP_NPU_UNAVAILABLE", str(ctx.exception))

        with self.assertRaises(mm.MipmapUnavailableError):
            adjoint_warm_start(
                torch.zeros((8, 16)),
                torch.ones((16,)),
                (32, 32),
                uv_soa=torch.zeros((2, 16)),
                rast_soa=torch.zeros((4, 16)),
            )

        # Ensure MultiViewPBRBaker validates modes cleanly
        with self.assertRaises(ValueError):
            MultiViewPBRBaker(spec, (32, 32), init_mode="invalid")
        with self.assertRaises(ValueError):
            MultiViewPBRBaker(spec, (32, 32), param_mode="invalid")
        with self.assertRaises(ValueError):
            MultiViewPBRBaker(spec, (32, 32), storage_dtype="int8")

    def test_vector_adam_rotation_invariance_and_convergence(self):
        # Verify rotation invariance of VectorAdam step on 3D vectors and convergence of normals
        theta = 0.73
        c, s = float(torch.cos(torch.tensor(theta))), float(torch.sin(torch.tensor(theta)))
        rot = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)

        v0 = torch.tensor([[0.6, 0.2, 0.7]], dtype=torch.float32)  # [1, 3]
        tgt0 = torch.tensor([[0.1, 0.9, 0.4]], dtype=torch.float32)
        p_a = torch.nn.Parameter(v0.clone())
        p_b = torch.nn.Parameter((v0 @ rot.T).clone())
        tgt_b = tgt0 @ rot.T

        opt_a = VectorAdam([p_a], lr=0.05, axis=-1)
        opt_b = VectorAdam([p_b], lr=0.05, axis=-1)
        for _ in range(15):
            opt_a.zero_grad()
            ((p_a - tgt0) ** 2).sum().backward()
            opt_a.step()

            opt_b.zero_grad()
            ((p_b - tgt_b) ** 2).sum().backward()
            opt_b.step()

        self.assertTrue(torch.isfinite(p_a).all() and torch.isfinite(p_b).all())
        self.assertTrue(torch.allclose(p_a @ rot.T, p_b, atol=1e-5))
        self.assertLess(float((p_a - tgt0).abs().max().item()), 0.2)

        # Also test vector_slice=(3, 6) inside a [8, 4, 4] PBR atlas
        atlas_p = torch.nn.Parameter(torch.zeros((8, 4, 4), dtype=torch.float32))
        opt_s = VectorAdam([atlas_p], lr=0.1, axis=0, vector_slice=(3, 6))
        opt_s.zero_grad()
        (atlas_p - 1.0).pow(2).sum().backward()
        opt_s.step()
        self.assertTrue(torch.isfinite(atlas_p).all())

    def test_frustum_backface_culling_and_storage_dtype_validation(self):
        # Triangle 0: front-facing inside frustum; Triangle 1: back-facing; Triangle 2: off-frustum
        pos_world = torch.tensor(
            [
                [-0.2, -0.2, 0.0],
                [0.2, -0.2, 0.0],
                [0.0, 0.2, 0.0],
                [5.0, 5.0, 0.0],
                [5.5, 5.0, 0.0],
                [5.0, 5.5, 0.0],
            ],
            dtype=torch.float32,
        )
        clip_pos = torch.cat([pos_world, torch.ones((6, 1), dtype=torch.float32)], dim=1)
        tri = torch.tensor([[0, 1, 2], [0, 2, 1], [3, 4, 5]], dtype=torch.int32)
        cam_pos = torch.tensor([0.0, 0.0, 2.0], dtype=torch.float32)

        kept_frustum = filter_triangles_for_view(clip_pos, pos_world, tri, cam_pos, cull_frustum=True, cull_backfaces=False)
        self.assertEqual(kept_frustum.shape[0], 2)
        kept_both = filter_triangles_for_view(clip_pos, pos_world, tri, cam_pos, cull_frustum=True, cull_backfaces=True)
        self.assertEqual(kept_both.shape[0], 1)
        self.assertEqual(kept_both[0].tolist(), [0, 1, 2])

        self.assertEqual(mm._validate_storage_dtype("fp32"), 0)
        self.assertEqual(mm._validate_storage_dtype("bf16"), 1)
        self.assertEqual(mm._validate_storage_dtype("fp16"), 2)
        with self.assertRaises(ValueError):
            mm._validate_storage_dtype("int8")


if __name__ == "__main__":
    unittest.main()
