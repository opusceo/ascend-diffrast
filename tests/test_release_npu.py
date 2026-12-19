"""Release regressions for buffer bounds, workspace lifetime and sampling."""
import unittest
import torch
import torch_npu
import ascend_diffrast as dr
from ascend_diffrast import _ascend_diffrast_c as ext


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7019)
        self.device = torch.device("npu:0")

    def test_bad_launch_rejected(self):
        params = torch.zeros(1, 16, device=self.device)
        for size in (63, 65):
            with self.assertRaises(RuntimeError):
                ext.interpolate_fwd(torch.zeros(4, size, device=self.device), params, 1, size, 32)
        with self.assertRaises(RuntimeError):
            ext.interpolate_fwd(torch.zeros(4, 63, device=self.device), params, 1, 64, 32)
        with self.assertRaises(RuntimeError):
            ext.antialias_fwd(torch.zeros(3, 64, device=self.device),
                              torch.zeros(4, 64, device=self.device), params, 2, 32, 32)

    def test_two_live_texture_graphs(self):
        d = self.device
        uv = torch.rand(2, 64, device=d, requires_grad=True)
        rast = torch.ones(4, 64, device=d)
        lod = torch.full((64,), .25, device=d)
        a = torch.rand(3, 33, 65, device=d, requires_grad=True)
        cache = dr.create_trilinear_plan_cache((33, 65), 64, d)
        def render(tex, shared):
            return dr.trilinear_texture(tex, uv, rast, lod=lod, backend="v05", plan_cache=shared)
        first = render(a, cache)
        other = render(1 - a, cache)
        self.assertTrue(torch.isfinite(other).all().item())
        actual = torch.autograd.grad(first.sum(), (a, uv))
        expected = torch.autograd.grad(render(a, None).sum(), (a, uv))
        for x, y in zip(actual, expected):
            torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-4)

    def test_sparse_gradient_ownership(self):
        d = self.device
        p = torch.tensor([[-.8,-.8,0.,1.],[.8,-.8,0.,1.],[0.,.8,0.,1.]], device=d)
        tri = torch.tensor([[0,1,2]], dtype=torch.int32, device=d)
        rast = dr.rasterize(p, tri, (64, 64))
        image = torch.rand(3, 4096, device=d, requires_grad=True)
        y = dr.antialias(image.clone(), rast, p, tri, (64, 64), inplace_delta=True)
        upstream = torch.rand_like(y)
        original = upstream.clone()
        grad, = torch.autograd.grad(y, image, upstream)
        self.assertTrue(torch.isfinite(grad).all().item())
        self.assertTrue(torch.equal(original, upstream))
