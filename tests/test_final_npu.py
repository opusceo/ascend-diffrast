"""Integration and adversarial geometry cases on Ascend."""
import json
from pathlib import Path
import unittest

import torch
import torch_npu
import ascend_diffrast as dr

VECTORS = Path(__file__).resolve().parents[3] / "research/reference/mipmap/vectors"


def tensor(x, **kw):
    return torch.tensor(x, device="npu", dtype=torch.float32, **kw)


def finite(*values):
    for x in values:
        assert x.device.type == "npu" and torch.isfinite(x.cpu()).all(), "NaN, Inf or fallback"


class FinalTests(unittest.TestCase):
    def test_fused_vectors(self):
        manifest = json.loads((VECTORS / "vectors_manifest.json").read_text())
        self.assertEqual(len(manifest["vectors"]), 13)
        for entry in manifest["vectors"]:
            v = json.loads((VECTORS / entry["file"]).read_text())
            with self.subTest(name=v["name"]):
                tex = tensor(v["texture"]["data"]).reshape(v["texture"]["shape"]).requires_grad_()
                uv = tensor(v["uv"]).T.contiguous().requires_grad_()
                n = len(v["coverage"])
                tri = torch.arange(n, device="npu", dtype=torch.int32)[:, None].repeat(1, 3)
                rast = torch.zeros((4,n), device="npu")
                rast[0] = 1
                rast[3] = tensor([i+1 if c > 0 else 0 for i,c in enumerate(v["coverage"])])
                lod = tensor(v["lod"], requires_grad=True)
                out = dr.interpolate_trilinear(tex, uv, rast, tri, lod=lod, boundary_mode=v["boundary"])
                finite(out)
                torch.testing.assert_close(out.cpu(), torch.tensor(v["expected"]["out"]), atol=1e-5, rtol=0)
                if v["mode"] != "inference":
                    out.backward(tensor(v["grad_out"]))
                    finite(tex.grad, uv.grad, lod.grad)
                    for key, got in [("d_base",tex.grad), ("d_uv",uv.grad.T)] + (
                            [("d_lod", lod.grad)] if v["mode"] == "backward_lod" else []):
                        ref = torch.tensor(v["expected"][key], dtype=torch.float64)
                        err = (got.cpu().double()-ref).abs()
                        limit = torch.where(ref.abs()>1e-6, ref.abs()*1e-4, 1e-6)
                        self.assertTrue((err <= limit).all(), key)

    def test_seams_and_background(self):
        torch.manual_seed(1214)
        tex = torch.rand((3,31,33), device="npu", requires_grad=True)
        uv = tensor([[-1.,0.],[1.,1.],[0.,-0.5]], requires_grad=True)
        tri = torch.tensor([[0,1,2]], device="npu", dtype=torch.int32)
        raster = tensor([[1.,0.,0.,0.25],[0.,1.,0.,0.5],[0.]*4,[1.,1.,0.,1.]], requires_grad=True)
        lod = tensor([0.2,0.2,0.2,1.3], requires_grad=True)
        for boundary in ("wrap","clamp"):
            out = dr.interpolate_trilinear(tex, uv, raster, tri, lod=lod, boundary_mode=boundary)
            a,b = raster[:2]
            coords = (a[:,None]*uv[0]+b[:,None]*uv[1]+(1-(a+b))[:,None]*uv[2]).T
            ref = dr.trilinear_texture(tex, coords, raster, lod=lod, boundary_mode=boundary)
            self.assertEqual(out[:,2].abs().sum().item(),0)
            if boundary == "wrap":
                torch.testing.assert_close(out[:,0].cpu(),out[:,1].cpu())
            inputs = (tex, uv, raster, lod)
            for x,y in zip((out,*torch.autograd.grad(out.sum(),inputs)),
                           (ref,*torch.autograd.grad(ref.sum(),inputs))):
                finite(x,y)
                torch.testing.assert_close(x.cpu(),y.cpu(),atol=1e-5,rtol=1e-4)

    def test_degenerate(self):
        for pos in ([[0.,0.,0.,1.]]*3, [[x,x,0.,1.] for x in (-0.5,0.,0.5)]):
            p = tensor(pos,requires_grad=True)
            tri = torch.tensor([[0,1,2]],device="npu",dtype=torch.int32)
            rast = dr.rasterize(p,tri,(128,128),enable_cull=False)
            rast[:2].sum().backward()
            finite(rast,p.grad)
            self.assertEqual(rast[3].abs().sum().item(),0)

    def test_contract(self):
        x = tensor([1.],requires_grad=True)
        step = dr.hybrid_autopilot(lambda: x.square().sum(),torch.optim.SGD([x],lr=0.1))
        self.assertEqual(x.item(),1.)
        step()
        self.assertAlmostEqual(x.item(),0.8,places=5)
        x.grad = None
        with self.assertRaises(RuntimeError):
            step()
        with self.assertRaises(dr.MipmapUnavailableError):
            dr.trilinear_texture(torch.ones(3,2,2),tensor([[0.],[0.]]),tensor([[0.]]*4),lod=x)
        with self.assertRaises(ValueError):
            dr.trilinear_texture(tensor([[[1.]]]*3),tensor([[0.],[0.]]),tensor([[0.]]*4),block_dim=1.5,lod=x)
