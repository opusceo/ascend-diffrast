"""V05 NPU boundary parity against an independent scalar-index FP64 oracle."""
import unittest
import numpy as np
import torch
from test_trilinear_v04_npu import (_npu_available, _import_api, _check_forward,
                                    _check_backward)


def reference(tex, uv, mode):
    h, w = tex.shape[-2:]
    sx, sy = uv[0] * w - .5, uv[1] * h - .5
    ix, iy = torch.floor(sx).long(), torch.floor(sy).long()
    fx, fy = sx-ix, sy-iy
    def mapped(i, n):
        return torch.remainder(i, n) if mode == 'wrap' else i.clamp(0, n-1)
    x0, x1 = mapped(ix,w), mapped(ix+1,w)
    y0, y1 = mapped(iy,h), mapped(iy+1,h)
    a, b = tex[:, y0, x0], tex[:, y0, x1]
    c, d = tex[:, y1, x0], tex[:, y1, x1]
    return (1-fx)*(1-fy)*a + fx*(1-fy)*b + (1-fx)*fy*c + fx*fy*d


class V07062BoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not _npu_available():
            raise unittest.SkipTest('Ascend NPU is required')
        cls.api = _import_api()
        if cls.api is None:
            raise RuntimeError('Native extension unavailable')

    def test_clamp_wrap_forward_and_backward_fine(self):
        for h, w in ((1,1), (1,65), (33,1), (33,65), (64,64), (65,33)):
            uv_np = np.array([[-.1, 0., .25/w, .75/w, .47, 1-.25/w, 1., 1.1,
                               (31.25+.5)/w, (31.75+.5)/w, (32.25+.5)/w],
                              [-.1, 0., .25/h, .75/h, .53, 1-.25/h, 1., 1.1,
                               (31.25+.5)/h, (31.75+.5)/h, (32.25+.5)/h]], dtype=np.float32)
            n = uv_np.shape[1]
            rng = np.random.default_rng(7062)
            tex_np = rng.uniform(-.5,.5,(3,h,w)).astype(np.float32)
            grad_np = rng.uniform(-.5,.5,(3,n)).astype(np.float32)
            for mode in ('clamp','wrap'):
                with self.subTest(shape=(h,w), boundary=mode):
                    tex_cpu = torch.from_numpy(tex_np).double().requires_grad_()
                    uv_cpu = torch.from_numpy(uv_np).double().requires_grad_()
                    want = reference(tex_cpu, uv_cpu, mode)
                    wt, wu = torch.autograd.grad(want, (tex_cpu, uv_cpu), torch.from_numpy(grad_np).double())
                    tex = torch.from_numpy(tex_np).to('npu').requires_grad_()
                    uv = torch.from_numpy(uv_np).to('npu').requires_grad_()
                    rast = torch.zeros((4,n), device='npu', dtype=torch.float32)
                    rast[3] = 1.
                    lod = torch.zeros(n, device='npu', dtype=torch.float32)
                    got = self.api['tex_fn'](tex, uv, rast, lod=lod, boundary_mode=mode,
                                              backend='v05', coarse_budget_bytes=0)
                    gt, gu = torch.autograd.grad(got, (tex, uv), torch.from_numpy(grad_np).to('npu'))
                    _check_forward(self, got.detach().cpu().numpy(), want.detach().numpy(), 'forward')
                    _check_backward(self, gt.detach().cpu().numpy(), wt.detach().numpy(), f'texture gradient {h}x{w} {mode}')
                    _check_backward(self, gu.detach().cpu().numpy(), wu.detach().numpy(), f'UV gradient {h}x{w} {mode}')

    def test_fractional_mip_and_lod_gradient(self):
        import torch.nn.functional as F
        h = w = 128
        rng = np.random.default_rng(7063)
        tex_np = rng.uniform(-.5, .5, (3,h,w)).astype(np.float32)
        uv_np = np.array([[.001, .249, .499, .751, .999, -.01, 1.01],
                          [.999, .751, .499, .249, .001, 1.01, -.01]], dtype=np.float32)
        n = uv_np.shape[1]
        grad_np = rng.uniform(-.5,.5,(3,n)).astype(np.float32)
        for mode in ('clamp','wrap'):
            for budget in (0, 81920):
                for level in (.25, .75, 1.25):
                    with self.subTest(boundary=mode, budget=budget, lod=level):
                        t = torch.from_numpy(tex_np).double().requires_grad_()
                        uv = torch.from_numpy(uv_np).double().requires_grad_()
                        lod = torch.full((n,), level, dtype=torch.float64, requires_grad=True)
                        levels = [t]
                        for _ in range(2):
                            levels.append(F.avg_pool2d(levels[-1].unsqueeze(0), 2).squeeze(0))
                        base = int(level)
                        fraction = lod-base
                        p = reference(levels[base], uv, mode)
                        q = reference(levels[base+1], uv, mode)
                        want = p*(1-fraction)+q*fraction
                        wt, wu, wl = torch.autograd.grad(want, (t,uv,lod), torch.from_numpy(grad_np).double())
                        tex_npu = torch.from_numpy(tex_np).to('npu').requires_grad_()
                        uv_npu = torch.from_numpy(uv_np).to('npu').requires_grad_()
                        lod_npu = torch.full((n,), level, dtype=torch.float32, device='npu', requires_grad=True)
                        rast = torch.zeros((4,n), device='npu', dtype=torch.float32)
                        rast[3] = 1.
                        got = self.api['tex_fn'](tex_npu, uv_npu, rast, lod=lod_npu,
                                                  boundary_mode=mode, backend='v05',
                                                  coarse_budget_bytes=budget)
                        gt, gu, gl = torch.autograd.grad(got, (tex_npu,uv_npu,lod_npu),
                                                          torch.from_numpy(grad_np).to('npu'))
                        _check_forward(self, got.detach().cpu().numpy(), want.detach().numpy(), 'mip forward')
                        for label, actual, expected in (('texture',gt,wt), ('UV',gu,wu), ('LOD',gl,wl)):
                            _check_backward(self, actual.detach().cpu().numpy(), expected.detach().numpy(), label)

    def test_npot_mips_halo_gradients(self):
        from test_mipmap_npu import _area_axis
        h,w = 65,67
        rng = np.random.default_rng(7064)
        tex_np = rng.uniform(-.5,.5,(3,h,w)).astype(np.float32)
        uv_np = np.array([[(31.75+.5)/w, (31.75+.5)/w, (32.25+.5)/w, (32.25+.5)/w, 0., 0., 1., 1., -.01, 1.01],
                          [(31.75+.5)/h, (32.25+.5)/h, (31.75+.5)/h, (32.25+.5)/h, 0., 1., 0., 1., 1.01, -.01]],dtype=np.float32)
        n=uv_np.shape[1]
        grad_np = rng.uniform(-.5,.5,(3,n)).astype(np.float32)
        for mode in ('clamp','wrap'):
            for budget in (0,81920):
                for level in (.25,1.25):
                    with self.subTest(mode=mode,budget=budget,lod=level):
                        t=torch.from_numpy(tex_np).double().requires_grad_()
                        uv=torch.from_numpy(uv_np).double().requires_grad_()
                        lod=torch.full((n,),level,dtype=torch.float64,requires_grad=True)
                        levels=[t]
                        for _ in range(2):
                            _,lh,lw=levels[-1].shape
                            ah=torch.from_numpy(_area_axis(lh,(lh+1)//2))
                            aw=torch.from_numpy(_area_axis(lw,(lw+1)//2))
                            levels.append(torch.einsum('yh,chw,xw->cyx',ah,levels[-1],aw))
                        base=int(level); f=lod-base
                        want=reference(levels[base],uv,mode)*(1-f)+reference(levels[base+1],uv,mode)*f
                        wt,wu,wl=torch.autograd.grad(want,(t,uv,lod),torch.from_numpy(grad_np).double())
                        tn=torch.from_numpy(tex_np).to('npu').requires_grad_()
                        un=torch.from_numpy(uv_np).to('npu').requires_grad_()
                        ln=torch.full((n,),level,device='npu',requires_grad=True)
                        rast=torch.zeros((4,n),device='npu'); rast[3]=1
                        got=self.api['tex_fn'](tn,un,rast,lod=ln,boundary_mode=mode,backend='v05',coarse_budget_bytes=budget)
                        gt,gu,gl=torch.autograd.grad(got,(tn,un,ln),torch.from_numpy(grad_np).to('npu'))
                        _check_forward(self,got.detach().cpu().numpy(),want.detach().numpy(),'NPOT mip')
                        for label,a,b in (('texture',gt,wt),('UV',gu,wu),('LOD',gl,wl)):
                            _check_backward(self,a.detach().cpu().numpy(),b.detach().numpy(),label)

    def test_storage_types_halo_parity(self):
        rng=np.random.default_rng(7065)
        for mode in ('clamp','wrap'):
            for dtype,tol in (('fp16',2e-2),('bf16',3e-2)):
                with self.subTest(mode=mode,dtype=dtype):
                    h,w=65,67
                    tex_np=rng.uniform(-.25,.25,(3,h,w)).astype(np.float32)
                    uv_np=np.array([[0.,1.,(31.75+.5)/w,(32.25+.5)/w],
                                    [1.,0.,(31.75+.5)/h,(32.25+.5)/h]],dtype=np.float32)
                    grad=torch.tensor(rng.uniform(-.25,.25,(3,4)),device='npu',dtype=torch.float32)
                    outputs=[]
                    for storage in ('fp32',dtype):
                        tex=torch.from_numpy(tex_np).to('npu').requires_grad_()
                        uv=torch.from_numpy(uv_np).to('npu').requires_grad_()
                        rast=torch.zeros((4,4),device='npu'); rast[3]=1
                        lod=torch.full((4,),.25,device='npu')
                        y=self.api['tex_fn'](tex,uv,rast,lod=lod,boundary_mode=mode,backend='v05',
                                             coarse_budget_bytes=0,storage_dtype=storage)
                        gt,gu=torch.autograd.grad(y,(tex,uv),grad)
                        outputs.append((y.detach().cpu(),gt.detach().cpu(),gu.detach().cpu()))
                    for a,b in zip(*outputs):
                        self.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all())
                        self.assertLessEqual(float((a-b).abs().max()),tol)
