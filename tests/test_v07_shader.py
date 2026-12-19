"""Run directly with PYTHONPATH=python."""
import math
import platform
import sys
import time
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "python"))
from ascend_diffrast import shading as sh
from v07_scalar import scalar


def rows():
    return [[.23, .62, .83, r, .34, .05, -.13, .98, x, .2, .86, -.24, y, .94]
            for r in (.19, .45, .89) for x in (-.6, .48) for y in (-.53, .42)]


def split(x):
    return x.split((3, 1, 1, 3, 3, 3), dim=0)


def tensor(data):
    return torch.tensor(data, dtype=torch.float64).T.contiguous()


def direct(x):
    return sh.shade(*split(x), torch.ones_like(x[:3]))


def test_scalar():
    data = rows()
    for r in (.05, 1.):
        for m in (0., 1.):
            for view in ([0., 0., 1.], [1., 0., 1e-6], [0., 0., -1.]):
                data.append([.2, .5, .8, r, m, 0., 0., 1., *view, 0., 0., 1.])
    x = tensor(data).requires_grad_()
    pred = direct(x)
    expected = tensor([scalar(row) for row in data])
    print("forward", len(data), "max_abs", (pred-expected).abs().max().item())
    print("forward max gate fraction", ((pred-expected).abs() / (1e-9 + 1e-7*expected.abs())).max().item())
    torch.testing.assert_close(pred, expected, atol=1e-9, rtol=1e-7)
    c, r, m, n, v, l = split(x)
    torch.testing.assert_close(sh.brdf(c,r,m,n,v,l), sh.brdf(c,r,m,n,l,v), atol=1e-9, rtol=1e-7)
    pred.sum().backward()
    assert torch.isfinite(x.grad).all()
    for m in (0., 1.):
        row = [.2, .5, .8, 1., m, 0., 0., 1.] + [0., 0., 1.] * 2
        expected = [(c/4 if m else .96*c+.01)/math.pi for c in row[:3]]
        torch.testing.assert_close(direct(tensor([row])), tensor([expected]), atol=1e-9, rtol=1e-7)


def test_gradients():
    data = rows()
    x = tensor(data).requires_grad_()
    y = direct(x)
    jac = torch.stack([torch.autograd.grad(z.sum(), x, retain_graph=True)[0] for z in y])
    ref = torch.empty_like(jac)
    for k, row in enumerate(data):
        for i in range(len(row)):
            a, b = row.copy(), row.copy()
            a[i] += 1e-6
            b[i] -= 1e-6
            for channel, (p, q) in enumerate(zip(scalar(a), scalar(b))):
                ref[channel, i, k] = (p-q)/2e-6
    print("jacobian", jac.numel(), "max_abs_by_input", (jac-ref).abs().amax((0,2)).tolist())
    torch.testing.assert_close(jac, ref, atol=1e-5, rtol=1e-3)


def test_invalid():
    x = tensor(rows())
    x[5:8, 0] = 0
    x[8:11, 1] = -x[11:, 1]
    x[11:, 2] = 0
    x[5, 3] = float("nan")
    x[0:5, 4] = float("inf")
    x[5:, 5] = 0
    x.requires_grad_()
    y = direct(x)
    y.sum().backward()
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
    assert not y[:, :4].any()


def test_color_and_normals():
    rgb = tensor([[0., .5, 1.]])
    torch.testing.assert_close(sh.srgb_to_linear(rgb), tensor([[0., .21404114048223255, 1.]]))
    n, t, b = [axis[:, None] for axis in torch.eye(3, dtype=torch.float64)]
    torch.testing.assert_close(sh.tangent_to_world(t, n, t+n, -1), -b)
    torch.testing.assert_close(sh.tangent_to_world(b, n, t), n)
    torch.testing.assert_close(sh.tangent_to_world(t, n, n), n)
    bad = torch.full_like(n, float("nan"), requires_grad=True)
    normal = n.clone().requires_grad_()
    fallback = sh.tangent_to_world(bad, normal, bad)
    torch.testing.assert_close(fallback, n)
    fallback.sum().backward()
    assert torch.isfinite(normal.grad).all() and torch.isfinite(bad.grad).all()


if __name__ == "__main__":
    print(platform.platform(), platform.python_version(), torch.__version__, torch.get_num_threads())
    for test in (test_scalar, test_gradients, test_invalid, test_color_and_normals):
        start = time.perf_counter()
        test()
        print(test.__name__, "PASS seconds", time.perf_counter()-start)
