"""Analytic incident fields and independent quadrature over incident directions."""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "python"))
from ascend_diffrast import ibl


def field(case, d):
    x, y, z = d
    if case == "constant":
        return np.array([.5, 1., 2.])[:, None] * np.ones_like(x)
    if case == "axes":
        return .5 + d*.5
    k, scale = (3., 1.8) if case == "wide" else (110., 20.)
    intensity = scale*np.exp(k*((-.8*x+.6*z)-1))
    return .02 + np.array([1., .6, .2])[:, None]*intensity


def image(case):
    theta = (np.arange(32)+.5)*np.pi/32
    phi = (np.arange(64)+.5)*np.pi/32 - np.pi
    t, p = np.meshgrid(theta, phi, indexing="ij")
    xyz = np.stack([np.sin(t)*np.cos(p), np.cos(t), np.sin(t)*np.sin(p)])
    return torch.from_numpy(field(case, xyz.reshape(3, -1)).reshape(3, 32, 64))


def integrate(case, v, r, size):
    # Gauss-Legendre in NoL and midpoint azimuth, no sampling of half vectors.
    mu, weights = np.polynomial.legendre.leggauss(size)
    z = np.repeat((mu+1)/2, size*2)
    dw = np.repeat(weights/2, size*2)*np.pi/size
    phi = (np.arange(len(z)) % (size*2)+.5)*np.pi/size
    radial = np.sqrt(1-z*z)
    x, y = radial*np.cos(phi), radial*np.sin(phi)
    li = field(case, np.array([x, y, z]))
    vx = math.sqrt(1-v*v)
    vh = np.sqrt((1+vx*x+v*z)/2)
    nh = (v+z)/(2*vh)
    d = r**4 / (np.pi*(1+(r**4-1)*nh**2)**2)
    gv = np.sqrt(1+r**4*(1/v**2-1))
    gl = np.sqrt(1+r**4*(1/z**2-1))
    kernel = dw*d/(2*v*(gv+gl))
    fc = (1-vh)**5
    ab = np.array([kernel@(1-fc), kernel@fc])
    kd = np.array([.5, .25, .75])*.96*.6
    f0 = .04*.6 + np.array([.5, .25, .75])*.4
    full = kd*(li @ (dw*z*(1-fc)/np.pi)) + f0*(li @ (kernel*(1-fc))) + li @ (kernel*fc)
    # Independent reference prefilter in the frame about the reflection axis.
    rotated = np.array([v*x-vx*z, y, vx*x+v*z])
    dp = r**4/(np.pi*(1+(r**4-1)*(1+z)/2)**2)
    wp = dw*dp*z
    pref = field(case, rotated) @ wp / wp.sum()
    approx = kd*(li @ (dw*z/np.pi)) + pref*(f0*ab[0]+ab[1])
    return ab, full, approx


def values(v, r):
    return [0.5, .25, .75, r, .4, 0., 0., 1., math.sqrt(1-v*v), 0., v]


def render(env, x):
    return ibl.shade_ibl(env, *x.split((3, 1, 1, 3, 3), 0))


def grad_inputs():
    return torch.tensor([.51,.32,.72,.54,.42,.13,.21,.97,.61,-.14,.79],
                        dtype=torch.float64)[:, None]


def test_grad():
    env = ibl.prepare(image("wide"), lut=ibl.brdf_lut())
    x = grad_inputs().requires_grad_()
    assert torch.autograd.gradcheck(lambda z: render(env, z), (x,), eps=1e-6,
                                    atol=1e-5, rtol=1e-3, fast_mode=False)
    print("IBL gradcheck PASS")


def test_integrals():
    t0 = time.perf_counter()
    lut = ibl.brdf_lut()
    print("LUT seconds", time.perf_counter()-t0)
    _, omega = ibl.grid(32, 64)
    print("area", omega.sum().item())
    assert abs(omega.sum().item()-4*math.pi) < 1e-10
    axes = torch.cat([torch.eye(3), -torch.eye(3)], 1).double()
    markers = ibl.sample(image("axes"), axes)
    print("axis error", (markers-(axes+1)/2).abs().max().item())
    torch.testing.assert_close(markers, (axes+1)/2, atol=.01, rtol=0)
    for case in ("constant", "wide", "small", "axes"):
        t0 = time.perf_counter()
        env = ibl.prepare(image(case), lut=lut)
        print(case, "preprocessing seconds", time.perf_counter()-t0)
        if case == "constant":
            c = image(case)[:, :1, :1]
            assert (env.irradiance-math.pi*c).abs().max() < 1e-10
            assert (env.specular-c).abs().max() < 1e-10
        for v in (.5, .75):
            for r in (.43, .62):
                low = integrate(case, v, r, 64)
                ab, full, approx = integrate(case, v, r, 128)
                x = torch.tensor(values(v, r), dtype=torch.float64)[:, None]
                actual = render(env, x)[:, 0].numpy()
                coeff = ibl._bilinear(lut, x[-1]*16, (x[3]-.05)/.95*16)[:, 0].numpy()
                errors = [abs(a-b).max() for a,b in zip(low, (ab,full,approx))]
                lut_err, impl, model = (abs(a-b).max() for a,b in
                                        ((ab,coeff),(approx,actual),(full,approx)))
                print(case, v, r, "quad", *errors, "LUT", lut_err, "impl", impl,
                      "approx", model, "total", abs(full-actual).max())
                assert errors[0] < .001 and lut_err < .005
                assert impl <= (.1 if case == "small" else .025)


if __name__ == "__main__":
    test_integrals()
    test_grad()
