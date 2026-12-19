"""Diagnose nine FP64 failures against Decimal analytic bilinear derivatives.

Uses the exact binary64 texture values and UV/LOD inputs, not ideal decimal
inputs. Decimal arithmetic is independent of autograd and tile addressing.
"""
from decimal import Decimal, localcontext, ROUND_FLOOR
import math

import torch
from test_v07062_clamp_repro import oracle, simulated_fixed_tile, sample_levels

D = Decimal.from_float
CASES = [
    ([(33, 65)], (0.53, 0.47), 0.0),
    ([(33, 65)], ((31.25 + 0.5)/65, (31.25 + 0.5)/33), 0.0),
    ([(33, 65)], ((31.75 + 0.5)/65, (31.75 + 0.5)/33), 0.0),
    ([(65, 33)], (0.53, 0.47), 0.0),
    ([(65, 33)], ((31.25 + 0.5)/33, (31.25 + 0.5)/65), 0.0),
    ([(65, 33)], ((31.75 + 0.5)/33, (31.75 + 0.5)/65), 0.0),
    ([(65, 67), (32, 33), (16, 16)], (0.99, 0.97), 0.25),
    ([(65, 67), (32, 33), (16, 16)], (0.37, 0.62), 0.25),
    ([(65, 67), (32, 33), (16, 16)], (0.51, 0.49), 0.25),
]


def analytical(tex, coords):
    h, w = tex.shape[-2:]
    axes = []
    for value, n in zip(coords, (w, h)):
        s = D(value) * n - Decimal('0.5')
        base = int(s.to_integral_value(rounding=ROUND_FLOOR))
        frac = s - base
        axes.append((max(0, min(base, n-1)), max(0, min(base+1, n-1)), frac))
    (x0, x1, fx), (y0, y1, fy) = axes
    a, b, c, d = (D(tex[0, 0, y, x].item()) for y, x in ((y0,x0), (y0,x1), (y1,x0), (y1,x1)))
    du = Decimal(w) * ((b-a)*(1-fy) + (d-c)*fy)
    dv = Decimal(h) * ((c-a)*(1-fx) + (d-b)*fx)
    return (du, dv), (x0, x1, y0, y1)


def float_difference_formula(tex, coords):
    """FP64 evaluation using differences of neighboring texels first."""
    h, w = tex.shape[-2:]
    axes = []
    for value, n in zip(coords, (w, h)):
        s = value*n - 0.5
        base = math.floor(s)
        axes.append((max(0, min(base, n-1)), max(0, min(base+1, n-1)), s-base))
    (x0, x1, fx), (y0, y1, fy) = axes
    a, b, c, d = (tex[0, 0, y, x].item() for y, x in ((y0,x0), (y0,x1), (y1,x0), (y1,x1)))
    return (w*((b-a)*(1-fy)+(d-c)*fy), h*((c-a)*(1-fx)+(d-b)*fx)), (x0,x1,y0,y1)


def main():
    with localcontext() as ctx:
        ctx.prec = 100
        for number, (shapes, uv_values, lod_value) in enumerate(CASES, 1):
            tensors = [(torch.arange(h*w, dtype=torch.float64).reshape(1,1,h,w) ** 1.17 / 17 + level * 0.3).requires_grad_()
                       for level, (h, w) in enumerate(shapes)]
            lv = math.floor(lod_value)
            lv2 = min(lv+1, len(shapes)-1)
            weight = D(lod_value) - lv
            a, ia = analytical(tensors[lv], uv_values)
            b, ib = analytical(tensors[lv2], uv_values)
            exact = tuple(x*(1-weight)+y*weight for x,y in zip(a,b))
            fa, fia = float_difference_formula(tensors[lv], uv_values)
            fb, fib = float_difference_formula(tensors[lv2], uv_values)
            assert (fia, fib) == (ia, ib), (fia, fib, ia, ib)
            float_formula = tuple(x*(1-lod_value+lv)+y*(lod_value-lv) for x,y in zip(fa,fb))
            gradients = []
            for fn in (oracle, simulated_fixed_tile):
                uv = torch.tensor(uv_values, dtype=torch.float64, requires_grad=True)
                lod = torch.tensor(lod_value, dtype=torch.float64, requires_grad=True)
                out = sample_levels(tensors, uv, lod, fn)
                grad, = torch.autograd.grad(out, uv)
                gradients.append(grad.tolist())
            print(f'case={number} shapes={shapes} uv={uv_values} lod={lod_value} indices={ia},{ib}')
            for axis, ref, sim, truth, alternative in zip(('u','v'), *gradients, exact, float_formula):
                diff = abs(D(sim)-D(ref))
                rel = diff/abs(D(ref)) if ref else Decimal('Infinity') if sim else Decimal(0)
                print(f'  {axis}: expected={ref:.17g} actual={sim:.17g} abs={diff:.17E} rel={rel:.17E} analytic={truth:.25E} ref_error={abs(D(ref)-truth):.17E} actual_error={abs(D(sim)-truth):.17E} difference_formula={alternative:.17g} formula_error={abs(D(alternative)-truth):.17E}')
            print()


if __name__ == '__main__':
    main()
