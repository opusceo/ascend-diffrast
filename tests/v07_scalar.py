"""Scalar double precision oracle. Independent Smith lambda and GGX formulas."""
import math


def scalar(row, cosine=True):
    def normalize(x):
        length = math.hypot(*x)
        return [v / length for v in x] if length else [0.] * 3

    def inner(x, y):
        return min(1., math.fsum(a*b for a, b in zip(x, y)))

    r, metal = row[3:5]
    n, v, l = [normalize(row[i:i+3]) for i in (5, 8, 11)]
    nv, nl = inner(n, v), inner(n, l)
    if min(nv, nl) <= 0:
        return [0.] * 3
    half = normalize([x+y for x, y in zip(l, v)])
    alpha = max(.05, r)**2
    distribution = (alpha / (1 + (alpha**2 - 1)*inner(n, half)**2))**2 / math.pi

    def lam(z):
        return (math.sqrt(1 + alpha**2 * (1/z**2 - 1)) - 1)/2

    g = 1 / (1 + lam(nl) + lam(nv))
    mirror = distribution * g / (4 * nl * nv)
    weight = (1 - inner(half, l))**5
    fd = .04 + .96 * weight
    rgb = []
    for c in row[:3]:
        dielectric = mirror * fd + (1 - fd) * c / math.pi
        conductor = mirror * (c + (1 - c) * weight)
        rgb.append(((1 - metal)*dielectric + metal*conductor) * (nl if cosine else 1))
    return rgb
