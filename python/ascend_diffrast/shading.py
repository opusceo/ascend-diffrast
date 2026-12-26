"""Linear RGB, channel-first [C,N] tensors. Directions point away from the surface."""
import math

import torch


def dot(a, b):
    return (a * b).sum(dim=0, keepdim=True)


def clean(x):
    return torch.where(torch.isfinite(x), x, torch.zeros_like(x))


def unit(x):
    """Invalid or vanishing vectors have no direction."""
    valid = torch.isfinite(x).all(dim=0, keepdim=True)
    x = torch.where(valid, x, torch.zeros_like(x))
    x = x / x.abs().amax(dim=0, keepdim=True).clamp_min(1.)
    length2 = dot(x, x)
    return torch.where(length2 > 1e-20, x / length2.clamp_min(1e-20).sqrt(), torch.zeros_like(x))


def srgb_to_linear(x):
    x = clean(x).clamp(0, 1)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).pow(2.4))


def tangent_to_world(local, normal, tangent, sign=1.):
    """Signed tangent normal, geometric normal, tangent and glTF handedness."""
    if not isinstance(normal, torch.Tensor) or normal.ndim != 2 or normal.shape[0] != 3:
        raise ValueError("Expected FP32 or FP64 [3,N] normal tensor")
    if normal.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected FP32 or FP64 [3,N] normal tensor")
    for x in (local, tangent):
        if (not isinstance(x, torch.Tensor) or x.shape != normal.shape
                or x.dtype != normal.dtype or x.device != normal.device):
            raise ValueError("Incompatible tangent_to_world inputs")
    if isinstance(sign, bool) or not isinstance(sign, (int, float, torch.Tensor)):
        raise ValueError("sign must be a scalar number or matching tensor")
    if isinstance(sign, torch.Tensor):
        if sign.dtype != normal.dtype or sign.device != normal.device:
            raise ValueError("Incompatible tangent_to_world sign tensor")
        if sign.shape not in ((), (normal.shape[1],), (1, normal.shape[1])):
            raise ValueError("Incompatible tangent_to_world sign shape")
    n = unit(normal)
    local, tangent = unit(local), unit(tangent)
    t = unit(tangent - n * dot(tangent, n))
    b = torch.linalg.cross(n, t, dim=0) * sign
    mapped = unit(t * local[:1] + b * local[1:2] + n * local[2:3])
    return torch.where((dot(t, t) > 0) & (dot(n, n) > 0) & (dot(mapped, mapped) > 0), mapped, n)


def visibility(v, l, a):
    """Height-correlated Smith G/(4 NoV NoL), a = roughness**4."""
    denom = l * (a + (1 - a) * v.square()).sqrt() + v * (a + (1 - a) * l.square()).sqrt()
    return 0.5 / denom.clamp_min(1e-12)


def brdf(color, roughness, metallic, normal, view, light):
    """Isotropic GGX with glTF metallic interpolation. Returns BRDF in sr^-1."""
    if color.ndim != 2 or color.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected FP32 or FP64 [3,N] base color")
    for x, channels in zip((color, roughness, metallic, normal, view, light), (3, 1, 1, 3, 3, 3)):
        if x.shape != (channels, color.shape[1]) or x.dtype != color.dtype or x.device != color.device:
            raise ValueError("Incompatible shader inputs")
    c = clean(color).clamp(0, 1)
    m = clean(metallic).clamp(0, 1)
    a = clean(roughness).clamp(0.05, 1).square().square()
    n, V, L = map(unit, (normal, view, light))
    H = unit(V + L)
    v, l, h = (dot(n, x).clamp(0, 1) for x in (V, L, H))
    # Avoid subtracting nearly equal numbers near a sharp highlight.
    cross = torch.linalg.cross(n, H, dim=0)
    d = a / (math.pi * (dot(cross, cross) + a * h.square()).clamp_min(1e-12).square())
    fc = (1 - dot(V, H).clamp(0, 1)).pow(5)
    f0 = 0.04 * (1 - m) + c * m
    spec = d * visibility(v, l, a) * (f0 + (1 - f0) * fc)
    diffuse = c * (1 - m) * 0.96 * (1 - fc) / math.pi
    active = (v > 0) & (l > 0) & (h > 0)
    return torch.where(active, diffuse + spec, torch.zeros_like(c))


def shade(color, roughness, metallic, normal, view, light, radiance):
    """Direct light with linear incident RGB. No exposure or tone mapping."""
    f = brdf(color, roughness, metallic, normal, view, light)
    return f * dot(unit(normal), unit(light)).clamp(0, 1) * clean(radiance).clamp_min(0)
