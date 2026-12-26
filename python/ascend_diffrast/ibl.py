"""Linear lat-long HDR [3,H,W], +Y north, +X center, +Z at u=.75."""
import math
from typing import NamedTuple

import torch

if __package__:
    from .shading import clean, dot, unit, visibility
else:
    from shading import clean, dot, unit, visibility


class Environment(NamedTuple):
    irradiance: torch.Tensor
    specular: torch.Tensor
    lut: torch.Tensor


def grid(height, width, dtype=torch.float64):
    """Texel centers and exact solid angles on CPU."""
    phi = ((torch.arange(width, dtype=dtype) + .5) / width - .5) * (2 * math.pi)
    edges = torch.linspace(0, math.pi, height + 1, dtype=dtype)
    theta = ((edges[:-1] + edges[1:]) / 2)[:, None]
    area = (edges.cos()[:-1] - edges.cos()[1:])[:, None] * (2 * math.pi / width)
    xyz = torch.stack([theta.sin()*phi.cos(), theta.cos().expand(-1, width), theta.sin()*phi.sin()])
    return xyz.flatten(1), area.expand(-1, width).reshape(-1)


def _bilinear(image, x, y, wrap=False):
    channels, h, w = image.shape
    x = x if wrap else x.clamp(0, w-1)
    y = y.clamp(0, h-1)
    i, j = x.floor().long(), y.floor().long()
    fx, fy = x-i.to(x.dtype), y-j.to(y.dtype)
    i1 = (i+1) % w if wrap else (i+1).clamp_max(w-1)
    i = i % w if wrap else i
    flat = image.reshape(channels, -1)

    def row(k):
        return flat[:, k*w+i]*(1-fx) + flat[:, k*w+i1]*fx

    return row(j)*(1-fy) + row((j+1).clamp_max(h-1))*fy


def sample(image, direction):
    """Periodic longitude and clamped latitude. Define a finite pole convention."""
    x, y, z = unit(direction)
    pole = x.square()+z.square() < 1e-16
    lon = torch.atan2(torch.where(pole, torch.zeros_like(z), z),
                      torch.where(pole, torch.ones_like(x), x))
    theta = torch.atan2((x.square()+z.square()).clamp_min(1e-16).sqrt(), y)
    row = theta/math.pi*image.shape[1]-.5
    texel = _bilinear(image, (lon/(2*math.pi)+.5)*image.shape[2]-.5, row, True)
    # A pole represents one point shared by all meridians.
    north = image[:, 0].mean(1, keepdim=True)
    south = image[:, -1].mean(1, keepdim=True)
    cap = torch.where(y > 0, north, south)
    blend = (2*(row-row.clamp(0, image.shape[1]-1)).abs()).clamp_max(1)
    return texel*(1-blend)+cap*blend


def _half_vectors(r, count):
    """Deterministic low-discrepancy samples with density D(H) NoH."""
    i = torch.arange(count, dtype=r.dtype)
    u = (i+.5)/count
    phi = (i * ((math.sqrt(5)-1)/2)).remainder(1) * (2*math.pi)
    tan2 = r.pow(4)*u/(1-u)
    z = (1+tan2).rsqrt()
    radius = tan2.sqrt()*z
    return radius*phi.cos(), radius*phi.sin(), z


def brdf_lut(size=17, count=4096):
    """A,B table, horizontal NoV, vertical perceptual roughness."""
    v = torch.linspace(0, 1, size, dtype=torch.float64).clamp_min(1e-6)[:, None]
    rows = []
    for r in torch.linspace(.05, 1., size, dtype=v.dtype):
        x, _, z = _half_vectors(r, count)
        vh = ((1-v*v).sqrt()*x + v*z).clamp(0, 1)
        l = (2*vh*z-v).clamp_min(0)
        weight = 4*visibility(v, l, r**4)*l*vh/z
        fc = (1-vh)**5
        rows.append(torch.stack([(weight*(1-fc)).mean(1), (weight*fc).mean(1)]))
    return torch.stack(rows, dim=1)


def prepare(image, height=16, levels=6, samples=512, lut=None):
    """CPU preprocessing for fixed lighting. Irradiance includes pi, specular is normalized."""
    if image.ndim != 3 or image.shape[0] != 3 or image.device.type != "cpu":
        raise ValueError("Expected CPU [3,H,W] linear HDR")
    if min(image.shape[1:]) < 2 or min(height, levels, samples) < 2 or not torch.isfinite(image).all():
        raise ValueError("Invalid environment or sampling configuration")
    image = image.double().clamp_min(0)
    dirs, area = grid(*image.shape[1:])
    n, _ = grid(height, height*2)
    incoming = image.flatten(1)
    chunks = []
    for axis in n.split(64, dim=1):
        weights = (axis.T @ dirs).clamp_min(0)*area
        chunks.append(incoming @ (weights / weights.sum(1, keepdim=True)).T)
    irr = math.pi * torch.cat(chunks, 1).reshape(3, height, -1)
    t = unit(torch.stack([-n[2], torch.zeros_like(n[0]), n[0]]))
    b = torch.linalg.cross(n, t, dim=0)
    maps = []
    for r in torch.linspace(.05, 1, levels, dtype=n.dtype):
        hx, hy, hz = _half_vectors(r, samples)
        nl = 2*hz.square()-1
        weights = nl.clamp_min(0)
        chunks = []
        for axis, tangent, bitangent in zip(n.split(32, 1), t.split(32, 1), b.split(32, 1)):
            light = axis[..., None]*nl + 2*hz*(tangent[..., None]*hx + bitangent[..., None]*hy)
            rgb = sample(image, light.flatten(1)).reshape(3, -1, samples)
            chunks.append((rgb*weights).sum(2)/weights.sum())
        maps.append(torch.cat(chunks, 1).reshape(3, height, -1))
    return Environment(irr, torch.stack(maps), brdf_lut() if lut is None else lut)


def shade_ibl(env, color, roughness, metallic, normal, view):
    """Split-sum approximation with continuous LOD and reflected direction."""
    if not isinstance(env, Environment):
        raise ValueError("env must be an ibl.Environment instance")
    if not isinstance(color, torch.Tensor) or color.ndim != 2 or color.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected FP32 or FP64 [3,N] base color")
    for x, channels in zip((color, roughness, metallic, normal, view), (3, 1, 1, 3, 3)):
        if (not isinstance(x, torch.Tensor) or x.shape != (channels, color.shape[1])
                or x.dtype != color.dtype or x.device != color.device):
            raise ValueError("Incompatible IBL shader inputs")
    if not all(isinstance(t, torch.Tensor) for t in (env.irradiance, env.specular, env.lut)):
        raise ValueError("Environment tensors must be torch.Tensor instances")
    if env.irradiance.ndim != 3 or env.irradiance.shape[0] != 3 or min(env.irradiance.shape[1:]) < 2:
        raise ValueError("env.irradiance must have shape [3, H, W] with H, W >= 2")
    if (env.specular.ndim != 4 or env.specular.shape[0] < 1
            or env.specular.shape[1] != 3 or min(env.specular.shape[2:]) < 2):
        raise ValueError("env.specular must have shape [L, 3, H, W] with L >= 1 and H, W >= 2")
    if env.lut.ndim != 3 or env.lut.shape[0] != 2 or min(env.lut.shape[1:]) < 2:
        raise ValueError("env.lut must have shape [2, R, V] with R, V >= 2")
    env_dtype = env.irradiance.dtype
    if env_dtype not in (torch.float32, torch.float64):
        raise ValueError("Environment tensors must be FP32 or FP64")
    if any(t.dtype != env_dtype for t in (env.specular, env.lut)):
        raise ValueError("Environment tensors must share the same dtype")
    if any(t.device != color.device for t in (env.irradiance, env.specular, env.lut)):
        raise ValueError("Environment tensors must be on the same device as inputs")
    n, v = unit(normal), unit(view)
    nv = dot(n, v).clamp(0, 1)
    r = (clean(roughness).clamp(.05, 1)-.05)/.95
    m, c = clean(metallic).clamp(0, 1), clean(color).clamp(0, 1)
    a, b = _bilinear(env.lut, nv[0]*(env.lut.shape[2]-1), r[0]*(env.lut.shape[1]-1))
    reflection = 2*nv*n-v
    lod = r*(len(env.specular)-1)
    spec = sum(sample(level, reflection)*(1-(lod-i).abs()).clamp_min(0)
               for i, level in enumerate(env.specular))
    diffuse = sample(env.irradiance, n) * (c*.96*(1-m)/math.pi)
    rgb = diffuse + spec*((.04*(1-m)+c*m)*a+b)
    return torch.where(nv > 0, rgb, torch.zeros_like(rgb))
