"""Multi-view PBR texture baking utilities for ascend-diffrast.

Implements three modern baking primitives on top of v0.5.0 NPU operators:
1. 1-Pass Adjoint Warm-Start (exact linear adjoint A^T via trilinear backward)
2. Laplacian Mipmapping (multi-scale preconditioned texture pyramid)
3. Pyramid Pull-Push UV gutter padding (O(log N) seamless padding, 100% covered preservation)

Default policy note: this high-level PBR layer intentionally defaults to
``backend="v05"`` and ``boundary_mode="clamp"`` for UV atlas baking, whereas
the core sampling operators in ``ascend_diffrast.mipmap`` and
``ascend_diffrast.texture`` default to ``backend="v03"`` and
``boundary_mode="wrap"``.
"""

from dataclasses import dataclass, field
import math
import os
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mipmap import (
    _estimate_fine_tiles,
    _validate_storage_dtype,
    create_trilinear_plan_cache,
    resolve_trilinear_backend,
    trilinear_texture,
)

__all__ = [
    "PBRChannelSpec",
    "CameraBatch",
    "PreparedGeometry",
    "LaplacianTexturePyramid",
    "VectorAdam",
    "MultiViewPBRBaker",
    "compute_view_weights",
    "view_weighted_loss",
    "adjoint_warm_start",
    "pull_push_uv_pad",
    "uv_tv_loss",
    "filter_triangles_for_view",
    "prepare_multiview_geometry",
    "unpack_pbr_atlas",
    "export_pbr_maps",
    "export_glb",
]

_SAFE_UB_BYTES = 224 * 1024
_DEFAULT_COARSE_BUDGET_BYTES = 81920


class _V05PlanCacheHolder:
    """Lightweight plan_cache holder for v05 multi-channel / large-atlas dispatch."""

    pass


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


@dataclass(frozen=True)
class PBRChannelSpec:
    """Channel layout specification for SoA [C, H, W] PBR texture atlases."""

    name: str
    channels: int
    slices: Dict[str, Tuple[int, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.channels) is not int or self.channels < 1 or self.channels > 16:
            raise ValueError(f"PBRChannelSpec channels must be an integer in [1, 16], got {self.channels}")
        for key, span in self.slices.items():
            if len(span) != 2:
                raise ValueError(f"Slice for '{key}' must be a (start, end) tuple")
            s, e = int(span[0]), int(span[1])
            if s < 0 or e <= s or e > self.channels:
                raise ValueError(f"Invalid channel slice '{key}': ({s}, {e}) for C={self.channels}")

    @classmethod
    def rgb(cls) -> "PBRChannelSpec":
        return cls(name="RGB", channels=3, slices={"albedo": (0, 3)})

    @classmethod
    def rgba(cls) -> "PBRChannelSpec":
        return cls(name="RGBA", channels=4, slices={"albedo": (0, 3), "alpha": (3, 4)})

    @classmethod
    def pbr_mr(cls) -> "PBRChannelSpec":
        return cls(
            name="PBR_MR",
            channels=5,
            slices={"albedo": (0, 3), "roughness": (3, 4), "metallic": (4, 5)},
        )

    @classmethod
    def pbr_full(cls) -> "PBRChannelSpec":
        return cls(
            name="PBR_FULL",
            channels=8,
            slices={
                "albedo": (0, 3),
                "normal": (3, 6),
                "roughness": (6, 7),
                "metallic": (7, 8),
            },
        )

    @classmethod
    def custom(
        cls,
        channels: int,
        slices: Optional[Dict[str, Tuple[int, int]]] = None,
        name: Optional[str] = None,
    ) -> "PBRChannelSpec":
        if type(channels) is not int:
            raise ValueError(f"PBRChannelSpec channels must be an integer in [1, 16], got {channels!r}")
        if slices is None:
            slices = {"features": (0, channels)}
        return cls(name=name or f"CUSTOM_{channels}", channels=channels, slices=dict(slices))

    def validate_for_v05(self, height: int, width: int, coarse_budget_bytes: int = _DEFAULT_COARSE_BUDGET_BYTES) -> None:
        if height < 1 or width < 1:
            raise ValueError(f"Atlas resolution must be >= 1x1, got {height}x{width}")
        if coarse_budget_bytes < 0 or coarse_budget_bytes > 128 * 1024:
            raise ValueError(f"coarse_budget_bytes={coarse_budget_bytes} out of safe UB bounds")
        tile_elems = _align_up(self.channels * 1096, 128)
        tile_bytes = tile_elems * 4
        # v0.5.0 UB budget: swizzled tile + grad tile + 256-px batch scratch must fit in 224 KiB.
        required_ub = 2 * tile_bytes + 16 * 1024
        if required_ub > _SAFE_UB_BYTES:
            raise ValueError(
                f"Channel count C={self.channels} exceeds v0.5.0 UB budget ({required_ub} > {_SAFE_UB_BYTES} B)"
            )


PBRChannelSpec.RGB = PBRChannelSpec.rgb()
PBRChannelSpec.RGBA = PBRChannelSpec.rgba()
PBRChannelSpec.PBR_MR = PBRChannelSpec.pbr_mr()
PBRChannelSpec.PBR_FULL = PBRChannelSpec.pbr_full()


@dataclass
class CameraBatch:
    """Multi-view camera batch descriptor."""

    mvp: torch.Tensor  # [V, 4, 4]
    cam_pos: torch.Tensor  # [V, 3]
    resolution: Tuple[int, int]  # (H, W)

    def __post_init__(self) -> None:
        if self.mvp.dim() != 3 or self.mvp.shape[1:] != (4, 4):
            raise ValueError(f"mvp must have shape [V, 4, 4], got {tuple(self.mvp.shape)}")
        if self.cam_pos.dim() != 2 or self.cam_pos.shape[0] != self.mvp.shape[0] or self.cam_pos.shape[1] != 3:
            raise ValueError(f"cam_pos must have shape [{self.mvp.shape[0]}, 3], got {tuple(self.cam_pos.shape)}")
        h, w = int(self.resolution[0]), int(self.resolution[1])
        if h < 1 or w < 1:
            raise ValueError(f"resolution must be >= 1x1, got {self.resolution}")
        self.resolution = (h, w)

    @property
    def num_views(self) -> int:
        return int(self.mvp.shape[0])


@dataclass
class PreparedGeometry:
    """Pre-rasterized multi-view geometry and plan cache for frozen_geometry=True baking."""

    rast_soa: torch.Tensor  # [4, N]
    uv_soa: torch.Tensor  # [2, N]
    lod: Optional[torch.Tensor]  # [N] or None
    uv_da: Optional[torch.Tensor]  # [4, N] or None
    world_normals: torch.Tensor  # [3, N]
    view_dirs: torch.Tensor  # [3, N]
    view_weights: torch.Tensor  # [N]
    atlas_shape: Tuple[int, int]
    channels: int
    backend: str
    plan_cache: object
    boundary_mode: str = "clamp"
    coarse_budget_bytes: int = _DEFAULT_COARSE_BUDGET_BYTES
    storage_dtype: str = "fp32"


def compute_view_weights(
    world_normals: torch.Tensor,
    view_dirs: torch.Tensor,
    tri_id: torch.Tensor,
    *,
    power: float = 2.0,
    min_cos: float = 0.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute numerically safe N*V view weights of shape [N] for active pixels."""
    if world_normals.dim() != 2 or world_normals.shape[0] != 3:
        raise ValueError(f"world_normals must have shape [3, N], got {tuple(world_normals.shape)}")
    if view_dirs.shape != world_normals.shape:
        raise ValueError(f"view_dirs shape {tuple(view_dirs.shape)} must match world_normals {tuple(world_normals.shape)}")
    n_px = world_normals.shape[1]
    if tri_id.numel() != n_px:
        raise ValueError(f"tri_id numel ({tri_id.numel()}) must match N ({n_px})")

    tri_flat = tri_id.reshape(-1)
    active = (tri_flat > 0.5).to(dtype=world_normals.dtype)

    n_norm = torch.linalg.vector_norm(world_normals, dim=0, keepdim=True)
    v_norm = torch.linalg.vector_norm(view_dirs, dim=0, keepdim=True)
    n_valid = (n_norm.squeeze(0) > eps) & (v_norm.squeeze(0) > eps)

    n_unit = world_normals / n_norm.clamp_min(eps)
    v_unit = view_dirs / v_norm.clamp_min(eps)
    cos_nv = (n_unit * v_unit).sum(dim=0)
    cos_nv = torch.where(n_valid, cos_nv, torch.zeros_like(cos_nv))
    if min_cos > 0.0:
        cos_nv = torch.where(cos_nv >= float(min_cos), cos_nv, torch.zeros_like(cos_nv))
    cos_pos = cos_nv.clamp_min(0.0)
    w = cos_pos.pow(float(power)) * active
    return torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)


def view_weighted_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    *,
    loss_type: str = "l1",
    huber_delta: float = 0.1,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute view-weighted L1/MSE/Huber loss over [C, N] with safe zero-mask handling."""
    if pred.shape != target.shape or pred.dim() != 2:
        raise ValueError(f"pred and target must share shape [C, N], got {tuple(pred.shape)} vs {tuple(target.shape)}")
    c, n = pred.shape
    w = weights.reshape(1, n).to(dtype=pred.dtype, device=pred.device).clamp_min(0.0)
    diff = pred - target

    mode = loss_type.lower()
    if mode == "l1":
        elem = diff.abs()
    elif mode == "mse":
        elem = diff * diff
    elif mode == "huber":
        elem = F.smooth_l1_loss(pred, target, reduction="none", beta=float(huber_delta))
    else:
        raise ValueError(f"Unsupported loss_type '{loss_type}'; expected 'l1', 'mse', or 'huber'")

    w_sum = w.sum()
    weighted_sum = (elem * w).sum()
    denom = (w_sum * float(c)).clamp_min(eps)
    # When w_sum == 0, return 0.0 attached to pred so backward() remains valid without NaN.
    zero_fallback = pred.sum() * 0.0
    return torch.where(w_sum > 0.0, weighted_sum / denom, zero_fallback)


def adjoint_warm_start(
    target_img: torch.Tensor,
    weights: torch.Tensor,
    tex_shape: Tuple[int, int],
    uv_soa: Optional[torch.Tensor] = None,
    rast_soa: Optional[torch.Tensor] = None,
    *,
    adjoint_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    lod: Optional[torch.Tensor] = None,
    uv_da: Optional[torch.Tensor] = None,
    boundary_mode: Union[str, int] = "clamp",
    backend: str = "v05",
    plan_cache=None,
    frozen_geometry: bool = True,
    eps: float = 1e-6,
    coverage_threshold: float = 1e-6,
    storage_dtype: str = "fp32",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """1-Pass Adjoint Warm-Start: T_init = A^T(W * I_target) / (A^T(W) + eps).

    Returns (T_init [C, H, W], coverage_mask [1, H, W]).
    """
    if target_img.dim() != 2:
        raise ValueError(f"target_img must have shape [C, N], got {tuple(target_img.shape)}")
    channels, n_px = target_img.shape
    h, w = int(tex_shape[0]), int(tex_shape[1])
    if h < 1 or w < 1:
        raise ValueError(f"tex_shape must be >= 1x1, got {tex_shape}")
    w_flat = weights.reshape(1, n_px).to(dtype=target_img.dtype, device=target_img.device).clamp_min(0.0)
    weighted_target = target_img * w_flat
    w_broadcast = w_flat.expand(channels, n_px)

    if adjoint_fn is not None:
        num = adjoint_fn(weighted_target)
        den = adjoint_fn(w_broadcast)
    else:
        if uv_soa is None or rast_soa is None:
            raise ValueError("uv_soa and rast_soa are required when adjoint_fn is None")
        probe_tex = torch.zeros((channels, h, w), device=target_img.device, dtype=target_img.dtype, requires_grad=True)
        out = trilinear_texture(
            probe_tex,
            uv_soa,
            rast_soa,
            lod=lod,
            uv_da=uv_da,
            boundary_mode=boundary_mode,
            backend=backend,
            plan_cache=plan_cache,
            frozen_geometry=frozen_geometry,
            storage_dtype=storage_dtype,
        )
        num = torch.autograd.grad(out, probe_tex, weighted_target, retain_graph=True)[0]
        den = torch.autograd.grad(out, probe_tex, w_broadcast, retain_graph=False)[0]

    if num.shape != (channels, h, w) or den.shape != (channels, h, w):
        raise ValueError(
            f"Adjoint returned unexpected shapes {tuple(num.shape)} / {tuple(den.shape)}, expected {(channels, h, w)}"
        )

    den_scalar = den.mean(dim=0, keepdim=True)  # [1, H, W]
    coverage_mask = (den_scalar > float(coverage_threshold)).to(dtype=target_img.dtype)
    t_init = torch.where(den > float(coverage_threshold), num / (den + float(eps)), torch.zeros_like(num))
    t_init = torch.nan_to_num(t_init, nan=0.0, posinf=0.0, neginf=0.0)
    return t_init, coverage_mask


def pull_push_uv_pad(
    atlas: torch.Tensor,
    mask: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """O(log N) pyramid Pull-Push UV gutter fill preserving 100% of covered texels."""
    if atlas.dim() != 3:
        raise ValueError(f"atlas must have shape [C, H, W], got {tuple(atlas.shape)}")
    c, h, w = atlas.shape
    if mask.dim() == 2:
        m = mask.unsqueeze(0)
    elif mask.dim() == 3 and mask.shape[0] == 1:
        m = mask
    else:
        raise ValueError(f"mask must have shape [H, W] or [1, H, W], got {tuple(mask.shape)}")
    if m.shape[1:] != (h, w):
        raise ValueError(f"mask spatial shape {tuple(m.shape[1:])} must match atlas {(h, w)}")

    covered = (m > 0.0).to(dtype=atlas.dtype, device=atlas.device)
    cur_val = atlas * covered
    cur_w = covered

    # Pull phase: 2x2 box sums down to 1x1 (handles NPOT dimensions via 1-texel zero pad).
    pyramid: List[Tuple[torch.Tensor, torch.Tensor, int, int]] = [(cur_val, cur_w, h, w)]
    ch, cw = h, w
    while ch > 1 or cw > 1:
        ph = ch % 2
        pw = cw % 2
        v_in = cur_val.unsqueeze(0)
        w_in = cur_w.unsqueeze(0)
        if ph or pw:
            v_in = F.pad(v_in, (0, pw, 0, ph), mode="constant", value=0.0)
            w_in = F.pad(w_in, (0, pw, 0, ph), mode="constant", value=0.0)
        # 2x2 sum = avg_pool2d * 4.0 (safe for 1xN / Nx1 when padded to even).
        sum_v = F.avg_pool2d(v_in, kernel_size=2, stride=2).squeeze(0) * 4.0
        sum_w = F.avg_pool2d(w_in, kernel_size=2, stride=2).squeeze(0) * 4.0
        has_w = sum_w > 0.0
        next_val = torch.where(has_w, sum_v / sum_w.clamp_min(eps), torch.zeros_like(sum_v))
        next_w = has_w.to(dtype=atlas.dtype)
        ch, cw = next_val.shape[1], next_val.shape[2]
        pyramid.append((next_val, next_w, ch, cw))
        cur_val, cur_w = next_val, next_w

    # Push phase: propagate coarse fills up while keeping covered texels exact.
    cur_push = pyramid[-1][0]
    for lv in range(len(pyramid) - 2, -1, -1):
        val_l, w_l, hl, wl = pyramid[lv]
        up = F.interpolate(cur_push.unsqueeze(0), size=(hl, wl), mode="bilinear", align_corners=False).squeeze(0)
        cur_push = torch.where(w_l > 0.0, val_l, up)

    return torch.nan_to_num(torch.where(covered > 0.0, atlas, cur_push), nan=0.0, posinf=0.0, neginf=0.0)


def uv_tv_loss(atlas: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """2D Total Variation regularizer over [C, H, W] atlas (optional spatial mask)."""
    if atlas.dim() != 3:
        raise ValueError(f"atlas must have shape [C, H, W], got {tuple(atlas.shape)}")
    _, h, w = atlas.shape
    total = atlas.sum() * 0.0
    if h > 1:
        dy = (atlas[:, 1:, :] - atlas[:, :-1, :]).abs()
        if mask is not None:
            m = mask.reshape(1, h, w)
            wy = m[:, 1:, :] * m[:, :-1, :]
            total = total + (dy * wy).mean()
        else:
            total = total + dy.mean()
    if w > 1:
        dx = (atlas[:, :, 1:] - atlas[:, :, :-1]).abs()
        if mask is not None:
            m = mask.reshape(1, h, w)
            wx = m[:, :, 1:] * m[:, :, :-1]
            total = total + (dx * wx).mean()
        else:
            total = total + dx.mean()
    return total


class LaplacianTexturePyramid(nn.Module):
    """Multi-scale Laplacian residual parameterization for [C, H, W] textures (POT & NPOT)."""

    def __init__(
        self,
        channels: int,
        height: int,
        width: int,
        *,
        min_size: int = 4,
        max_levels: Optional[int] = None,
        device: Optional[Union[torch.device, str]] = None,
        dtype: torch.dtype = torch.float32,
        init_value: float = 0.0,
    ) -> None:
        super().__init__()
        if channels < 1 or height < 1 or width < 1:
            raise ValueError("channels, height, and width must be >= 1")
        self.channels = int(channels)
        self.height = int(height)
        self.width = int(width)

        shapes: List[Tuple[int, int]] = [(self.height, self.width)]
        while (shapes[-1][0] > min_size or shapes[-1][1] > min_size) and (
            max_levels is None or len(shapes) < max_levels
        ):
            nh = max(1, (shapes[-1][0] + 1) // 2)
            nw = max(1, (shapes[-1][1] + 1) // 2)
            if (nh, nw) == shapes[-1]:
                break
            shapes.append((nh, nw))
        self.level_shapes: List[Tuple[int, int]] = shapes

        params: List[nn.Parameter] = []
        for idx, (lh, lw) in enumerate(shapes):
            val = float(init_value) if idx == len(shapes) - 1 else 0.0
            t = torch.full((self.channels, lh, lw), val, device=device, dtype=dtype)
            params.append(nn.Parameter(t))
        self.levels = nn.ParameterList(params)

    @property
    def num_levels(self) -> int:
        return len(self.levels)

    def reconstruct(self) -> torch.Tensor:
        """Reconstruct [C, H, W] texture from coarse level up to level 0."""
        x = self.levels[-1]
        for idx in range(len(self.levels) - 2, -1, -1):
            lh, lw = self.level_shapes[idx]
            up = F.interpolate(x.unsqueeze(0), size=(lh, lw), mode="bilinear", align_corners=False).squeeze(0)
            x = up + self.levels[idx]
        return x

    @torch.no_grad()
    def init_from_texture(self, tex: torch.Tensor) -> None:
        """Decompose tex [C, H, W] into Laplacian residuals so reconstruct() == tex."""
        expected = (self.channels, self.height, self.width)
        if tex.shape != expected:
            raise ValueError(f"Expected texture shape {expected}, got {tuple(tex.shape)}")
        base: List[torch.Tensor] = [tex.detach().to(device=self.levels[0].device, dtype=self.levels[0].dtype)]
        for idx in range(1, len(self.level_shapes)):
            lh, lw = self.level_shapes[idx]
            down = F.interpolate(base[-1].unsqueeze(0), size=(lh, lw), mode="bilinear", align_corners=False).squeeze(0)
            base.append(down)

        self.levels[-1].copy_(base[-1])
        for idx in range(len(self.level_shapes) - 2, -1, -1):
            lh, lw = self.level_shapes[idx]
            up = F.interpolate(
                base[idx + 1].unsqueeze(0), size=(lh, lw), mode="bilinear", align_corners=False
            ).squeeze(0)
            self.levels[idx].copy_(base[idx] - up)


class VectorAdam(torch.optim.Optimizer):
    """Rotation-invariant Adam optimizer for 3D vectors (normals, positions).

    Shares the second moment v_t across vector coordinates along `axis` (using ||g||_2^2)
    so step directions of 3D vectors remain invariant under coordinate rotations.
    Optionally applies vector second moment only to `vector_slice` along axis 0 (e.g. normal
    channels (3, 6) inside a [C, H, W] PBR atlas) while keeping scalar Adam for other channels.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        axis: int = 0,
        vector_slice: Optional[Tuple[int, int]] = None,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameters: {betas}")
        defaults = dict(lr=lr, betas=betas, eps=eps, axis=int(axis), vector_slice=vector_slice)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            axis = group["axis"]
            vslice = group["vector_slice"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("VectorAdam does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1
                step_t = state["step"]

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                if vslice is not None and axis == 0 and p.dim() >= 1:
                    s0, s1 = int(vslice[0]), int(vslice[1])
                    grad_sq = grad.mul(grad)
                    if s0 < s1 and s1 <= p.shape[0]:
                        v_norm_sq = grad_sq[s0:s1].sum(dim=0, keepdim=True).expand(s1 - s0, *grad_sq.shape[1:])
                        grad_sq = grad_sq.clone()
                        grad_sq[s0:s1] = v_norm_sq
                else:
                    grad_sq = grad.mul(grad).sum(dim=axis, keepdim=True).expand_as(grad)

                exp_avg_sq.mul_(beta2).add_(grad_sq, alpha=1.0 - beta2)

                bias_correction1 = 1.0 - (beta1 ** step_t)
                bias_correction2 = 1.0 - (beta2 ** step_t)
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                step_size = lr / bias_correction1
                p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def filter_triangles_for_view(
    clip_pos: torch.Tensor,
    pos_world: torch.Tensor,
    tri: torch.Tensor,
    cam_pos: torch.Tensor,
    *,
    cull_frustum: bool = True,
    cull_backfaces: bool = False,
) -> torch.Tensor:
    """Filter out off-frustum and/or backfacing triangles for one view in pure PyTorch."""
    if tri.numel() == 0 or (not cull_frustum and not cull_backfaces):
        return tri

    tri_l = tri.long()
    keep = torch.ones((tri_l.shape[0],), dtype=torch.bool, device=tri.device)

    if cull_frustum:
        c0 = clip_pos[tri_l[:, 0]]
        c1 = clip_pos[tri_l[:, 1]]
        c2 = clip_pos[tri_l[:, 2]]
        # A triangle is completely outside if all 3 vertices violate the same clip plane.
        out_w = (c0[:, 3] <= 0.0) & (c1[:, 3] <= 0.0) & (c2[:, 3] <= 0.0)
        out_l = (c0[:, 0] < -c0[:, 3]) & (c1[:, 0] < -c1[:, 3]) & (c2[:, 0] < -c2[:, 3])
        out_r = (c0[:, 0] > c0[:, 3]) & (c1[:, 0] > c1[:, 3]) & (c2[:, 0] > c2[:, 3])
        out_b = (c0[:, 1] < -c0[:, 3]) & (c1[:, 1] < -c1[:, 3]) & (c2[:, 1] < -c2[:, 3])
        out_t = (c0[:, 1] > c0[:, 3]) & (c1[:, 1] > c1[:, 3]) & (c2[:, 1] > c2[:, 3])
        out_n = (c0[:, 2] < -c0[:, 3]) & (c1[:, 2] < -c1[:, 3]) & (c2[:, 2] < -c2[:, 3])
        out_f = (c0[:, 2] > c0[:, 3]) & (c1[:, 2] > c1[:, 3]) & (c2[:, 2] > c2[:, 3])
        keep = keep & ~(out_w | out_l | out_r | out_b | out_t | out_n | out_f)

    if cull_backfaces:
        p0 = pos_world[tri_l[:, 0]]
        p1 = pos_world[tri_l[:, 1]]
        p2 = pos_world[tri_l[:, 2]]
        face_n = torch.cross(p1 - p0, p2 - p0, dim=-1)
        to_cam = cam_pos.reshape(1, 3) - p0
        keep = keep & ((face_n * to_cam).sum(dim=-1) > 0.0)

    return tri[keep].contiguous()


def prepare_multiview_geometry(
    pos_world: torch.Tensor,
    tri: torch.Tensor,
    vtx_uv: torch.Tensor,
    vtx_normals: torch.Tensor,
    cameras: CameraBatch,
    atlas_shape: Tuple[int, int],
    spec: PBRChannelSpec,
    *,
    boundary_mode: str = "clamp",
    view_power: float = 2.0,
    min_cos: float = 0.0,
    coarse_budget_bytes: int = _DEFAULT_COARSE_BUDGET_BYTES,
    cull_frustum: bool = True,
    cull_backfaces: bool = False,
    storage_dtype: str = "fp32",
) -> PreparedGeometry:
    """Pre-rasterize all views and build static plan_cache for frozen_geometry=True baking."""
    import ascend_diffrast as dr

    spec.validate_for_v05(atlas_shape[0], atlas_shape[1], coarse_budget_bytes)
    storage_dtype_id = _validate_storage_dtype(storage_dtype)
    dev = pos_world.device
    if dev.type != "npu":
        raise RuntimeError("MIPMAP_NPU_UNAVAILABLE: prepare_multiview_geometry requires NPU tensors")

    num_v = cameras.num_views
    h_img, w_img = cameras.resolution
    pos_h = torch.cat([pos_world, torch.ones_like(pos_world[:, :1])], dim=1)  # [Nv, 4]
    uv3 = torch.cat([vtx_uv, torch.zeros_like(vtx_uv[:, :1])], dim=1).contiguous() if vtx_uv.shape[1] == 2 else vtx_uv

    rast_list, uv_list, n_list, v_list = [], [], [], []
    with torch.no_grad():
        for vi in range(num_v):
            clip = torch.matmul(pos_h, cameras.mvp[vi].t()).contiguous()
            tri_v = filter_triangles_for_view(
                clip, pos_world, tri, cameras.cam_pos[vi],
                cull_frustum=cull_frustum, cull_backfaces=cull_backfaces,
            )
            if tri_v.shape[0] == 0:
                n_pix = h_img * w_img
                rast_list.append(torch.zeros((4, n_pix), device=dev, dtype=torch.float32))
                uv_list.append(torch.zeros((2, n_pix), device=dev, dtype=torch.float32))
                n_list.append(torch.zeros((3, n_pix), device=dev, dtype=torch.float32))
                v_list.append(torch.zeros((3, n_pix), device=dev, dtype=torch.float32))
                continue
            rast = dr.rasterize(clip, tri_v, (h_img, w_img))  # [4, H*W]
            uv = dr.interpolate(uv3, rast, tri_v, (h_img, w_img))[:2]  # [2, H*W]
            nrm = dr.interpolate(vtx_normals, rast, tri_v, (h_img, w_img))  # [3, H*W]
            wpos = dr.interpolate(pos_world, rast, tri_v, (h_img, w_img))  # [3, H*W]
            vdir = cameras.cam_pos[vi].reshape(3, 1) - wpos
            rast_list.append(rast)
            uv_list.append(uv)
            n_list.append(nrm)
            v_list.append(vdir)

    rast_soa = torch.cat(rast_list, dim=1).contiguous()
    uv_soa = torch.cat(uv_list, dim=1).contiguous()
    world_normals = torch.cat(n_list, dim=1).contiguous()
    view_dirs = torch.cat(v_list, dim=1).contiguous()
    view_weights = compute_view_weights(
        world_normals, view_dirs, rast_soa[3], power=view_power, min_cos=min_cos
    )
    lod = torch.zeros_like(rast_soa[3])

    ah, aw = int(atlas_shape[0]), int(atlas_shape[1])
    backend = resolve_trilinear_backend(ah, aw, spec.channels, coarse_budget_bytes, "auto", storage_dtype_id)
    use_v05 = backend == "v05"
    n_total = int(uv_soa.shape[1])
    if use_v05:
        plan_cache = _V05PlanCacheHolder()
    else:
        plan_cache = create_trilinear_plan_cache(
            (ah, aw),
            n_total,
            device=dev,
            boundary_mode=boundary_mode,
            coarse_budget_bytes=coarse_budget_bytes,
            frozen_geometry=True,
        )

    return PreparedGeometry(
        rast_soa=rast_soa,
        uv_soa=uv_soa,
        lod=lod,
        uv_da=None,
        world_normals=world_normals,
        view_dirs=view_dirs,
        view_weights=view_weights,
        atlas_shape=(ah, aw),
        channels=spec.channels,
        backend=backend,
        plan_cache=plan_cache,
        boundary_mode=boundary_mode,
        coarse_budget_bytes=coarse_budget_bytes,
        storage_dtype=storage_dtype,
    )


class MultiViewPBRBaker:
    """High-level multi-view PBR texture baker with v0.6 modern pipeline and v0.4 baseline toggle."""

    def __init__(
        self,
        spec: PBRChannelSpec,
        atlas_shape: Tuple[int, int],
        *,
        init_mode: str = "adjoint",
        param_mode: str = "laplacian",
        pull_push: bool = True,
        loss_type: str = "l1",
        tv_weight: float = 0.0,
        lr: float = 0.05,
        laplacian_min_size: int = 4,
        storage_dtype: str = "fp32",
        use_vector_adam_for_normals: bool = True,
        adjoint_lr_scale: float = 0.15,
        keep_best: bool = True,
        cosine_decay: bool = True,
    ) -> None:
        if init_mode not in ("adjoint", "gray"):
            raise ValueError(f"init_mode must be 'adjoint' or 'gray', got '{init_mode}'")
        if param_mode not in ("laplacian", "flat"):
            raise ValueError(f"param_mode must be 'laplacian' or 'flat', got '{param_mode}'")
        _validate_storage_dtype(storage_dtype)
        if not math.isfinite(adjoint_lr_scale) or adjoint_lr_scale < 0:
            raise ValueError("adjoint_lr_scale must be finite and nonnegative")
        self.adjoint_lr_scale = float(adjoint_lr_scale)
        self.keep_best = bool(keep_best)
        self.cosine_decay = bool(cosine_decay)
        self.spec = spec
        self.atlas_shape = (int(atlas_shape[0]), int(atlas_shape[1]))
        spec.validate_for_v05(self.atlas_shape[0], self.atlas_shape[1])
        self.init_mode = init_mode
        self.param_mode = param_mode
        self.pull_push = bool(pull_push)
        self.loss_type = loss_type
        self.tv_weight = float(tv_weight)
        self.lr = float(lr)
        self.laplacian_min_size = int(laplacian_min_size)
        self.storage_dtype = storage_dtype
        self.use_vector_adam_for_normals = bool(use_vector_adam_for_normals)

    def _adjoint_init(self, geom, target_img, active_backend, active_dtype):
        t_init, cov_mask = adjoint_warm_start(
            target_img,
            geom.view_weights,
            self.atlas_shape,
            geom.uv_soa,
            geom.rast_soa,
            lod=geom.lod,
            uv_da=geom.uv_da,
            boundary_mode=geom.boundary_mode,
            backend=active_backend,
            plan_cache=geom.plan_cache,
            frozen_geometry=True,
            storage_dtype=active_dtype,
        )
        if self.pull_push:
            t_init = pull_push_uv_pad(t_init, cov_mask)
        return t_init, cov_mask

    @torch.enable_grad()
    def adjoint_only(self, geom: PreparedGeometry, target_img: torch.Tensor) -> torch.Tensor:
        """Return the detached adjoint atlas without optimization or loss evaluation.

        Uses the configured pull-push and storage options. The adjoint requires
        autograd internally, so torch.inference_mode() is unsupported.
        """
        if self.init_mode != "adjoint":
            raise ValueError("adjoint_only requires init_mode='adjoint'")
        if geom.atlas_shape != self.atlas_shape or geom.channels != self.spec.channels:
            raise ValueError("Prepared geometry does not match the baker atlas")
        if target_img.shape != (self.spec.channels, geom.view_weights.numel()):
            raise ValueError("Expected target_img with shape [spec.channels, N]")
        dtype = self.storage_dtype if self.storage_dtype != "fp32" else geom.storage_dtype
        backend = "v05" if dtype != "fp32" else geom.backend
        atlas, _ = self._adjoint_init(geom, target_img, backend, dtype)
        return atlas.detach()

    def bake(
        self,
        geom: PreparedGeometry,
        target_img: torch.Tensor,
        *,
        steps: int = 25,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        dev = target_img.device
        ah, aw = self.atlas_shape
        c = self.spec.channels

        active_dtype = self.storage_dtype if self.storage_dtype != "fp32" else geom.storage_dtype
        active_backend = "v05" if active_dtype != "fp32" else geom.backend
        if self.init_mode == "adjoint":
            t_init, cov_mask = self._adjoint_init(geom, target_img, active_backend, active_dtype)
        else:
            t_init = torch.full((c, ah, aw), 0.5, device=dev, dtype=target_img.dtype)
            cov_mask = torch.zeros((1, ah, aw), device=dev, dtype=target_img.dtype)

        if self.param_mode == "laplacian":
            pyr = LaplacianTexturePyramid(
                c, ah, aw, min_size=self.laplacian_min_size, device=dev, dtype=target_img.dtype
            )
            pyr.init_from_texture(t_init)
            params = list(pyr.parameters())
            get_tex = pyr.reconstruct
        else:
            flat_tex = nn.Parameter(t_init.clone())
            params = [flat_tex]
            get_tex = lambda: flat_tex

        levels = pyr.num_levels if self.param_mode == "laplacian" else 1
        lr_eff = self.lr * (self.adjoint_lr_scale if self.init_mode == "adjoint" else 1.0) / levels
        if self.use_vector_adam_for_normals and "normal" in self.spec.slices:
            opt = VectorAdam(params, lr=lr_eff, axis=0, vector_slice=self.spec.slices["normal"])
        else:
            opt = torch.optim.Adam(params, lr=lr_eff)
        scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, int(steps)), eta_min=0.05 * lr_eff
        ) if self.cosine_decay else None)
        best_loss = float("inf")
        best_step = 0
        best_atlas = None
        loss_first = loss_last = 0.0
        # Evaluate step 0 and every post-update state, including the final one.
        for step_idx in range(int(steps) + 1):
            if step_idx == int(steps) and not self.keep_best and steps > 0:
                break
            opt.zero_grad()
            atlas = get_tex()
            pred = trilinear_texture(
                atlas, geom.uv_soa, geom.rast_soa, lod=geom.lod, uv_da=geom.uv_da,
                boundary_mode=geom.boundary_mode, backend=active_backend,
                plan_cache=geom.plan_cache, frozen_geometry=True,
                coarse_budget_bytes=geom.coarse_budget_bytes, storage_dtype=active_dtype,
            )
            loss = view_weighted_loss(pred, target_img, geom.view_weights, loss_type=self.loss_type)
            if self.tv_weight > 0.0:
                loss = loss + self.tv_weight * uv_tv_loss(atlas)
            val = float(loss.detach().item())
            if step_idx == 0:
                loss_first = val
            loss_last = val
            if self.keep_best and math.isfinite(val) and val < best_loss:
                best_loss, best_step = val, step_idx
                best_atlas = atlas.detach().clone()
            if step_idx == int(steps):
                break
            loss.backward()
            opt.step()
            if scheduler is not None:
                scheduler.step()

        with torch.no_grad():
            if self.keep_best:
                if best_atlas is None:
                    raise RuntimeError("No finite baking loss was observed")
                final_atlas = best_atlas
                loss_last = best_loss
            else:
                final_atlas = get_tex().detach()
                if self.pull_push and self.init_mode == "adjoint":
                    final_atlas = pull_push_uv_pad(final_atlas, cov_mask)
        return final_atlas, {"loss_start": loss_first, "loss_end": loss_last,
                             "best_step": best_step, "lr_eff": lr_eff, "num_levels": levels}



def unpack_pbr_atlas(
    atlas: torch.Tensor,
    spec: PBRChannelSpec,
    *,
    normals_in_minus1_1: bool = True,
    include_orm: bool = True,
    eps: float = 1e-8,
) -> Dict[str, torch.Tensor]:
    """Unpack SoA [C, H, W] atlas into named [C_k, H, W] PBR maps in [0, 1]."""
    if atlas.dim() != 3 or atlas.shape[0] != spec.channels:
        raise ValueError(f"Expected atlas shape [{spec.channels}, H, W], got {tuple(atlas.shape)}")
    maps: Dict[str, torch.Tensor] = {}
    for name, (s, e) in spec.slices.items():
        part = atlas[s:e]
        if name == "normal" and part.shape[0] == 3:
            vec = part if normals_in_minus1_1 else (part * 2.0 - 1.0)
            norm = torch.linalg.vector_norm(vec, dim=0, keepdim=True)
            unit = torch.where(norm > eps, vec / norm.clamp_min(eps), torch.tensor([0.0, 0.0, 1.0], device=vec.device, dtype=vec.dtype).reshape(3, 1, 1))
            maps[name] = (unit * 0.5 + 0.5).clamp(0.0, 1.0)
        else:
            maps[name] = part.clamp(0.0, 1.0)

    if include_orm and "roughness" in maps and "metallic" in maps:
        ao = torch.ones_like(maps["roughness"][:1])
        r = maps["roughness"][:1]
        m = maps["metallic"][:1]
        maps["metallicRoughness"] = torch.cat([ao, r, m], dim=0).clamp(0.0, 1.0)
    return maps


def export_pbr_maps(
    atlas: torch.Tensor,
    spec: PBRChannelSpec,
    out_dir: str,
    *,
    prefix: str = "baked",
    normals_in_minus1_1: bool = True,
    save_orm: bool = True,
) -> Dict[str, str]:
    """Export unpacked PBR maps to PNG files (requires optional Pillow)."""
    from PIL import Image
    import numpy as np

    os.makedirs(out_dir, exist_ok=True)
    maps = unpack_pbr_atlas(atlas.detach().cpu(), spec, normals_in_minus1_1=normals_in_minus1_1, include_orm=save_orm)
    written: Dict[str, str] = {}
    for key, t in maps.items():
        arr = (t.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).numpy()
        if arr.shape[0] == 1:
            img = Image.fromarray(arr[0], mode="L")
        elif arr.shape[0] == 3:
            img = Image.fromarray(np.transpose(arr, (1, 2, 0)), mode="RGB")
        elif arr.shape[0] == 4:
            img = Image.fromarray(np.transpose(arr, (1, 2, 0)), mode="RGBA")
        else:
            continue
        path = os.path.join(out_dir, f"{prefix}_{key}.png")
        img.save(path)
        written[key] = path
    return written


def export_glb(
    vertices,
    faces,
    uv,
    atlas: torch.Tensor,
    spec: PBRChannelSpec,
    out_path: str,
    *,
    normals_in_minus1_1: bool = True,
) -> str:
    """Export mesh + unpacked PBR textures as glTF 2.0 (.glb) via optional trimesh + Pillow."""
    import numpy as np
    from PIL import Image
    import trimesh

    maps = unpack_pbr_atlas(atlas.detach().cpu(), spec, normals_in_minus1_1=normals_in_minus1_1, include_orm=True)

    def _to_pil(t: torch.Tensor) -> Image.Image:
        arr = (t.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).numpy()
        if arr.shape[0] == 1:
            return Image.fromarray(arr[0], mode="L")
        if arr.shape[0] == 3:
            return Image.fromarray(np.transpose(arr, (1, 2, 0)), mode="RGB")
        return Image.fromarray(np.transpose(arr[:4], (1, 2, 0)), mode="RGBA")

    pbr_kwargs = {}
    if "albedo" in maps:
        pbr_kwargs["baseColorTexture"] = _to_pil(maps["albedo"])
    if "normal" in maps:
        pbr_kwargs["normalTexture"] = _to_pil(maps["normal"])
    if "metallicRoughness" in maps:
        pbr_kwargs["metallicRoughnessTexture"] = _to_pil(maps["metallicRoughness"])
    elif "roughness" in maps:
        pbr_kwargs["metallicRoughnessTexture"] = _to_pil(
            torch.cat([torch.ones_like(maps["roughness"][:1]), maps["roughness"][:1], torch.zeros_like(maps["roughness"][:1])], dim=0)
        )

    material = trimesh.visual.material.PBRMaterial(**pbr_kwargs)
    visual = trimesh.visual.TextureVisuals(uv=np.asarray(uv, dtype=np.float32), material=material)
    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int64),
        visual=visual,
        process=False,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    mesh.export(out_path)
    return out_path
