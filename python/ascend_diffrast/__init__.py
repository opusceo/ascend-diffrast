"""PyTorch + torch_npu autograd wrapper around pure Ascend C SIMD kernels."""

from __future__ import annotations

__version__ = "0.8.1"

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Tuple

import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

from ._native import NativeExtensionUnavailable, load_extension

_C, NATIVE_EXTENSION_AVAILABLE = load_extension()

_GRID_CACHE: dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_pixel_grid(H: int, W: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (H, W, str(device))
    cached = _GRID_CACHE.get(key)
    if cached is not None:
        return cached
    ys = torch.arange(H, device=device, dtype=torch.float32) + 0.5
    xs = torch.arange(W, device=device, dtype=torch.float32) + 0.5
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gx = gx.reshape(-1).contiguous()
    gy = gy.reshape(-1).contiguous()
    _GRID_CACHE[key] = (gx, gy)
    return gx, gy


def _pack_triangles(pos: torch.Tensor, tri: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Pack clip-space vertices [V, 4] and triangles [T, 3] into [T, 16] screen-space params."""
    va = pos[tri[:, 0]]
    vb = pos[tri[:, 1]]
    vc = pos[tri[:, 2]]
    qa = 1.0 / va[:, 3]
    qb = 1.0 / vb[:, 3]
    qc = 1.0 / vc[:, 3]
    ax = (va[:, 0] * qa + 1.0) * (W * 0.5)
    ay = (va[:, 1] * qa + 1.0) * (H * 0.5)
    bx = (vb[:, 0] * qb + 1.0) * (W * 0.5)
    by = (vb[:, 1] * qb + 1.0) * (H * 0.5)
    cx = (vc[:, 0] * qc + 1.0) * (W * 0.5)
    cy = (vc[:, 1] * qc + 1.0) * (H * 0.5)
    area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    valid = area.abs() > 1e-12
    safe_area = torch.where(valid, area, torch.ones_like(area))
    inv_area = torch.where(valid, 1.0 / safe_area, torch.zeros_like(area))

    def _top(x0: torch.Tensor, y0: torch.Tensor, x1: torch.Tensor, y1: torch.Tensor) -> torch.Tensor:
        dx = x1 - x0
        dy = y1 - y0
        return ((dy > 0.0) | ((dy == 0.0) & (dx < 0.0))).to(torch.float32)

    packed = torch.stack(
        [
            ax, ay, bx, by, cx, cy, inv_area,
            qa, qb, qc,
            va[:, 2] * qa, vb[:, 2] * qb, vc[:, 2] * qc,
            _top(bx, by, cx, cy), _top(cx, cy, ax, ay), _top(ax, ay, bx, by),
        ],
        dim=-1,
    )
    return packed.contiguous()


def _screen_grad_to_clip_grad(
    pos: torch.Tensor, tri: torch.Tensor, d_tri_screen: torch.Tensor, H: int, W: int
) -> torch.Tensor:
    """Convert [T, 16] screen-space grads (ax,ay,bx,by,cx,cy,qa,qb,qc) into clip-space [V, 4] on NPU."""
    g_pos = torch.zeros_like(pos)
    for k in range(3):
        vi = tri[:, k]
        v = pos[vi]
        inv_w = 1.0 / v[:, 3]
        inv_w2 = inv_w * inv_w
        gsx = d_tri_screen[:, 2 * k + 0]
        gsy = d_tri_screen[:, 2 * k + 1]
        gq = d_tri_screen[:, 6 + k]
        gx = gsx * (W * 0.5) * inv_w
        gy = gsy * (H * 0.5) * inv_w
        gw = -gsx * (W * 0.5 * v[:, 0]) * inv_w2 - gsy * (H * 0.5 * v[:, 1]) * inv_w2 - gq * inv_w2
        g_pos.index_add_(0, vi, torch.stack([gx, gy, torch.zeros_like(gx), gw], dim=-1))
    return g_pos


class _RasterizeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pos: torch.Tensor, tri: torch.Tensor, H: int, W: int, block_dim: int, enable_cull: bool):
        tri_i64 = tri.to(torch.int64)
        packed = _pack_triangles(pos.detach(), tri_i64, H, W)
        gx, gy = _get_pixel_grid(H, W, pos.device)
        rast_soa = _C.rasterize_fwd(packed, gx, gy, H, W, block_dim, enable_cull)
        ctx.save_for_backward(pos, tri_i64, packed, rast_soa)
        ctx.H, ctx.W, ctx.block_dim = H, W, block_dim
        return rast_soa

    @staticmethod
    def backward(ctx, grad_rast_soa: torch.Tensor):
        pos, tri_i64, packed, rast_soa = ctx.saved_tensors
        H, W, block_dim = ctx.H, ctx.W, ctx.block_dim
        gx, gy = _get_pixel_grid(H, W, pos.device)
        d_rast_uv = grad_rast_soa[:2].contiguous()
        d_tri_screen = _C.rasterize_bwd(packed, gx, gy, rast_soa, d_rast_uv, H, W, block_dim)
        g_pos = _screen_grad_to_clip_grad(pos, tri_i64, d_tri_screen, H, W)
        return g_pos, None, None, None, None, None


class _InterpolateFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attr: torch.Tensor, rast_soa: torch.Tensor, tri: torch.Tensor, H: int, W: int, block_dim: int):
        tri_i64 = tri.to(torch.int64)
        num_tris = tri_i64.shape[0]
        tri_attr = torch.zeros((num_tris, 16), device=attr.device, dtype=torch.float32)
        tri_attr[:, 0:3] = attr[tri_i64[:, 0]]
        tri_attr[:, 3:6] = attr[tri_i64[:, 1]]
        tri_attr[:, 6:9] = attr[tri_i64[:, 2]]
        img_soa = _C.interpolate_fwd(rast_soa.contiguous(), tri_attr, H, W, block_dim)
        ctx.save_for_backward(attr, rast_soa, tri_i64, tri_attr)
        ctx.H, ctx.W, ctx.block_dim = H, W, block_dim
        return img_soa

    @staticmethod
    def backward(ctx, grad_img_soa: torch.Tensor):
        attr, rast_soa, tri_i64, tri_attr = ctx.saved_tensors
        H, W, block_dim = ctx.H, ctx.W, ctx.block_dim
        d_tri_attr, d_rast_uv = _C.interpolate_bwd(
            rast_soa.contiguous(), grad_img_soa.contiguous(), tri_attr, H, W, block_dim
        )
        g_attr = torch.zeros_like(attr)
        g_attr.index_add_(0, tri_i64[:, 0], d_tri_attr[:, 0:3])
        g_attr.index_add_(0, tri_i64[:, 1], d_tri_attr[:, 3:6])
        g_attr.index_add_(0, tri_i64[:, 2], d_tri_attr[:, 6:9])
        g_rast = torch.zeros_like(rast_soa)
        g_rast[:2] = d_rast_uv
        return g_attr, g_rast, None, None, None, None


class _AntialiasFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        img_soa: torch.Tensor,
        rast_soa: torch.Tensor,
        pos: torch.Tensor,
        tri: torch.Tensor,
        H: int,
        W: int,
        block_dim: int,
        inplace_delta: bool = False,
    ):
        tri_i64 = tri.to(torch.int64)
        packed = _pack_triangles(pos.detach(), tri_i64, H, W)
        ctx.H, ctx.W, ctx.block_dim, ctx.inplace_delta = H, W, block_dim, bool(inplace_delta)
        if inplace_delta:
            if not img_soa.is_contiguous():
                raise ValueError("inplace_delta=True requires a contiguous img_soa tensor")
            out_soa, active_edges, core_counts, delta_buf = _C.antialias_sparse_delta_fwd(
                img_soa, rast_soa.contiguous(), packed, H, W, block_dim, 8192
            )
            ctx.mark_dirty(img_soa)
            ctx.save_for_backward(pos, tri_i64, packed, active_edges, core_counts, delta_buf)
            return out_soa
        out_soa = _C.antialias_fwd(img_soa.contiguous(), rast_soa.contiguous(), packed, H, W, block_dim)
        ctx.save_for_backward(img_soa, rast_soa, pos, tri_i64, packed)
        return out_soa

    @staticmethod
    def backward(ctx, grad_out_soa: torch.Tensor):
        H, W, block_dim = ctx.H, ctx.W, ctx.block_dim
        if ctx.inplace_delta:
            pos, tri_i64, packed, active_edges, core_counts, delta_buf = ctx.saved_tensors
            d_img_soa, d_tri_screen = _C.antialias_sparse_delta_bwd(
                grad_out_soa.clone(memory_format=torch.contiguous_format), packed, active_edges, core_counts, delta_buf, H, W, block_dim
            )
            g_pos_aa = _screen_grad_to_clip_grad(pos, tri_i64, d_tri_screen, H, W)
            return d_img_soa, None, g_pos_aa, None, None, None, None, None
        img_soa, rast_soa, pos, tri_i64, packed = ctx.saved_tensors
        d_img_soa, d_tri_screen = _C.antialias_bwd(
            grad_out_soa.contiguous(), img_soa.contiguous(), rast_soa.contiguous(), packed, H, W, block_dim
        )
        g_pos_aa = _screen_grad_to_clip_grad(pos, tri_i64, d_tri_screen, H, W)
        return d_img_soa, None, g_pos_aa, None, None, None, None, None


def _validate_resolution(resolution: Tuple[int, int]) -> Tuple[int, int]:
    if not isinstance(resolution, (tuple, list)) or len(resolution) != 2:
        raise ValueError("resolution must be a 2-tuple (H, W)")
    h, w = resolution
    if (
        isinstance(h, bool) or not isinstance(h, int)
        or isinstance(w, bool) or not isinstance(w, int)
        or h < 1 or w < 1
    ):
        raise ValueError("resolution dimensions (H, W) must be positive integers")
    return h, w


def _validate_block_dim(block_dim: int) -> int:
    if isinstance(block_dim, bool) or not isinstance(block_dim, int) or not 1 <= block_dim <= 32:
        raise ValueError("block_dim must be an integer in [1, 32]")
    return block_dim


def _validate_tri_tensor(tri: torch.Tensor, device: torch.device) -> None:
    if not isinstance(tri, torch.Tensor):
        raise ValueError("tri must be a torch.Tensor")
    if tri.dtype not in (torch.int32, torch.int64):
        raise ValueError("tri must be an int32 or int64 tensor")
    if tri.dim() != 2 or tri.shape[1] != 3 or tri.shape[0] < 1:
        raise ValueError("tri must be a nonempty tensor of shape [T, 3]")
    if tri.device != device:
        raise ValueError("Expected inputs on the same device")


def _check_fp32_tensor(tensor: torch.Tensor, name: str) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if tensor.dtype != torch.float32:
        raise ValueError(f"{name} must be float32")


_ALLOW_CPU_SELF_TEST: ContextVar[bool] = ContextVar("_ALLOW_CPU_SELF_TEST", default=False)


@contextmanager
def _cpu_self_test_context():
    """Explicit opt-in scope for self_test(device='cpu') against a mocked extension."""
    token = _ALLOW_CPU_SELF_TEST.set(True)
    try:
        yield
    finally:
        _ALLOW_CPU_SELF_TEST.reset(token)


def _check_npu_fp32_tensor(tensor: torch.Tensor, name: str) -> None:
    _check_fp32_tensor(tensor, name)
    if tensor.device.type != "npu" and not _ALLOW_CPU_SELF_TEST.get():
        raise ValueError(f"{name} must be on NPU (got {tensor.device.type}); no CPU fallback")


def rasterize(
    pos: torch.Tensor,
    tri: torch.Tensor,
    resolution: Tuple[int, int],
    block_dim: int = 32,
    enable_cull: bool = True,
) -> torch.Tensor:
    H, W = _validate_resolution(resolution)
    bdim = _validate_block_dim(block_dim)
    if not isinstance(enable_cull, bool):
        raise ValueError("enable_cull must be a bool")
    _check_npu_fp32_tensor(pos, "pos")
    if pos.dim() != 2 or pos.shape[1] != 4:
        raise ValueError("pos must have shape [V, 4]")
    _validate_tri_tensor(tri, pos.device)
    return _RasterizeFn.apply(pos, tri, H, W, bdim, enable_cull)


def interpolate(
    attr: torch.Tensor,
    rast_soa: torch.Tensor,
    tri: torch.Tensor,
    resolution: Tuple[int, int],
    block_dim: int = 32,
) -> torch.Tensor:
    H, W = _validate_resolution(resolution)
    bdim = _validate_block_dim(block_dim)
    _check_npu_fp32_tensor(attr, "attr")
    if attr.dim() != 2 or attr.shape[1] != 3:
        raise ValueError("attr must have shape [V, 3]")
    _check_npu_fp32_tensor(rast_soa, "rast_soa")
    if rast_soa.dim() != 2 or rast_soa.shape != (4, H * W):
        raise ValueError(f"rast_soa must have shape [4, {H * W}]")
    if rast_soa.device != attr.device:
        raise ValueError("Expected inputs on the same device")
    _validate_tri_tensor(tri, attr.device)
    return _InterpolateFn.apply(attr, rast_soa, tri, H, W, bdim)


def antialias(
    img_soa: torch.Tensor,
    rast_soa: torch.Tensor,
    pos: torch.Tensor,
    tri: torch.Tensor,
    resolution: Tuple[int, int],
    block_dim: int = 32,
    inplace_delta: bool = False,
) -> torch.Tensor:
    H, W = _validate_resolution(resolution)
    bdim = _validate_block_dim(block_dim)
    if not isinstance(inplace_delta, bool):
        raise ValueError("inplace_delta must be a bool")
    _check_npu_fp32_tensor(img_soa, "img_soa")
    if img_soa.dim() != 2 or img_soa.shape != (3, H * W):
        raise ValueError(f"img_soa must have shape [3, {H * W}]")
    _check_npu_fp32_tensor(rast_soa, "rast_soa")
    if rast_soa.dim() != 2 or rast_soa.shape != (4, H * W):
        raise ValueError(f"rast_soa must have shape [4, {H * W}]")
    _check_npu_fp32_tensor(pos, "pos")
    if pos.dim() != 2 or pos.shape[1] != 4:
        raise ValueError("pos must have shape [V, 4]")
    if any(t.device != img_soa.device for t in (rast_soa, pos)):
        raise ValueError("Expected inputs on the same device")
    _validate_tri_tensor(tri, img_soa.device)
    return _AntialiasFn.apply(img_soa, rast_soa, pos, tri, H, W, bdim, inplace_delta)


from .fused import FusedRenderFunction, RenderWorkspace, fused_render  # noqa: E402
from .texture import texture  # noqa: E402
from .autopilot import hybrid_autopilot
from . import baking  # noqa: E402
from . import ibl, shading  # noqa: E402
from .baking import (  # noqa: E402
    CameraBatch,
    LaplacianTexturePyramid,
    MultiViewPBRBaker,
    PBRChannelSpec,
    PreparedGeometry,
    VectorAdam,
    adjoint_warm_start,
    compute_view_weights,
    export_glb,
    export_pbr_maps,
    filter_triangles_for_view,
    prepare_multiview_geometry,
    pull_push_uv_pad,
    unpack_pbr_atlas,
    uv_tv_loss,
    view_weighted_loss,
)
from .mipmap import (  # noqa: E402
    CLAMP,
    WRAP,
    MipmapUnavailableError,
    build_mipmap_pyramid,
    create_trilinear_plan_cache,
    get_trilinear_backend,
    mipmap_level,
    mipmap_level_backward,
    pullback_mipmap_pyramid,
    set_trilinear_backend,
    trilinear_backward,
    trilinear_forward,
    trilinear_texture,
    interpolate_trilinear,
)
from .selftest import self_test  # noqa: E402

__all__ = [
    "rasterize",
    "interpolate",
    "antialias",
    "texture",
    "WRAP",
    "CLAMP",
    "mipmap_level",
    "mipmap_level_backward",
    "build_mipmap_pyramid",
    "pullback_mipmap_pyramid",
    "create_trilinear_plan_cache",
    "get_trilinear_backend",
    "set_trilinear_backend",
    "trilinear_forward",
    "trilinear_backward",
    "trilinear_texture",
    "interpolate_trilinear",
    "hybrid_autopilot",
    "MipmapUnavailableError",
    "RenderWorkspace",
    "FusedRenderFunction",
    "fused_render",
    "baking",
    "ibl",
    "shading",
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
    "self_test",
    "NATIVE_EXTENSION_AVAILABLE",
    "NativeExtensionUnavailable",
    "__version__",
]
