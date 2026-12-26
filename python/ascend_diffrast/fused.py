"""Fused C++ RenderWorkspace autograd wrapper for Ascend 910C + torch_npu."""

from __future__ import annotations

import torch

from . import (
    _C,
    NATIVE_EXTENSION_AVAILABLE,
    _check_npu_fp32_tensor,
    _pack_triangles,
    _screen_grad_to_clip_grad,
    _validate_tri_tensor,
)

if NATIVE_EXTENSION_AVAILABLE:
    RenderWorkspace = _C.RenderWorkspace
else:
    class RenderWorkspace:
        """Placeholder that fails loudly when used without the native extension."""

        def __init__(self, *args, **kwargs):
            _C.RenderWorkspace


def _pack_tri_attr(attr: torch.Tensor, tri_i64: torch.Tensor) -> torch.Tensor:
    """Pack per-vertex [V, 3] attributes into [T, 16] padded triangle attributes without CPU sync."""
    num_tris = tri_i64.shape[0]
    tri_attr = torch.zeros((num_tris, 16), device=attr.device, dtype=torch.float32)
    tri_attr[:, 0:3] = attr[tri_i64[:, 0]]
    tri_attr[:, 3:6] = attr[tri_i64[:, 1]]
    tri_attr[:, 6:9] = attr[tri_i64[:, 2]]
    return tri_attr


class FusedRenderFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        ws: RenderWorkspace,
        pos: torch.Tensor,
        attr: torch.Tensor,
        tri: torch.Tensor,
        enable_cull: bool,
    ) -> torch.Tensor:
        tri_i64 = tri.to(torch.int64)
        tri_params = _pack_triangles(pos.detach(), tri_i64, ws.H, ws.W)
        tri_attr = _pack_tri_attr(attr.detach(), tri_i64)
        img_aa_soa = _C.fused_render_fwd(ws, tri_params, tri_attr, enable_cull)
        ctx.generation = ws.generation
        ctx.ws = ws
        ctx.save_for_backward(pos, attr, tri_i64, tri_params, tri_attr)
        return img_aa_soa

    @staticmethod
    def backward(ctx, grad_out_soa: torch.Tensor):
        ws = ctx.ws
        if ws.generation != ctx.generation:
            raise RuntimeError("RenderWorkspace reused before backward")
        pos, attr, tri_i64, tri_params, tri_attr = ctx.saved_tensors
        d_tri_screen, d_tri_attr = _C.fused_render_bwd(
            ws, grad_out_soa.contiguous(), tri_params, tri_attr
        )
        g_pos = _screen_grad_to_clip_grad(pos, tri_i64, d_tri_screen, ws.H, ws.W)
        g_attr = torch.zeros_like(attr)
        g_attr.index_add_(0, tri_i64[:, 0], d_tri_attr[:, 0:3])
        g_attr.index_add_(0, tri_i64[:, 1], d_tri_attr[:, 3:6])
        g_attr.index_add_(0, tri_i64[:, 2], d_tri_attr[:, 6:9])
        return None, g_pos, g_attr, None, None


def fused_render(
    ws: RenderWorkspace,
    pos: torch.Tensor,
    attr: torch.Tensor,
    tri: torch.Tensor,
    enable_cull: bool = True,
) -> torch.Tensor:
    """Execute fused rasterize -> interpolate -> antialias using a persistent RenderWorkspace."""
    if not isinstance(ws, RenderWorkspace):
        raise ValueError("ws must be a RenderWorkspace instance")
    if not isinstance(enable_cull, bool):
        raise ValueError("enable_cull must be a bool")
    _check_npu_fp32_tensor(pos, "pos")
    if pos.dim() != 2 or pos.shape[1] != 4:
        raise ValueError("pos must have shape [V, 4]")
    _check_npu_fp32_tensor(attr, "attr")
    if attr.dim() != 2 or attr.shape != (pos.shape[0], 3):
        raise ValueError("attr must have shape [V, 3] matching pos")
    if attr.device != pos.device:
        raise ValueError("Expected inputs on the same device")
    _validate_tri_tensor(tri, pos.device)
    return FusedRenderFunction.apply(ws, pos, attr, tri, enable_cull)


__all__ = ["RenderWorkspace", "FusedRenderFunction", "fused_render"]
