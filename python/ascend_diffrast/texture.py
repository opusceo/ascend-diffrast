"""PyTorch + torch_npu autograd wrapper for Ascend C bilinear texture sampling (v0.2.0)."""

from __future__ import annotations

import torch

from . import _ascend_diffrast_c as _C


class _TextureFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        tex_soa: torch.Tensor,
        uv_soa: torch.Tensor,
        tri_id: torch.Tensor,
        boundary_mode: int,
        block_dim: int,
    ) -> torch.Tensor:
        tex_c = tex_soa.contiguous()
        uv_c = uv_soa.contiguous()
        tid_c = tri_id.to(torch.int32).contiguous()
        out_soa = _C.texture_fwd(tex_c, uv_c, tid_c, boundary_mode, block_dim)
        ctx.save_for_backward(tex_c, uv_c, tid_c)
        ctx.boundary_mode = boundary_mode
        ctx.block_dim = block_dim
        return out_soa

    @staticmethod
    def backward(ctx, grad_out_soa: torch.Tensor):
        tex_c, uv_c, tid_c = ctx.saved_tensors
        d_tex_soa, d_uv_soa = _C.texture_bwd(
            tex_c, uv_c, tid_c, grad_out_soa.contiguous(), ctx.boundary_mode, ctx.block_dim
        )
        return d_tex_soa, d_uv_soa, None, None, None


def texture(
    tex_soa: torch.Tensor,
    uv_soa: torch.Tensor,
    rast_soa: torch.Tensor,
    boundary_mode: str = "wrap",
    block_dim: int = 32,
) -> torch.Tensor:
    """Sample planar SoA texture [3, Th, Tw] at UV [2, N] using rast_soa[3] as coverage mask."""
    mode_id = 0 if boundary_mode.lower() == "wrap" else 1
    tri_id = (rast_soa[3] + 0.5).to(torch.int32)
    return _TextureFn.apply(tex_soa, uv_soa, tri_id, mode_id, block_dim)


__all__ = ["texture"]
