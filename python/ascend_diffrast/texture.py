"""PyTorch + torch_npu autograd wrapper for Ascend C bilinear texture sampling."""

from __future__ import annotations

from typing import Union

import torch

from . import _C
from .mipmap import _check_npu_fp32_tensor, _validate_block_dim, _validate_boundary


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
    boundary_mode: Union[str, int] = "wrap",
    block_dim: int = 32,
) -> torch.Tensor:
    """Sample planar SoA texture [3, Th, Tw] at UV [2, N] using rast_soa[3] as coverage mask."""
    mode_id = _validate_boundary(boundary_mode)
    bdim = _validate_block_dim(block_dim)
    _check_npu_fp32_tensor(tex_soa, "tex_soa")
    if tex_soa.dim() != 3 or tex_soa.shape[0] != 3:
        raise ValueError("tex_soa must have shape [3, Th, Tw]")
    _check_npu_fp32_tensor(rast_soa, "rast_soa")
    if rast_soa.dim() != 2 or rast_soa.shape[0] != 4:
        raise ValueError("rast_soa must have shape [4, N]")
    _check_npu_fp32_tensor(uv_soa, "uv_soa")
    if uv_soa.shape != (2, rast_soa.shape[1]):
        raise ValueError("uv_soa must match raster length [2, N]")
    if any(t.device != tex_soa.device for t in (rast_soa, uv_soa)):
        raise ValueError("Expected inputs on the same NPU")
    tri_id = (rast_soa[3] + 0.5).to(torch.int32)
    return _TextureFn.apply(tex_soa, uv_soa, tri_id, mode_id, bdim)


__all__ = ["texture"]
