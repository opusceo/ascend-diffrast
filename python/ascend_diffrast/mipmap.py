"""Experimental Ascend C area-weighted NPOT mipmap and trilinear sampling (V03).

The only execution path is the compiled Ascend C extension on an NPU. There is
no CPU fallback and no silent substitution: if the extension or the NPU is not
available, the call raises :class:`MipmapUnavailableError` with the stable
``MIPMAP_NPU_UNAVAILABLE`` marker.

This is a research binding, not a stable production API.
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import torch

WRAP = 0
CLAMP = 1


class MipmapUnavailableError(RuntimeError):
    """The explicit state returned when the NPU mipmap operator cannot run."""


def _load_extension(required: str):
    try:
        import torch_npu  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on the host
        raise MipmapUnavailableError(
            "MIPMAP_NPU_UNAVAILABLE: torch_npu is not importable; the operator has no CPU fallback"
        ) from exc

    try:
        if not torch.npu.is_available():
            raise MipmapUnavailableError(
                "MIPMAP_NPU_UNAVAILABLE: no NPU device is available; the operator has no CPU fallback"
            )
    except AttributeError as exc:
        raise MipmapUnavailableError(
            "MIPMAP_NPU_UNAVAILABLE: the torch.npu device interface is missing"
        ) from exc

    try:
        from . import _ascend_diffrast_c as _C
    except ImportError as exc:  # pragma: no cover - depends on the build
        raise MipmapUnavailableError(
            "MIPMAP_NPU_UNAVAILABLE: the Ascend C extension is not compiled or not importable"
        ) from exc

    if not hasattr(_C, required):
        raise MipmapUnavailableError(
            f"MIPMAP_NPU_UNAVAILABLE: this extension build does not contain {required}"
        )
    return _C


def _validate_block_dim(block_dim: int) -> int:
    if type(block_dim) is not int:
        raise ValueError("block_dim must be an integer")
    value = block_dim
    if not (1 <= value <= 32):
        raise ValueError("block_dim must be in [1, 32]")
    return value


def _validate_boundary(boundary_mode: Union[str, int]) -> int:
    if isinstance(boundary_mode, int) and not isinstance(boundary_mode, bool):
        if boundary_mode in (WRAP, CLAMP):
            return boundary_mode
        raise ValueError("boundary_mode must be 0 ('wrap') or 1 ('clamp')")
    if isinstance(boundary_mode, str):
        key = boundary_mode.lower()
        if key == "wrap":
            return WRAP
        if key == "clamp":
            return CLAMP
    raise ValueError("boundary_mode must be 'wrap' (0) or 'clamp' (1)")


def _check_npu_fp32_tensor(tensor: torch.Tensor, name: str) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if tensor.dtype != torch.float32:
        raise ValueError(f"{name} must be float32")
    if tensor.device.type != "npu":
        raise MipmapUnavailableError(
            f"MIPMAP_NPU_UNAVAILABLE: {name} must be on NPU; the operator has no CPU fallback"
        )


def _validate_base_shape(base_shape: Tuple[int, int]) -> Tuple[int, int]:
    if not isinstance(base_shape, (tuple, list)) or len(base_shape) != 2:
        raise ValueError("base_shape must be (H, W)")
    h, w = int(base_shape[0]), int(base_shape[1])
    if h < 1 or w < 1:
        raise ValueError("base_shape dimensions must be positive")
    return h, w


def mipmap_level(tex: torch.Tensor, block_dim: int = 32) -> torch.Tensor:
    """Compute one area-weighted NPOT mipmap level on the NPU."""
    _check_npu_fp32_tensor(tex, "tex")
    if tex.dim() != 3 or tex.shape[0] != 3:
        raise ValueError("tex must have shape [3, H, W]")
    block_dim = _validate_block_dim(block_dim)
    _C = _load_extension("mipmap_level")
    return _C.mipmap_level(tex.contiguous(), block_dim)


def mipmap_level_backward(
    grad_out: torch.Tensor,
    input_shape: Tuple[int, int],
    block_dim: int = 32,
) -> torch.Tensor:
    """Adjoint of one area-weighted NPOT mipmap level."""
    _check_npu_fp32_tensor(grad_out, "grad_out")
    if grad_out.dim() != 3 or grad_out.shape[0] != 3:
        raise ValueError("grad_out must have shape [3, OH, OW]")
    h, w = _validate_base_shape(input_shape)
    if tuple(grad_out.shape[1:]) != ((h + 1) // 2, (w + 1) // 2):
        raise ValueError("grad_out shape does not match input_shape")
    block_dim = _validate_block_dim(block_dim)
    _C = _load_extension("mipmap_level_backward")
    return _C.mipmap_level_backward(grad_out.contiguous(), h, w, block_dim)


def build_mipmap_pyramid(tex: torch.Tensor, block_dim: int = 32) -> torch.Tensor:
    """Build a 512B-aligned packed area-weighted NPOT mipmap pyramid on the NPU."""
    _check_npu_fp32_tensor(tex, "tex")
    if tex.dim() != 3 or tex.shape[0] != 3:
        raise ValueError("tex must have shape [3, H, W]")
    block_dim = _validate_block_dim(block_dim)
    _C = _load_extension("build_mipmap_pyramid")
    return _C.build_mipmap_pyramid(tex.contiguous(), block_dim)


def pullback_mipmap_pyramid(
    d_levels: torch.Tensor,
    base_shape: Tuple[int, int],
    block_dim: int = 32,
) -> torch.Tensor:
    """Pull back packed pyramid gradients to the base texture [3, H, W] on the NPU."""
    _check_npu_fp32_tensor(d_levels, "d_levels")
    if d_levels.dim() != 1:
        raise ValueError("d_levels must be a 1-D packed pyramid gradient tensor")
    h, w = _validate_base_shape(base_shape)
    block_dim = _validate_block_dim(block_dim)
    _C = _load_extension("pullback_mipmap_pyramid")
    return _C.pullback_mipmap_pyramid(d_levels.contiguous(), h, w, block_dim)


def _validate_sampling_inputs(
    pyramid: torch.Tensor,
    base_shape: Tuple[int, int],
    uv: torch.Tensor,
    tri_id: torch.Tensor,
    lod: Optional[torch.Tensor],
    uv_da: Optional[torch.Tensor],
    boundary_mode: Union[str, int],
    block_dim: int,
):
    _check_npu_fp32_tensor(pyramid, "pyramid")
    if pyramid.dim() != 1:
        raise ValueError("pyramid must be a 1-D packed FP32 tensor")
    h, w = _validate_base_shape(base_shape)
    _check_npu_fp32_tensor(uv, "uv")
    if uv.dim() != 2 or uv.shape[0] != 2:
        raise ValueError("uv must have shape [2, N]")
    n = int(uv.shape[1])
    if not isinstance(tri_id, torch.Tensor) or tri_id.dtype != torch.int32:
        raise ValueError("tri_id must be an int32 torch.Tensor")
    if tri_id.device.type != "npu":
        raise MipmapUnavailableError(
            "MIPMAP_NPU_UNAVAILABLE: tri_id is on CPU; the operator has no CPU fallback"
        )
    if tri_id.dim() != 1 or int(tri_id.shape[0]) != n:
        raise ValueError("tri_id must have shape [N]")
    if (lod is None) == (uv_da is None):
        raise ValueError("exactly one of lod or uv_da must be provided")
    if lod is not None:
        _check_npu_fp32_tensor(lod, "lod")
        if lod.dim() != 1 or int(lod.shape[0]) != n:
            raise ValueError("lod must have shape [N]")
    if uv_da is not None:
        _check_npu_fp32_tensor(uv_da, "uv_da")
        if uv_da.dim() != 2 or tuple(uv_da.shape) != (4, n):
            raise ValueError("uv_da must have shape [4, N]")
    mode = _validate_boundary(boundary_mode)
    bdim = _validate_block_dim(block_dim)
    if any(t.device != pyramid.device for t in (uv, tri_id, lod, uv_da) if t is not None):
        raise ValueError("Expected sampling inputs on one NPU")
    return h, w, n, mode, bdim


def trilinear_forward(
    pyramid: torch.Tensor,
    base_shape: Tuple[int, int],
    uv: torch.Tensor,
    tri_id: torch.Tensor,
    *,
    lod: Optional[torch.Tensor] = None,
    uv_da: Optional[torch.Tensor] = None,
    boundary_mode: Union[str, int] = "wrap",
    block_dim: int = 32,
) -> torch.Tensor:
    """Trilinear forward sampling over a packed mipmap pyramid on the NPU."""
    h, w, _, mode, bdim = _validate_sampling_inputs(
        pyramid, base_shape, uv, tri_id, lod, uv_da, boundary_mode, block_dim
    )
    _C = _load_extension("trilinear_forward")
    return _C.trilinear_forward(
        pyramid.contiguous(),
        h,
        w,
        uv.contiguous(),
        tri_id.contiguous(),
        None if lod is None else lod.contiguous(),
        None if uv_da is None else uv_da.contiguous(),
        mode,
        bdim,
    )


def trilinear_backward(
    pyramid: torch.Tensor,
    base_shape: Tuple[int, int],
    uv: torch.Tensor,
    tri_id: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    lod: Optional[torch.Tensor] = None,
    uv_da: Optional[torch.Tensor] = None,
    boundary_mode: Union[str, int] = "wrap",
    with_lod: bool = True,
    block_dim: int = 32,
):
    """Deterministic atomic-free trilinear backward over a packed mipmap pyramid on the NPU.

    Returns ``(d_levels, d_uv, d_lod, d_uv_da)``.
    """
    h, w, n, mode, bdim = _validate_sampling_inputs(
        pyramid, base_shape, uv, tri_id, lod, uv_da, boundary_mode, block_dim
    )
    _check_npu_fp32_tensor(grad_out, "grad_out")
    if grad_out.dim() != 2 or tuple(grad_out.shape) != (3, n):
        raise ValueError("grad_out must have shape [3, N]")
    _C = _load_extension("trilinear_backward")
    return _C.trilinear_backward(
        pyramid.contiguous(),
        h,
        w,
        uv.contiguous(),
        tri_id.contiguous(),
        grad_out.contiguous(),
        None if lod is None else lod.contiguous(),
        None if uv_da is None else uv_da.contiguous(),
        mode,
        bool(with_lod),
        bdim,
    )


class _TrilinearTextureFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        tex_soa: torch.Tensor,
        uv_soa: torch.Tensor,
        tri_id: torch.Tensor,
        lod: Optional[torch.Tensor],
        uv_da: Optional[torch.Tensor],
        boundary_mode: int,
        block_dim: int,
    ) -> torch.Tensor:
        h, w = int(tex_soa.shape[1]), int(tex_soa.shape[2])
        pyramid = build_mipmap_pyramid(tex_soa, block_dim=block_dim)
        out = trilinear_forward(
            pyramid,
            (h, w),
            uv_soa,
            tri_id,
            lod=lod,
            uv_da=uv_da,
            boundary_mode=boundary_mode,
            block_dim=block_dim,
        )
        ctx.save_for_backward(
            pyramid,
            uv_soa.contiguous(),
            tri_id.contiguous(),
            lod.contiguous() if lod is not None else pyramid.new_empty(0),
            uv_da.contiguous() if uv_da is not None else pyramid.new_empty(0),
        )
        ctx.has_lod = lod is not None
        ctx.has_uv_da = uv_da is not None
        ctx.base_shape = (h, w)
        ctx.boundary_mode = boundary_mode
        ctx.block_dim = block_dim
        return out

    @staticmethod
    def backward(ctx, grad_out_soa: torch.Tensor):
        pyramid, uv_soa, tri_id, lod_saved, uv_da_saved = ctx.saved_tensors
        lod = lod_saved if ctx.has_lod else None
        uv_da = uv_da_saved if ctx.has_uv_da else None
        d_levels, d_uv, d_lod, d_uv_da = trilinear_backward(
            pyramid,
            ctx.base_shape,
            uv_soa,
            tri_id,
            grad_out_soa.contiguous(),
            lod=lod,
            uv_da=uv_da,
            boundary_mode=ctx.boundary_mode,
            with_lod=ctx.has_lod,
            block_dim=ctx.block_dim,
        )
        d_tex = pullback_mipmap_pyramid(d_levels, ctx.base_shape, block_dim=ctx.block_dim)
        return d_tex, d_uv, None, d_lod, d_uv_da, None, None


def trilinear_texture(
    tex_soa: torch.Tensor,
    uv_soa: torch.Tensor,
    rast_soa: torch.Tensor,
    *,
    lod: Optional[torch.Tensor] = None,
    uv_da: Optional[torch.Tensor] = None,
    boundary_mode: Union[str, int] = "wrap",
    block_dim: int = 32,
) -> torch.Tensor:
    """End-to-end differentiable trilinear mipmap sampling over planar SoA [3, H, W] on NPU."""
    _check_npu_fp32_tensor(tex_soa, "tex_soa")
    if tex_soa.dim() != 3 or tex_soa.shape[0] != 3:
        raise ValueError("tex_soa must have shape [3, H, W]")
    _check_npu_fp32_tensor(rast_soa, "rast_soa")
    if rast_soa.dim() != 2 or rast_soa.shape[0] != 4:
        raise ValueError("rast_soa must have shape [4, N]")
    mode = _validate_boundary(boundary_mode)
    bdim = _validate_block_dim(block_dim)
    _check_npu_fp32_tensor(uv_soa, "uv_soa")
    if uv_soa.shape != (2, rast_soa.shape[1]):
        raise ValueError("uv_soa must match raster length [2, N]")
    if any(t.device != tex_soa.device for t in (rast_soa, uv_soa)):
        raise ValueError("Expected inputs on the same NPU")
    tri_id = (rast_soa[3] + 0.5).to(torch.int32).contiguous()
    return _TrilinearTextureFn.apply(
        tex_soa.contiguous(),
        uv_soa.contiguous(),
        tri_id,
        lod,
        uv_da,
        mode,
        bdim,
    )


class _FusedTexture(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tex, packed, bary, ids, lod, mode, blocks):
        h, w = tex.shape[1:]
        pyramid = build_mipmap_pyramid(tex, blocks)
        ctx.save_for_backward(pyramid, packed, bary, ids, lod)
        ctx.shape, ctx.mode, ctx.blocks = (h, w), mode, blocks
        return _load_extension("trilinear_forward").trilinear_forward(
            pyramid, h, w, bary, ids, lod, None, mode, blocks, packed)

    @staticmethod
    def backward(ctx, grad):
        pyramid, packed, bary, ids, lod = ctx.saved_tensors
        index = (ids.long() - 1).clamp_min(0)
        corners = packed[index]
        a, b = bary
        weights = torch.stack((a, b, 1 - (a + b)), dim=1)
        uv = (weights.unsqueeze(2) * corners).sum(dim=1).T.contiguous()
        levels, duv, dlod, _ = trilinear_backward(
            pyramid, ctx.shape, uv, ids, grad.contiguous(), lod=lod,
            boundary_mode=ctx.mode, block_dim=ctx.blocks, with_lod=lod.requires_grad)
        dtex = pullback_mipmap_pyramid(levels, ctx.shape, ctx.blocks)
        dpacked = torch.zeros_like(packed)
        dpacked.index_add_(0, index, weights.unsqueeze(2) * duv.T.unsqueeze(1))
        dbary = ((corners[:, :2] - corners[:, 2:]) * duv.T.unsqueeze(1)).sum(dim=2).T
        return dtex, dpacked, dbary, None, dlod, None, None


def interpolate_trilinear(
    tex, vertex_uv, rast, tri, *, lod, boundary_mode="wrap", block_dim=32, validate_indices=False
):
    """Fuse barycentric interpolation and explicit-LOD sampling. Raster IDs are one-based."""
    for name, t in (("tex", tex), ("vertex_uv", vertex_uv), ("rast", rast), ("lod", lod)):
        _check_npu_fp32_tensor(t, name)
        if t.device != tex.device:
            raise ValueError("All inputs must share one NPU")
    if tex.ndim != 3 or tex.shape[0] != 3 or vertex_uv.ndim != 2 or vertex_uv.shape[1] != 2:
        raise ValueError("Expected tex [3,H,W] and vertex_uv [V,2]")
    if rast.ndim != 2 or rast.shape[0] != 4 or lod.shape != (rast.shape[1],):
        raise ValueError("Expected raster [4,N] and lod [N]")
    if (not isinstance(tri, torch.Tensor) or tri.device != tex.device or tri.dtype not in
            (torch.int32, torch.int64) or tri.ndim != 2 or tri.shape[1] != 3 or not tri.shape[0]):
        raise ValueError("Expected nonempty NPU integer triangles [T,3]")
    ids = rast[3]
    if validate_indices:
        if ((tri < 0) | (tri >= vertex_uv.shape[0])).any().item():
            raise ValueError("Triangle vertex index out of bounds")
        if ((ids < 0) | (ids > tri.shape[0]) | (ids != ids.round())).any().item():
            raise ValueError("Raster IDs must be integers in [0,T]")
    tri_idx = tri.long()
    if not validate_indices:
        tri_idx = tri_idx.clamp(0, vertex_uv.shape[0] - 1)
    return _FusedTexture.apply(tex.contiguous(), vertex_uv[tri_idx].contiguous(),
                               rast[:2].contiguous(), ids.int().contiguous(), lod.contiguous(),
                               _validate_boundary(boundary_mode), _validate_block_dim(block_dim))
