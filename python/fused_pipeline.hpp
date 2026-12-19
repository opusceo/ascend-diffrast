#pragma once

// Persistent RenderWorkspace and fused C++ forward/backward launchers (v0.2.0).
// Eliminates per-step tensor allocations, reduces torch_npu stream(true) flushes
// from 6 to 2 per iteration, and keeps all buffer shapes static for NPUGraph capture.

#include <cstdint>
#include <tuple>

#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "acl/acl.h"

extern void rasterize_simd_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* triParams,
    uint8_t* gxIn,
    uint8_t* gyIn,
    uint8_t* outSoA,
    uint32_t H,
    uint32_t W,
    uint32_t numTris,
    uint32_t enableCull);

extern void rasterize_bwd_simd_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* triParams,
    uint8_t* gxIn,
    uint8_t* gyIn,
    uint8_t* rastSoA,
    uint8_t* dRastSoA,
    uint8_t* partialTriGrad,
    uint32_t H,
    uint32_t W,
    uint32_t numTris);

extern void interpolate_fwd_simd_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* rastSoA,
    uint8_t* triAttr,
    uint8_t* imgSoA,
    uint32_t H,
    uint32_t W,
    uint32_t numTris);

extern void interpolate_bwd_from_dimg_simd_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* rastSoA,
    uint8_t* dImgSoA,
    uint8_t* triAttr,
    uint8_t* dRastSoA,
    uint8_t* partialAttrOut,
    uint32_t H,
    uint32_t W,
    uint32_t numTris);

extern void antialias_fwd_simd_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* imgSoA,
    uint8_t* rastSoA,
    uint8_t* triParams,
    uint8_t* outImgSoA,
    uint32_t H,
    uint32_t W,
    uint32_t numTris);

extern void antialias_bwd_simd_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* dOutImgSoA,
    uint8_t* imgSoA,
    uint8_t* rastSoA,
    uint8_t* triParams,
    uint8_t* dImgSoA,
    uint8_t* partialTriGrad,
    uint32_t H,
    uint32_t W,
    uint32_t numTris);

struct RenderWorkspace {
    uint64_t generation = 0;
    void* owner_stream = nullptr;
    uint32_t B = 1;
    uint32_t H = 0;
    uint32_t W = 0;
    uint32_t numTris = 0;
    uint32_t blockDim = 32;

    torch::Tensor gx;
    torch::Tensor gy;
    torch::Tensor rast_soa;          // [B, 4, H*W] (view-squeezed to [4, H*W] when B=1)
    torch::Tensor img_raw_soa;       // [B, 3, H*W]
    torch::Tensor img_aa_soa;        // [B, 3, H*W]
    torch::Tensor d_img_raw_soa;     // [B, 3, H*W]
    torch::Tensor d_rast_uv;         // [B, 2, H*W]
    torch::Tensor partial_tri_rast;  // [blockDim, T, 16]
    torch::Tensor partial_tri_aa;    // [blockDim, T, 16]
    torch::Tensor partial_tri_attr;  // [blockDim, T, 16]

    RenderWorkspace(uint32_t h, uint32_t w, uint32_t num_tris, uint32_t block_dim, torch::Device dev)
        : RenderWorkspace(1, h, w, num_tris, block_dim, dev) {}

    RenderWorkspace(uint32_t b, uint32_t h, uint32_t w, uint32_t num_tris, uint32_t block_dim, torch::Device dev)
        : B(b), H(h), W(w), numTris(num_tris), blockDim(block_dim) {
        TORCH_CHECK(dev.type() == c10::DeviceType::PrivateUse1, "RenderWorkspace requires an NPU device");
        TORCH_CHECK(b > 0 && h > 0 && w > 0 && num_tris > 0 && block_dim > 0, "Invalid RenderWorkspace dimensions");
        TORCH_CHECK(b == 1 && w <= 1024 && w % 64 == 0 && uint64_t(h) * w <= 0x1fffffff &&
                    num_tris <= 32 && block_dim <= 32, "Unsupported fused workspace dimensions");
        auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        int64_t nPix = static_cast<int64_t>(h) * static_cast<int64_t>(w);
        int64_t batch = static_cast<int64_t>(b);

        auto ys = torch::arange(static_cast<int64_t>(h), opts) + 0.5f;
        auto xs = torch::arange(static_cast<int64_t>(w), opts) + 0.5f;
        auto grid = torch::meshgrid({ys, xs}, "ij");
        gx = grid[1].reshape({nPix}).contiguous();
        gy = grid[0].reshape({nPix}).contiguous();

        if (b == 1) {
            rast_soa = torch::empty({4, nPix}, opts);
            img_raw_soa = torch::empty({3, nPix}, opts);
            img_aa_soa = torch::empty({3, nPix}, opts);
            d_img_raw_soa = torch::empty({3, nPix}, opts);
            d_rast_uv = torch::empty({2, nPix}, opts);
        } else {
            rast_soa = torch::empty({batch, 4, nPix}, opts);
            img_raw_soa = torch::empty({batch, 3, nPix}, opts);
            img_aa_soa = torch::empty({batch, 3, nPix}, opts);
            d_img_raw_soa = torch::empty({batch, 3, nPix}, opts);
            d_rast_uv = torch::empty({batch, 2, nPix}, opts);
        }
        partial_tri_rast = torch::empty({static_cast<int64_t>(block_dim), static_cast<int64_t>(num_tris), 16}, opts);
        partial_tri_aa = torch::empty({static_cast<int64_t>(block_dim), static_cast<int64_t>(num_tris), 16}, opts);
        partial_tri_attr = torch::empty({static_cast<int64_t>(block_dim), static_cast<int64_t>(num_tris), 16}, opts);
    }
};

static inline void check_ws_tensor(const torch::Tensor& t, const char* name, const RenderWorkspace& ws) {
    TORCH_CHECK(t.device().type() == c10::DeviceType::PrivateUse1, name, " must be on NPU");
    TORCH_CHECK(t.device().index() == ws.rast_soa.device().index(), name, " device mismatch with RenderWorkspace");
    TORCH_CHECK(t.is_contiguous() && t.scalar_type() == torch::kFloat32, name, " must be contiguous float32");
}

static inline uint8_t* ws_ptr_u8(const torch::Tensor& t) {
    return reinterpret_cast<uint8_t*>(t.data_ptr<float>());
}

inline torch::Tensor fused_render_fwd(
    RenderWorkspace& ws,
    const torch::Tensor& triParams,
    const torch::Tensor& triAttr,
    bool enableCull) {
    check_ws_tensor(triParams, "triParams", ws);
    check_ws_tensor(triAttr, "triAttr", ws);
    TORCH_CHECK(triParams.dim() == 2 && triParams.size(0) == ws.numTris && triParams.size(1) == 16,
                "triParams shape mismatch with RenderWorkspace");
    TORCH_CHECK(triAttr.dim() == 2 && triAttr.size(0) == ws.numTris && triAttr.size(1) == 16,
                "triAttr shape mismatch with RenderWorkspace");

    void* stream = c10_npu::getCurrentNPUStream(triParams.device().index()).stream(true);

    TORCH_CHECK(ws.generation == 0 || ws.owner_stream == stream, "Workspace cannot cross streams");
    ws.owner_stream = stream;
    ++ws.generation;
    rasterize_simd_do(
        ws.blockDim, stream,
        ws_ptr_u8(triParams), ws_ptr_u8(ws.gx), ws_ptr_u8(ws.gy), ws_ptr_u8(ws.rast_soa),
        ws.H, ws.W, ws.numTris, enableCull ? 1u : 0u);

    interpolate_fwd_simd_do(
        ws.blockDim, stream,
        ws_ptr_u8(ws.rast_soa), ws_ptr_u8(triAttr), ws_ptr_u8(ws.img_raw_soa),
        ws.H, ws.W, ws.numTris);

    antialias_fwd_simd_do(
        ws.blockDim, stream,
        ws_ptr_u8(ws.img_raw_soa), ws_ptr_u8(ws.rast_soa), ws_ptr_u8(triParams), ws_ptr_u8(ws.img_aa_soa),
        ws.H, ws.W, ws.numTris);

    return ws.img_aa_soa.clone();
}

inline std::tuple<torch::Tensor, torch::Tensor> fused_render_bwd(
    RenderWorkspace& ws,
    const torch::Tensor& gradOutSoA,
    const torch::Tensor& triParams,
    const torch::Tensor& triAttr) {
    check_ws_tensor(gradOutSoA, "gradOutSoA", ws);
    check_ws_tensor(triParams, "triParams", ws);
    check_ws_tensor(triAttr, "triAttr", ws);
    TORCH_CHECK(ws.generation != 0 && triParams.dim() == 2 && triParams.size(0) == ws.numTris &&
                triParams.size(1) == 16 && triAttr.sizes() == triParams.sizes(), "Invalid fused backward state");
    int64_t nPix = static_cast<int64_t>(ws.H) * static_cast<int64_t>(ws.W);
    TORCH_CHECK(gradOutSoA.dim() == 2 && gradOutSoA.size(0) == 3 && gradOutSoA.size(1) == nPix,
                "gradOutSoA shape mismatch with RenderWorkspace");

    aclrtStream stream = c10_npu::getCurrentNPUStream(gradOutSoA.device().index()).stream(true);

    TORCH_CHECK(ws.owner_stream == stream, "Workspace cannot cross streams");
    // Zero only accumulator buffers asynchronously on the active ACL stream
    aclrtMemsetAsync(ws.d_rast_uv.data_ptr(), ws.d_rast_uv.nbytes(), 0, ws.d_rast_uv.nbytes(), stream);
    aclrtMemsetAsync(ws.partial_tri_aa.data_ptr(), ws.partial_tri_aa.nbytes(), 0, ws.partial_tri_aa.nbytes(), stream);
    aclrtMemsetAsync(ws.partial_tri_attr.data_ptr(), ws.partial_tri_attr.nbytes(), 0, ws.partial_tri_attr.nbytes(), stream);
    aclrtMemsetAsync(ws.partial_tri_rast.data_ptr(), ws.partial_tri_rast.nbytes(), 0, ws.partial_tri_rast.nbytes(), stream);

    antialias_bwd_simd_do(
        ws.blockDim, stream,
        ws_ptr_u8(gradOutSoA), ws_ptr_u8(ws.img_raw_soa), ws_ptr_u8(ws.rast_soa),
        ws_ptr_u8(triParams), ws_ptr_u8(ws.d_img_raw_soa), ws_ptr_u8(ws.partial_tri_aa),
        ws.H, ws.W, ws.numTris);

    interpolate_bwd_from_dimg_simd_do(
        ws.blockDim, stream,
        ws_ptr_u8(ws.rast_soa), ws_ptr_u8(ws.d_img_raw_soa), ws_ptr_u8(triAttr),
        ws_ptr_u8(ws.d_rast_uv), ws_ptr_u8(ws.partial_tri_attr),
        ws.H, ws.W, ws.numTris);

    rasterize_bwd_simd_do(
        ws.blockDim, stream,
        ws_ptr_u8(triParams), ws_ptr_u8(ws.gx), ws_ptr_u8(ws.gy),
        ws_ptr_u8(ws.rast_soa), ws_ptr_u8(ws.d_rast_uv), ws_ptr_u8(ws.partial_tri_rast),
        ws.H, ws.W, ws.numTris);

    auto d_tri_screen = ws.partial_tri_aa.sum(0) + ws.partial_tri_rast.sum(0);
    auto d_tri_attr = ws.partial_tri_attr.sum(0);
    return std::make_tuple(d_tri_screen, d_tri_attr);
}
