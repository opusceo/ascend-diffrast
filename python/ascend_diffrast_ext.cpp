// Zero-copy pybind11 + torch_npu extension for pure Ascend C SIMD kernels.
// Uses c10::DeviceType::PrivateUse1 validation, c10_npu::getCurrentNPUStream(...).stream(true),
// and torch::empty / torch::zeros (NPUCachingAllocator) with zero aclrtMalloc/aclrtFree overhead.

#include <cstdint>
#include <tuple>

#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace py = pybind11;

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

static inline void check_npu_fp32(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.device().type() == c10::DeviceType::PrivateUse1, name, " must be on NPU (PrivateUse1)");
    TORCH_CHECK(t.is_contiguous() && t.scalar_type() == torch::kFloat32, name, " must be contiguous float32");
}

static inline uint8_t* ptr_u8(const torch::Tensor& t) {
    return reinterpret_cast<uint8_t*>(t.data_ptr<float>());
}

static inline void* current_npu_stream(const torch::Tensor& t) {
    // stream(true) flushes torch_npu's host task queue into the ACL stream without host-device sync,
    // guaranteeing preceding torch::empty/zeros/stack ops execute before our Ascend C kernel.
    return c10_npu::getCurrentNPUStream(t.device().index()).stream(true);
}

static torch::Tensor py_rasterize_fwd(
    const torch::Tensor& triParams,
    const torch::Tensor& gx,
    const torch::Tensor& gy,
    uint32_t H,
    uint32_t W,
    uint32_t blockDim,
    bool enableCull) {
    check_npu_fp32(triParams, "triParams");
    check_npu_fp32(gx, "gx");
    check_npu_fp32(gy, "gy");
    TORCH_CHECK(triParams.dim() == 2 && triParams.size(1) == 16, "triParams must have shape [T, 16]");
    uint32_t numTris = static_cast<uint32_t>(triParams.size(0));
    int64_t nPix = static_cast<int64_t>(H) * static_cast<int64_t>(W);

    auto outSoA = torch::empty({4, nPix}, triParams.options());
    void* stream = current_npu_stream(triParams);
    rasterize_simd_do(
        blockDim, stream, ptr_u8(triParams), ptr_u8(gx), ptr_u8(gy), ptr_u8(outSoA),
        H, W, numTris, enableCull ? 1u : 0u);
    return outSoA;
}

static torch::Tensor py_rasterize_bwd(
    const torch::Tensor& triParams,
    const torch::Tensor& gx,
    const torch::Tensor& gy,
    const torch::Tensor& rastSoA,
    const torch::Tensor& dRastUV,
    uint32_t H,
    uint32_t W,
    uint32_t blockDim) {
    check_npu_fp32(triParams, "triParams");
    check_npu_fp32(gx, "gx");
    check_npu_fp32(gy, "gy");
    check_npu_fp32(rastSoA, "rastSoA");
    check_npu_fp32(dRastUV, "dRastUV");
    uint32_t numTris = static_cast<uint32_t>(triParams.size(0));

    auto partial = torch::zeros({static_cast<int64_t>(blockDim), static_cast<int64_t>(numTris), 16}, triParams.options());
    void* stream = current_npu_stream(triParams);
    rasterize_bwd_simd_do(
        blockDim, stream, ptr_u8(triParams), ptr_u8(gx), ptr_u8(gy),
        ptr_u8(rastSoA), ptr_u8(dRastUV), ptr_u8(partial), H, W, numTris);
    return partial.sum(0);
}

static torch::Tensor py_interpolate_fwd(
    const torch::Tensor& rastSoA,
    const torch::Tensor& triAttr,
    uint32_t H,
    uint32_t W,
    uint32_t blockDim) {
    check_npu_fp32(rastSoA, "rastSoA");
    check_npu_fp32(triAttr, "triAttr");
    TORCH_CHECK(triAttr.dim() == 2 && triAttr.size(1) == 16, "triAttr must have shape [T, 16]");
    uint32_t numTris = static_cast<uint32_t>(triAttr.size(0));
    int64_t nPix = static_cast<int64_t>(H) * static_cast<int64_t>(W);

    auto imgSoA = torch::empty({3, nPix}, triAttr.options());
    void* stream = current_npu_stream(triAttr);
    interpolate_fwd_simd_do(blockDim, stream, ptr_u8(rastSoA), ptr_u8(triAttr), ptr_u8(imgSoA), H, W, numTris);
    return imgSoA;
}

static std::tuple<torch::Tensor, torch::Tensor> py_interpolate_bwd(
    const torch::Tensor& rastSoA,
    const torch::Tensor& dImgSoA,
    const torch::Tensor& triAttr,
    uint32_t H,
    uint32_t W,
    uint32_t blockDim) {
    check_npu_fp32(rastSoA, "rastSoA");
    check_npu_fp32(dImgSoA, "dImgSoA");
    check_npu_fp32(triAttr, "triAttr");
    uint32_t numTris = static_cast<uint32_t>(triAttr.size(0));
    int64_t nPix = static_cast<int64_t>(H) * static_cast<int64_t>(W);

    auto dRastUV = torch::zeros({2, nPix}, triAttr.options());
    auto partialAttr = torch::zeros({static_cast<int64_t>(blockDim), static_cast<int64_t>(numTris), 16}, triAttr.options());
    void* stream = current_npu_stream(triAttr);
    interpolate_bwd_from_dimg_simd_do(
        blockDim, stream, ptr_u8(rastSoA), ptr_u8(dImgSoA), ptr_u8(triAttr),
        ptr_u8(dRastUV), ptr_u8(partialAttr), H, W, numTris);
    return std::make_tuple(partialAttr.sum(0), dRastUV);
}

static torch::Tensor py_antialias_fwd(
    const torch::Tensor& imgSoA,
    const torch::Tensor& rastSoA,
    const torch::Tensor& triParams,
    uint32_t H,
    uint32_t W,
    uint32_t blockDim) {
    check_npu_fp32(imgSoA, "imgSoA");
    check_npu_fp32(rastSoA, "rastSoA");
    check_npu_fp32(triParams, "triParams");
    uint32_t numTris = static_cast<uint32_t>(triParams.size(0));
    int64_t nPix = static_cast<int64_t>(H) * static_cast<int64_t>(W);

    auto outSoA = torch::empty({3, nPix}, imgSoA.options());
    void* stream = current_npu_stream(imgSoA);
    antialias_fwd_simd_do(blockDim, stream, ptr_u8(imgSoA), ptr_u8(rastSoA), ptr_u8(triParams), ptr_u8(outSoA), H, W, numTris);
    return outSoA;
}

static std::tuple<torch::Tensor, torch::Tensor> py_antialias_bwd(
    const torch::Tensor& dOutSoA,
    const torch::Tensor& imgSoA,
    const torch::Tensor& rastSoA,
    const torch::Tensor& triParams,
    uint32_t H,
    uint32_t W,
    uint32_t blockDim) {
    check_npu_fp32(dOutSoA, "dOutSoA");
    check_npu_fp32(imgSoA, "imgSoA");
    check_npu_fp32(rastSoA, "rastSoA");
    check_npu_fp32(triParams, "triParams");
    uint32_t numTris = static_cast<uint32_t>(triParams.size(0));
    int64_t nPix = static_cast<int64_t>(H) * static_cast<int64_t>(W);

    auto dImgSoA = torch::empty({3, nPix}, imgSoA.options());
    auto partialTri = torch::zeros({static_cast<int64_t>(blockDim), static_cast<int64_t>(numTris), 16}, imgSoA.options());
    void* stream = current_npu_stream(imgSoA);
    antialias_bwd_simd_do(
        blockDim, stream, ptr_u8(dOutSoA), ptr_u8(imgSoA), ptr_u8(rastSoA),
        ptr_u8(triParams), ptr_u8(dImgSoA), ptr_u8(partialTri), H, W, numTris);
    return std::make_tuple(dImgSoA, partialTri.sum(0));
}

PYBIND11_MODULE(_ascend_diffrast_c, m) {
    m.doc() = "Zero-copy Ascend C SIMD differentiable rasterization kernels for Ascend 910C + torch_npu";
    m.def("rasterize_fwd", &py_rasterize_fwd, "Ascend C SIMD rasterize forward");
    m.def("rasterize_bwd", &py_rasterize_bwd, "Ascend C SIMD rasterize backward");
    m.def("interpolate_fwd", &py_interpolate_fwd, "Ascend C SIMD interpolate forward");
    m.def("interpolate_bwd", &py_interpolate_bwd, "Ascend C SIMD interpolate backward");
    m.def("antialias_fwd", &py_antialias_fwd, "Ascend C SIMD antialias forward");
    m.def("antialias_bwd", &py_antialias_bwd, "Ascend C SIMD antialias backward");
}
