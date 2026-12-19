// Zero-copy pybind11 + torch_npu extension for pure Ascend C SIMD kernels.
// Uses c10::DeviceType::PrivateUse1 validation, c10_npu::getCurrentNPUStream(...).stream(true),
// and torch::empty / torch::zeros (NPUCachingAllocator) with zero aclrtMalloc/aclrtFree overhead.

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <vector>

#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "fused_pipeline.hpp"
#include "mipmap_plan.h"
#include "trilinear_plan.h"
#include "trilinear_v04_cache_state.h"
#include "trilinear_v04_plan.h"
#include "trilinear_v05_plan.h"
#include "interpolate_v05_plan.h"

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

extern "C" void launch_texture_fwd_simd(
    void* stream,
    uint32_t blockDim,
    uint8_t* tex_gm,
    uint8_t* uv_gm,
    uint8_t* tri_id_gm,
    uint8_t* out_gm,
    int32_t Th,
    int32_t Tw,
    int32_t N,
    int32_t boundary_mode);

extern "C" void launch_texture_bwd_simd(
    void* stream,
    uint32_t blockDim,
    uint8_t* tex_gm,
    uint8_t* uv_gm,
    uint8_t* tri_id_gm,
    uint8_t* d_out_gm,
    uint8_t* d_tex_gm,
    uint8_t* d_uv_gm,
    int32_t Th,
    int32_t Tw,
    int32_t N,
    int32_t boundary_mode);

extern "C" void mipmap_level_do(
    void* stream,
    uint32_t blockDim,
    uint8_t* in_gm,
    uint8_t* workspace_gm,
    uint8_t* out_gm,
    uint8_t* width_first_gm,
    uint8_t* width_num_gm,
    uint8_t* width_count_gm,
    uint8_t* height_first_gm,
    uint8_t* height_num_gm,
    uint8_t* height_count_gm,
    int32_t H,
    int32_t W,
    int32_t OH,
    int32_t OW,
    uint32_t width_den,
    uint32_t height_den,
    int32_t C = 3);

extern "C" void mipmap_level_backward_do(
    void* stream,
    uint32_t blockDim,
    uint8_t* grad_out_gm,
    uint8_t* d_workspace_gm,
    uint8_t* d_input_gm,
    uint8_t* width_inv_out_gm,
    uint8_t* width_inv_num_gm,
    uint8_t* width_inv_count_gm,
    uint8_t* height_inv_out_gm,
    uint8_t* height_inv_num_gm,
    uint8_t* height_inv_count_gm,
    int32_t H,
    int32_t W,
    int32_t OH,
    int32_t OW,
    uint32_t width_den,
    uint32_t height_den,
    int32_t C = 3);

extern "C" void interpolate_v05_bwd_do(
    void* stream,
    uint32_t blockDim,
    uint8_t* rast_soa_gm,
    uint8_t* d_img_soa_gm,
    uint8_t* tri_attr_gm,
    uint8_t* counts_gm,
    uint8_t* write_off_gm,
    uint8_t* group_off_gm,
    uint8_t* prefix_meta_gm,
    uint8_t* csr_pixels_gm,
    uint8_t* d_rast_uv_gm,
    uint8_t* d_attr_gm,
    int32_t H,
    int32_t W,
    int32_t num_tris,
    int32_t attr_channels,
    int32_t attr_stride_elems,
    int32_t num_groups,
    int32_t groups_stride);

extern "C" void trilinear_v05_forward_do(
    void* stream,
    uint32_t blockDim,
    uint8_t* pyramid_gm,
    uint8_t* swizzled_gm,
    uint8_t* coarse_buf_gm,
    uint8_t* level_dims_gm,
    uint8_t* level_planar_offsets_gm,
    uint8_t* level_coarse_offsets_gm,
    uint8_t* level_ntx_gm,
    uint8_t* level_fine_tile_base_gm,
    uint8_t* tile_meta_gm,
    uint8_t* task_meta_gm,
    uint8_t* uv_gm,
    uint8_t* lod_gm,
    uint8_t* tri_id_gm,
    uint8_t* p_tiles_gm,
    uint8_t* counts_gm,
    uint8_t* write_off_gm,
    uint8_t* tile_off_gm,
    uint8_t* prefix_meta_gm,
    uint8_t* bin_entries_gm,
    uint8_t* csr_u_gm,
    uint8_t* csr_v_gm,
    uint8_t* csr_lod_gm,
    uint8_t* pixel_to_csr_gm,
    uint8_t* slot_fwd_soa_gm,
    uint8_t* out_gm,
    int32_t channels,
    int32_t tile_elems,
    int32_t levels,
    int32_t coarse_start_level,
    int32_t coarse_elements,
    int32_t total_fine_tiles,
    int32_t total_tasks,
    int32_t tiles_stride,
    int32_t n,
    int32_t max_entries,
    int32_t boundary,
    int32_t run_postman,
    int32_t storage_dtype,
    int32_t fwd_vec_len);

extern "C" void trilinear_v05_backward_do(
    void* stream,
    uint32_t blockDim,
    uint8_t* swizzled_gm,
    uint8_t* coarse_buf_gm,
    uint8_t* level_dims_gm,
    uint8_t* level_planar_offsets_gm,
    uint8_t* level_coarse_offsets_gm,
    uint8_t* tile_meta_gm,
    uint8_t* task_meta_gm,
    uint8_t* uv_gm,
    uint8_t* lod_gm,
    uint8_t* tri_id_gm,
    uint8_t* tile_off_gm,
    uint8_t* bin_entries_gm,
    uint8_t* csr_u_gm,
    uint8_t* csr_v_gm,
    uint8_t* csr_lod_gm,
    uint8_t* pixel_to_csr_gm,
    uint8_t* slot_fwd_soa_gm,
    uint8_t* slot_bwd_gm,
    uint8_t* grad_out_gm,
    uint8_t* split_d_interior_gm,
    uint8_t* halo_grad_gm,
    uint8_t* partial_coarse_grad_gm,
    uint8_t* d_pyramid_gm,
    uint8_t* d_uv_gm,
    uint8_t* d_lod_gm,
    int32_t channels,
    int32_t tile_elems,
    int32_t halo_strip_elems,
    int32_t levels,
    int32_t coarse_start_level,
    int32_t coarse_elements,
    int32_t total_fine_tiles,
    int32_t total_tasks,
    int32_t n,
    int32_t max_entries,
    int32_t boundary,
    int32_t need_grad_uv,
    int32_t storage_dtype);

extern "C" void launch_antialias_fwd_sparse_delta(
    void* stream,
    uint32_t blockDim,
    uint8_t* img_inplace_gm,
    uint8_t* rast_gm,
    uint8_t* tri_gm,
    uint8_t* active_edges_gm,
    uint8_t* core_counts_gm,
    uint8_t* delta_buf_gm,
    int32_t H,
    int32_t W,
    int32_t numTris,
    int32_t max_edges_per_core);

extern "C" void launch_antialias_bwd_sparse_delta(
    void* stream,
    uint32_t blockDim,
    uint8_t* d_img_inplace_gm,
    uint8_t* tri_gm,
    uint8_t* active_edges_gm,
    uint8_t* core_counts_gm,
    uint8_t* delta_buf_gm,
    uint8_t* partial_tri_gm,
    int32_t H,
    int32_t W,
    int32_t numTris,
    int32_t max_edges_per_core);

extern "C" void launch_trilinear_forward(
    void* stream,
    uint32_t blockDim,
    uint8_t* pyramid_gm,
    uint8_t* level_dims_gm,
    uint8_t* level_offsets_gm,
    uint8_t* uv_gm,
    uint8_t* lod_gm,
    uint8_t* tri_id_gm,
    uint8_t* out_gm,
    int32_t levels,
    int32_t n,
    int32_t boundary,
    uint8_t* triangles_gm,
    int32_t triangle_count);

extern "C" void trilinear_backward_do(
    void* stream,
    uint32_t blockDim,
    uint8_t* pyramid_gm,
    uint8_t* level_dims_gm,
    uint8_t* level_offsets_gm,
    uint8_t* level_ntx_gm,
    uint8_t* level_tile_base_gm,
    uint8_t* tile_meta_gm,
    uint8_t* uv_gm,
    uint8_t* lod_gm,
    uint8_t* tri_id_gm,
    uint8_t* grad_out_gm,
    uint8_t* p_tiles_gm,
    uint8_t* counts_gm,
    uint8_t* write_off_gm,
    uint8_t* tile_off_gm,
    uint8_t* meta_gm,
    uint8_t* bin_pixels_gm,
    uint8_t* d_levels_gm,
    uint8_t* d_uv_gm,
    uint8_t* d_lod_gm,
    int32_t levels,
    int32_t n,
    int32_t total_tiles,
    int32_t tiles_stride,
    uint32_t max_bin_entries,
    int32_t boundary,
    int32_t with_lod);

extern "C" void trilinear_v04_forward_do(
    void* stream,
    uint32_t blockDim,
    uint8_t* pyramid_gm,
    uint8_t* level_dims_gm,
    uint8_t* level_planar_offsets_gm,
    uint8_t* level_coarse_offsets_gm,
    uint8_t* level_ntx_gm,
    uint8_t* level_fine_tile_base_gm,
    uint8_t* tile_meta_gm,
    uint8_t* task_meta_gm,
    uint8_t* uv_gm,
    uint8_t* lod_gm,
    uint8_t* tri_id_gm,
    uint8_t* p_tiles_gm,
    uint8_t* counts_gm,
    uint8_t* write_off_gm,
    uint8_t* tile_off_gm,
    uint8_t* meta_gm,
    uint8_t* bin_entries_gm,
    uint8_t* csr_u_gm,
    uint8_t* csr_v_gm,
    uint8_t* csr_lod_gm,
    uint8_t* pixel_to_csr_gm,
    uint8_t* swizzled_gm,
    uint8_t* coarse_buf_gm,
    uint8_t* csr_fwd_gm,
    uint8_t* out_gm,
    int32_t levels,
    int32_t coarse_start_level,
    int32_t coarse_elements,
    int32_t n,
    int32_t total_fine_tiles,
    int32_t total_fine_tasks,
    int32_t tiles_stride,
    int32_t scatter_passes,
    uint32_t max_entries,
    int32_t boundary,
    int32_t run_postman);

extern "C" void trilinear_v04_backward_do(
    void* stream,
    uint32_t blockDim,
    uint8_t* pyramid_gm,
    uint8_t* level_dims_gm,
    uint8_t* level_planar_offsets_gm,
    uint8_t* level_coarse_offsets_gm,
    uint8_t* level_ntx_gm,
    uint8_t* level_fine_tile_base_gm,
    uint8_t* tile_meta_gm,
    uint8_t* task_meta_gm,
    uint8_t* uv_gm,
    uint8_t* lod_gm,
    uint8_t* tri_id_gm,
    uint8_t* grad_out_gm,
    uint8_t* p_tiles_gm,
    uint8_t* counts_gm,
    uint8_t* write_off_gm,
    uint8_t* tile_off_gm,
    uint8_t* meta_gm,
    uint8_t* bin_entries_gm,
    uint8_t* csr_u_gm,
    uint8_t* csr_v_gm,
    uint8_t* csr_lod_gm,
    uint8_t* csr_go_gm,
    uint8_t* pixel_to_csr_gm,
    uint8_t* swizzled_gm,
    uint8_t* coarse_buf_gm,
    uint8_t* csr_bwd_gm,
    uint8_t* d_interior_gm,
    uint8_t* halo_grad_gm,
    uint8_t* partial_coarse_grad_gm,
    uint8_t* d_levels_gm,
    uint8_t* d_uv_gm,
    uint8_t* d_lod_gm,
    int32_t levels,
    int32_t coarse_start_level,
    int32_t coarse_elements,
    int32_t n,
    int32_t total_fine_tiles,
    int32_t total_fine_tasks,
    int32_t tiles_stride,
    int32_t scatter_passes,
    uint32_t max_entries,
    int32_t boundary,
    int32_t with_lod,
    int32_t run_postman,
    int32_t run_pack,
    int32_t use_pregather_go);

static inline void check_npu_fp32(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.device().type() == c10::DeviceType::PrivateUse1, name, " must be on NPU (PrivateUse1)");
    TORCH_CHECK(t.is_contiguous() && t.scalar_type() == torch::kFloat32, name, " must be contiguous float32");
}

static inline uint8_t* ptr_u8(const torch::Tensor& t) {
    return reinterpret_cast<uint8_t*>(t.data_ptr<float>());
}

static inline uint8_t* ptr_any_u8(const torch::Tensor& t) {
    return reinterpret_cast<uint8_t*>(t.data_ptr());
}

static inline uint8_t* ptr_i32_u8(const torch::Tensor& t) {
    return reinterpret_cast<uint8_t*>(t.data_ptr<int32_t>());
}

static inline void* current_npu_stream(int32_t device_index) {
    // stream(true) flushes torch_npu's host task queue into the ACL stream without host-device sync,
    // guaranteeing preceding torch::empty/zeros/stack ops execute before our Ascend C kernel.
    return c10_npu::getCurrentNPUStream(device_index).stream(true);
}

static inline void* current_npu_stream(const torch::Tensor& t) {
    return current_npu_stream(t.device().index());
}

// Keep legacy SIMD DMA and signed device offsets inside their allocations.
static int64_t checked_pixels(uint32_t h, uint32_t w, uint32_t blocks, const torch::Tensor& packed) {
    const uint64_t n = uint64_t(h) * w;
    TORCH_CHECK(n > 0 && n <= 0x1fffffff && n % 64 == 0,
                "H*W must be positive, fit four planes and be divisible by 64");
    TORCH_CHECK(blocks >= 1 && blocks <= 32, "block_dim must be in [1,32]");
    TORCH_CHECK(packed.dim() == 2 && packed.size(1) == 16 &&
                packed.size(0) > 0 && packed.size(0) <= 0xffffff,
                "Expected nonempty [T,16] with FP32-exact triangle ids");
    return static_cast<int64_t>(n);
}

static void check_plane(const torch::Tensor& tensor, const torch::Tensor& packed,
                        int64_t planes, int64_t pixels) {
    TORCH_CHECK(tensor.device() == packed.device() &&
                ((planes == 1 && tensor.dim() == 1 && tensor.size(0) == pixels) ||
                 (tensor.dim() == 2 && tensor.size(0) == planes && tensor.size(1) == pixels)),
                "Device or image dimensions do not match the launch");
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
    const auto pixels = checked_pixels(H, W, blockDim, triParams);
    check_plane(gx, triParams, 1, pixels);
    check_plane(gy, triParams, 1, pixels);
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
    const auto pixels = checked_pixels(H, W, blockDim, triParams);
    check_plane(gx, triParams, 1, pixels);
    check_plane(gy, triParams, 1, pixels);
    check_plane(rastSoA, triParams, 4, pixels);
    check_plane(dRastUV, triParams, 2, pixels);
    TORCH_CHECK(triParams.size(0) <= 32, "This kernel supports at most 32 triangles");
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
    const auto pixels = checked_pixels(H, W, blockDim, triAttr);
    check_plane(rastSoA, triAttr, 4, pixels);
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
    const auto pixels = checked_pixels(H, W, blockDim, triAttr);
    check_plane(rastSoA, triAttr, 4, pixels);
    check_plane(dImgSoA, triAttr, 3, pixels);
    uint32_t numTris = static_cast<uint32_t>(triAttr.size(0));
    int64_t nPix = static_cast<int64_t>(H) * static_cast<int64_t>(W);

    auto dRastUV = torch::zeros({2, nPix}, triAttr.options());
    void* stream = current_npu_stream(triAttr);
    if (numTris <= static_cast<uint32_t>(ascend_diffrast::interpolate_v05::kTrisPerGroup)) {
        auto partialAttr = torch::zeros({static_cast<int64_t>(blockDim), static_cast<int64_t>(numTris), 16}, triAttr.options());
        interpolate_bwd_from_dimg_simd_do(
            blockDim, stream, ptr_u8(rastSoA), ptr_u8(dImgSoA), ptr_u8(triAttr),
            ptr_u8(dRastUV), ptr_u8(partialAttr), H, W, numTris);
        return std::make_tuple(partialAttr.sum(0), dRastUV);
    }

    const int32_t attrChannels = static_cast<int32_t>(dImgSoA.size(0));
    const auto planned = ascend_diffrast::interpolate_v05::build_plan(
        static_cast<int32_t>(H), static_cast<int32_t>(W), static_cast<int32_t>(numTris), attrChannels);
    TORCH_CHECK(planned.ok(), "INTERPOLATE_V05_PLAN_INVALID: ", planned.message);
    const auto& ip = planned.plan;

    auto dAttr = torch::empty({static_cast<int64_t>(numTris), static_cast<int64_t>(ip.attr_stride_elems)}, triAttr.options());
    auto i32_opts = triAttr.options().dtype(torch::kInt32);
    auto counts = torch::empty({32, static_cast<int64_t>(ip.groups_stride)}, i32_opts);
    auto write_off = torch::empty({32, static_cast<int64_t>(ip.groups_stride)}, i32_opts);
    auto group_off = torch::empty({static_cast<int64_t>(ip.groups_stride) + 1}, i32_opts);
    auto prefix_meta = torch::empty({4}, i32_opts);
    auto csr_pixels = torch::empty({nPix}, i32_opts);

    interpolate_v05_bwd_do(
        stream, blockDim, ptr_u8(rastSoA), ptr_u8(dImgSoA), ptr_u8(triAttr),
        ptr_i32_u8(counts), ptr_i32_u8(write_off), ptr_i32_u8(group_off), ptr_i32_u8(prefix_meta),
        ptr_i32_u8(csr_pixels), ptr_u8(dRastUV), ptr_u8(dAttr),
        static_cast<int32_t>(H), static_cast<int32_t>(W), static_cast<int32_t>(numTris),
        ip.attr_channels, ip.attr_stride_elems, ip.num_groups, ip.groups_stride);
    return std::make_tuple(dAttr, dRastUV);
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
    const auto pixels = checked_pixels(H, W, blockDim, triParams);
    check_plane(imgSoA, triParams, 3, pixels);
    check_plane(rastSoA, triParams, 4, pixels);
    TORCH_CHECK(triParams.size(0) <= 32, "This kernel supports at most 32 triangles");
    TORCH_CHECK(W <= 1024 && W % 64 == 0, "Dense AA needs width <=1024 divisible by 64");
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
    const auto pixels = checked_pixels(H, W, blockDim, triParams);
    check_plane(imgSoA, triParams, 3, pixels);
    check_plane(rastSoA, triParams, 4, pixels);
    check_plane(dOutSoA, triParams, 3, pixels);
    TORCH_CHECK(triParams.size(0) <= 32, "This kernel supports at most 32 triangles");
    TORCH_CHECK(W <= 1024 && W % 64 == 0, "Dense AA needs width <=1024 divisible by 64");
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

static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> py_antialias_sparse_delta_fwd(
    torch::Tensor imgSoA,
    const torch::Tensor& rastSoA,
    const torch::Tensor& triParams,
    uint32_t H,
    uint32_t W,
    uint32_t blockDim,
    int32_t maxEdgesPerCore) {
    check_npu_fp32(imgSoA, "imgSoA");
    check_npu_fp32(rastSoA, "rastSoA");
    check_npu_fp32(triParams, "triParams");
    const auto pixels = checked_pixels(H, W, blockDim, triParams);
    check_plane(imgSoA, triParams, 3, pixels);
    check_plane(rastSoA, triParams, 4, pixels);
    TORCH_CHECK(blockDim == 32 && triParams.size(0) <= 0x3fffff, "Sparse AA launch limits");
    uint32_t numTris = static_cast<uint32_t>(triParams.size(0));
    const int64_t tiles = int64_t((H + 15) / 16) * ((W + 15) / 16);
    const int64_t capacity = std::max<int64_t>(maxEdgesPerCore, ((tiles + 31) / 32) * 512);
    TORCH_CHECK(capacity <= 0x7fffff, "Sparse AA edge offsets exceed int32");
    const int32_t max_edges = static_cast<int32_t>(capacity);

    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(imgSoA.device());
    auto active_edges = torch::empty({static_cast<int64_t>(blockDim), max_edges, 8}, i32_opts);
    auto core_counts = torch::zeros({static_cast<int64_t>(blockDim) * 16}, i32_opts);
    auto delta_buf = torch::empty({static_cast<int64_t>(blockDim), max_edges, 8}, imgSoA.options());

    void* stream = current_npu_stream(imgSoA);
    launch_antialias_fwd_sparse_delta(
        stream, blockDim, ptr_u8(imgSoA), ptr_u8(rastSoA), ptr_u8(triParams),
        reinterpret_cast<uint8_t*>(active_edges.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(core_counts.data_ptr<int32_t>()),
        ptr_u8(delta_buf), static_cast<int32_t>(H), static_cast<int32_t>(W),
        static_cast<int32_t>(numTris), max_edges);
    return std::make_tuple(imgSoA, active_edges, core_counts, delta_buf);
}

static std::tuple<torch::Tensor, torch::Tensor> py_antialias_sparse_delta_bwd(
    torch::Tensor dOutSoAInplace,
    const torch::Tensor& triParams,
    const torch::Tensor& activeEdges,
    const torch::Tensor& coreCounts,
    const torch::Tensor& deltaBuf,
    uint32_t H,
    uint32_t W,
    uint32_t blockDim) {
    check_npu_fp32(dOutSoAInplace, "dOutSoAInplace");
    check_npu_fp32(triParams, "triParams");
    check_npu_fp32(deltaBuf, "deltaBuf");
    const auto pixels = checked_pixels(H, W, blockDim, triParams);
    check_plane(dOutSoAInplace, triParams, 3, pixels);
    TORCH_CHECK(blockDim == 32 && triParams.size(0) <= 0x3fffff, "Sparse AA launch limits");
    TORCH_CHECK(activeEdges.device() == triParams.device() && coreCounts.device() == triParams.device() &&
                deltaBuf.device() == triParams.device() && activeEdges.scalar_type() == torch::kInt32 &&
                coreCounts.scalar_type() == torch::kInt32 && activeEdges.is_contiguous() && coreCounts.is_contiguous() &&
                activeEdges.dim() == 3 && activeEdges.size(0) == 32 && activeEdges.size(2) == 8 &&
                activeEdges.size(1) >= 256 && activeEdges.size(1) <= 0x7fffff &&
                deltaBuf.sizes() == activeEdges.sizes() && coreCounts.numel() == 512, "Malformed sparse AA state");
    uint32_t numTris = static_cast<uint32_t>(triParams.size(0));
    int32_t max_edges = static_cast<int32_t>(activeEdges.size(1));
    auto partialTri = torch::zeros({static_cast<int64_t>(blockDim), static_cast<int64_t>(numTris), 16}, dOutSoAInplace.options());
    void* stream = current_npu_stream(dOutSoAInplace);
    launch_antialias_bwd_sparse_delta(
        stream, blockDim, ptr_u8(dOutSoAInplace), ptr_u8(triParams),
        reinterpret_cast<uint8_t*>(activeEdges.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(coreCounts.data_ptr<int32_t>()),
        ptr_u8(deltaBuf), ptr_u8(partialTri),
        static_cast<int32_t>(H), static_cast<int32_t>(W),
        static_cast<int32_t>(numTris), max_edges);
    return std::make_tuple(dOutSoAInplace, partialTri.sum(0));
}

static torch::Tensor py_texture_fwd(
    const torch::Tensor& texSoA,
    const torch::Tensor& uvSoA,
    const torch::Tensor& triId,
    int32_t boundaryMode,
    uint32_t blockDim) {
    check_npu_fp32(texSoA, "texSoA");
    check_npu_fp32(uvSoA, "uvSoA");
    TORCH_CHECK(triId.device().type() == c10::DeviceType::PrivateUse1 &&
                triId.is_contiguous() && triId.scalar_type() == torch::kInt32,
                "triId must be contiguous int32 on NPU");
    TORCH_CHECK(texSoA.dim() == 3 && texSoA.size(0) == 3, "texSoA must have shape [3, Th, Tw]");
    TORCH_CHECK(uvSoA.dim() == 2 && uvSoA.size(0) == 2, "uvSoA must have shape [2, N]");
    TORCH_CHECK(blockDim == 32 && texSoA.dim() == 3 && texSoA.size(0) == 3 &&
                texSoA.numel() > 0 && texSoA.numel() <= 0x7fffffff &&
                uvSoA.device() == texSoA.device() && triId.device() == texSoA.device() &&
                uvSoA.dim() == 2 && uvSoA.size(0) == 2 && uvSoA.size(1) > 0 &&
                uvSoA.size(1) <= 0x1fffffff && uvSoA.size(1) % 8 == 0 &&
                triId.numel() == uvSoA.size(1), "Invalid bilinear launch or unaligned sample count");
    int32_t Th = static_cast<int32_t>(texSoA.size(1));
    int32_t Tw = static_cast<int32_t>(texSoA.size(2));
    int32_t N = static_cast<int32_t>(uvSoA.size(1));
    TORCH_CHECK(triId.numel() == N, "triId length must match N");

    auto outSoA = torch::empty({3, N}, texSoA.options());
    void* stream = current_npu_stream(texSoA);
    launch_texture_fwd_simd(
        stream, blockDim,
        ptr_u8(texSoA), ptr_u8(uvSoA), reinterpret_cast<uint8_t*>(triId.data_ptr<int32_t>()),
        ptr_u8(outSoA), Th, Tw, N, boundaryMode);
    return outSoA;
}

static std::tuple<torch::Tensor, torch::Tensor> py_texture_bwd(
    const torch::Tensor& texSoA,
    const torch::Tensor& uvSoA,
    const torch::Tensor& triId,
    const torch::Tensor& dOutSoA,
    int32_t boundaryMode,
    uint32_t blockDim) {
    check_npu_fp32(texSoA, "texSoA");
    check_npu_fp32(uvSoA, "uvSoA");
    check_npu_fp32(dOutSoA, "dOutSoA");
    TORCH_CHECK(triId.device().type() == c10::DeviceType::PrivateUse1 &&
                triId.is_contiguous() && triId.scalar_type() == torch::kInt32,
                "triId must be contiguous int32 on NPU");
    TORCH_CHECK(blockDim == 32 && texSoA.dim() == 3 && texSoA.size(0) == 3 &&
                texSoA.numel() > 0 && texSoA.numel() <= 0x7fffffff &&
                uvSoA.device() == texSoA.device() && triId.device() == texSoA.device() &&
                uvSoA.dim() == 2 && uvSoA.size(0) == 2 && uvSoA.size(1) > 0 &&
                uvSoA.size(1) <= 0x1fffffff && uvSoA.size(1) % 8 == 0 &&
                triId.numel() == uvSoA.size(1), "Invalid bilinear launch or unaligned sample count");
    check_plane(dOutSoA, texSoA, 3, uvSoA.size(1));
    int32_t Th = static_cast<int32_t>(texSoA.size(1));
    int32_t Tw = static_cast<int32_t>(texSoA.size(2));
    int32_t N = static_cast<int32_t>(uvSoA.size(1));

    auto dTexSoA = torch::zeros({3, Th, Tw}, texSoA.options());
    auto dUvSoA = torch::empty({2, N}, texSoA.options());
    void* stream = current_npu_stream(texSoA);
    launch_texture_bwd_simd(
        stream, blockDim,
        ptr_u8(texSoA), ptr_u8(uvSoA), reinterpret_cast<uint8_t*>(triId.data_ptr<int32_t>()),
        ptr_u8(dOutSoA), ptr_u8(dTexSoA), ptr_u8(dUvSoA), Th, Tw, N, boundaryMode);
    return std::make_tuple(dTexSoA, dUvSoA);
}

static torch::Tensor host_i32_to_device(const std::vector<int32_t>& values, const torch::TensorOptions& options) {
    auto cpu = torch::from_blob(const_cast<int32_t*>(values.data()),
                                {static_cast<int64_t>(values.size())},
                                torch::TensorOptions().dtype(torch::kInt32)).clone();
    return cpu.to(options.device());
}

static torch::Tensor host_u32_to_device(const std::vector<uint32_t>& values, const torch::TensorOptions& options) {
    std::vector<int32_t> signed_values(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        signed_values[i] = static_cast<int32_t>(values[i]);
    }
    return host_i32_to_device(signed_values, options);
}

struct MipmapLevelDeviceTables {
    bool has_fwd = false;
    bool has_bwd = false;
    torch::Tensor h_first, h_num, h_count;
    torch::Tensor w_first, w_num, w_count;
    torch::Tensor h_inv_out, h_inv_num, h_inv_count;
    torch::Tensor w_inv_out, w_inv_num, w_inv_count;
};

static MipmapLevelDeviceTables get_mipmap_level_tables(
    const ascend_diffrast::mipmap::LevelPlan& plan,
    const torch::TensorOptions& options,
    bool need_bwd) {
    using Key = std::tuple<int32_t, int32_t, int32_t>;
    static std::mutex mu;
    static std::map<Key, MipmapLevelDeviceTables> cache;
    const Key key{static_cast<int32_t>(options.device().index()), plan.in_h, plan.in_w};
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it == cache.end()) {
        if (cache.size() >= 256) {
            cache.clear();
        }
        it = cache.emplace(key, MipmapLevelDeviceTables{}).first;
    }
    auto& entry = it->second;
    if (!need_bwd && !entry.has_fwd) {
        entry.h_first = host_i32_to_device(plan.height.first, options);
        entry.h_num = host_u32_to_device(plan.height.num, options);
        entry.h_count = host_u32_to_device(plan.height.count, options);
        entry.w_first = host_i32_to_device(plan.width.first, options);
        entry.w_num = host_u32_to_device(plan.width.num, options);
        entry.w_count = host_u32_to_device(plan.width.count, options);
        entry.has_fwd = true;
    }
    if (need_bwd && !entry.has_bwd) {
        entry.h_inv_out = host_i32_to_device(plan.height.inv_out, options);
        entry.h_inv_num = host_u32_to_device(plan.height.inv_num, options);
        entry.h_inv_count = host_u32_to_device(plan.height.inv_count, options);
        entry.w_inv_out = host_i32_to_device(plan.width.inv_out, options);
        entry.w_inv_num = host_u32_to_device(plan.width.inv_num, options);
        entry.w_inv_count = host_u32_to_device(plan.width.inv_count, options);
        entry.has_bwd = true;
    }
    return entry;
}

struct TrilinearMetaDeviceTables {
    bool has_fwd = false;
    bool has_bwd = false;
    torch::Tensor d_dims, d_offsets;
    torch::Tensor d_ntx, d_tbase, d_tmeta;
};

static TrilinearMetaDeviceTables get_trilinear_meta_tables(
    int32_t H,
    int32_t W,
    const ascend_diffrast::trilinear::Plan& tplan,
    const torch::TensorOptions& options,
    bool need_bwd) {
    using Key = std::tuple<int32_t, int32_t, int32_t>;
    static std::mutex mu;
    static std::map<Key, TrilinearMetaDeviceTables> cache;
    const Key key{static_cast<int32_t>(options.device().index()), H, W};
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it == cache.end()) {
        if (cache.size() >= 256) {
            cache.clear();
        }
        it = cache.emplace(key, TrilinearMetaDeviceTables{}).first;
    }
    auto& entry = it->second;
    if (!entry.has_fwd) {
        entry.d_dims = host_i32_to_device(tplan.level_dims, options);
        entry.d_offsets = host_i32_to_device(tplan.level_offsets, options);
        entry.has_fwd = true;
    }
    if (need_bwd && !entry.has_bwd) {
        entry.d_ntx = host_i32_to_device(tplan.level_ntx, options);
        entry.d_tbase = host_i32_to_device(tplan.level_tile_base, options);
        entry.d_tmeta = host_i32_to_device(tplan.tile_meta, options);
        entry.has_bwd = true;
    }
    return entry;
}

struct TrilinearV04MetaDeviceTables {
    torch::Tensor d_dims;
    torch::Tensor d_planar_offsets;
    torch::Tensor d_coarse_offsets;
    torch::Tensor d_ntx;
    torch::Tensor d_fine_tile_base;
    torch::Tensor d_tile_meta;
    torch::Tensor d_task_meta;
};

static std::shared_ptr<TrilinearV04MetaDeviceTables> make_trilinear_v04_meta_tables(
    const ascend_diffrast::trilinear_v04::Plan& vplan,
    const torch::TensorOptions& options) {
    // Metadata is immutable and owned by the stream-specific workspace.  A
    // process-wide table cache would allow one stream to observe a tensor whose
    // H2D copy is still pending on another stream.
    auto entry = std::make_shared<TrilinearV04MetaDeviceTables>();
    entry->d_dims = host_i32_to_device(vplan.level_dims, options);
    entry->d_planar_offsets = host_i32_to_device(vplan.level_planar_offsets, options);
    entry->d_coarse_offsets = host_i32_to_device(vplan.level_coarse_offsets, options);
    entry->d_ntx = host_i32_to_device(vplan.level_ntx, options);
    entry->d_fine_tile_base = host_i32_to_device(vplan.level_fine_tile_base, options);
    if (!vplan.tile_meta_flat.empty()) {
        entry->d_tile_meta = host_i32_to_device(vplan.tile_meta_flat, options);
    } else {
        entry->d_tile_meta = torch::zeros({10}, options.dtype(torch::kInt32));
    }
    if (!vplan.task_meta_flat.empty()) {
        entry->d_task_meta = host_i32_to_device(vplan.task_meta_flat, options);
    } else {
        entry->d_task_meta = torch::zeros({4}, options.dtype(torch::kInt32));
    }
    return entry;
}

struct TrilinearV04PlanWorkspace {
    ascend_diffrast::trilinear_v04::WorkspaceReuseState reuse_state;
    std::shared_ptr<TrilinearV04MetaDeviceTables> meta_tables;
    torch::Tensor p_tiles;
    torch::Tensor pixel_to_csr;
    torch::Tensor counts;
    torch::Tensor write_off;
    torch::Tensor tile_off;
    torch::Tensor meta;
    torch::Tensor bin_entries;
    torch::Tensor csr_u;
    torch::Tensor csr_v;
    torch::Tensor csr_lod;
    torch::Tensor csr_go;
    torch::Tensor swizzled;
    torch::Tensor coarse_buf;
    torch::Tensor csr_fwd;
    torch::Tensor csr_bwd;
    torch::Tensor d_interior;
    torch::Tensor halo_grad;
    torch::Tensor partial_coarse_grad;
    // Strong references prevent TensorImpl address reuse while this workspace
    // still considers the geometry reusable.
    torch::Tensor bound_uv;
    torch::Tensor bound_tri_id;
    torch::Tensor bound_lod;
    torch::Tensor bound_uv_da;
};

static std::shared_ptr<TrilinearV04PlanWorkspace> allocate_trilinear_v04_workspace(
    const ascend_diffrast::trilinear_v04::Plan& plan,
    int64_t N,
    const torch::Device& dev) {
    auto ws = std::make_shared<TrilinearV04PlanWorkspace>();
    auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    ws->meta_tables = make_trilinear_v04_meta_tables(plan, i32_opts);
    const int64_t n_pad = std::max<int64_t>(1, N);
    const int64_t max_entries = std::max<int64_t>(1, static_cast<int64_t>(plan.max_fine_entries));
    const int64_t fine_tiles = plan.total_fine_tiles;
    const int64_t t_stride = std::max<int64_t>(1, static_cast<int64_t>(plan.tiles_stride));

    ws->p_tiles = torch::empty({n_pad, 2}, i32_opts);
    ws->pixel_to_csr = torch::empty({n_pad, 2}, i32_opts);
    if (fine_tiles > 0) {
        const int64_t fine_tasks = std::max<int64_t>(1, static_cast<int64_t>(plan.total_fine_tasks));
        ws->counts = torch::zeros({32, t_stride}, i32_opts);
        ws->write_off = torch::empty({32, t_stride}, i32_opts);
        ws->tile_off = torch::empty({fine_tiles + 8}, i32_opts);
        ws->meta = torch::empty({8}, i32_opts);
        ws->bin_entries = torch::empty({max_entries}, i32_opts);
        ws->csr_u = torch::empty({max_entries}, f32_opts);
        ws->csr_v = torch::empty({max_entries}, f32_opts);
        ws->csr_lod = torch::empty({max_entries}, f32_opts);
        ws->csr_go = torch::empty({max_entries, 4}, f32_opts);
        ws->swizzled = torch::empty({static_cast<int64_t>(plan.swizzled_elements)}, f32_opts);
        ws->csr_fwd = torch::empty({max_entries, 4}, f32_opts);
        ws->csr_bwd = torch::empty({max_entries, 4}, f32_opts);
        ws->d_interior = torch::empty({fine_tasks * 3 * 1024}, f32_opts);
        ws->halo_grad = torch::empty({static_cast<int64_t>(plan.halo_grad_elements)}, f32_opts);
    } else {
        ws->counts = torch::empty({1}, i32_opts);
        ws->write_off = torch::empty({1}, i32_opts);
        ws->tile_off = torch::empty({1}, i32_opts);
        ws->meta = torch::empty({8}, i32_opts);
        ws->bin_entries = torch::empty({1}, i32_opts);
        ws->csr_u = torch::empty({1}, f32_opts);
        ws->csr_v = torch::empty({1}, f32_opts);
        ws->csr_lod = torch::empty({1}, f32_opts);
        ws->csr_go = torch::empty({1, 4}, f32_opts);
        ws->swizzled = torch::empty({1}, f32_opts);
        ws->csr_fwd = torch::empty({1, 4}, f32_opts);
        ws->csr_bwd = torch::empty({1, 4}, f32_opts);
        ws->d_interior = torch::empty({1}, f32_opts);
        ws->halo_grad = torch::empty({1}, f32_opts);
    }
    const int64_t coarse_pad = std::max<int64_t>(1, static_cast<int64_t>(plan.coarse_elements));
    ws->coarse_buf = torch::empty({coarse_pad}, f32_opts);
    ws->partial_coarse_grad = torch::empty({32, coarse_pad}, f32_opts);
    return ws;
}

struct TrilinearV04PlanCache {
    int32_t H = 0;
    int32_t W = 0;
    int64_t N = 0;
    int32_t boundary = 0;
    uint64_t coarse_budget_bytes = ascend_diffrast::trilinear_v04::kDefaultCoarseBudgetBytes;
    int32_t device_index = -1;
    uint64_t plan_version = 0;
    bool frozen_geometry = false;

    ascend_diffrast::trilinear_v04::Plan plan;
    mutable std::mutex mu;
    std::shared_ptr<TrilinearV04PlanWorkspace> workspace;
    void* last_stream = nullptr;
    void* capture_stream = nullptr;
    uint64_t graph_lease = 0;

    void invalidate() {
        std::lock_guard<std::mutex> lock(mu);
        TORCH_CHECK(graph_lease == 0,
                    "TRILINEAR_V04_PLAN_CACHE_GRAPH_OWNED: captured graph owns this workspace");
        if (workspace) workspace->reuse_state.invalidate();
        plan.temporal_plan.valid = false;
    }

    bool is_valid() const {
        std::lock_guard<std::mutex> lock(mu);
        return workspace && workspace->reuse_state.valid;
    }

    bool get_frozen_geometry() const {
        std::lock_guard<std::mutex> lock(mu);
        return frozen_geometry;
    }

    void set_frozen_geometry(bool value) {
        std::lock_guard<std::mutex> lock(mu);
        TORCH_CHECK(graph_lease == 0,
                    "TRILINEAR_V04_PLAN_CACHE_GRAPH_OWNED: captured graph owns this workspace");
        frozen_geometry = value;
        plan.temporal_plan.frozen_geometry = value;
    }

    bool is_graph_owned() const {
        std::lock_guard<std::mutex> lock(mu);
        return graph_lease != 0;
    }

    void prepare_graph_capture(uint64_t lease) {
        std::lock_guard<std::mutex> lock(mu);
        TORCH_CHECK(workspace, "TRILINEAR_V04_PLAN_CACHE_EMPTY_WORKSPACE");
        TORCH_CHECK(lease != 0, "TRILINEAR_V04_GRAPH_LEASE_INVALID: lease token must be non-zero");
        TORCH_CHECK(graph_lease == 0,
                    "TRILINEAR_V04_PLAN_CACHE_GRAPH_OWNED: reset the existing graph lease first");
        if (last_stream != nullptr) {
            const aclError sync_err = aclrtSynchronizeStream(static_cast<aclrtStream>(last_stream));
            TORCH_CHECK(sync_err == ACL_SUCCESS,
                        "TRILINEAR_V04_PLAN_CACHE_STREAM_SYNC_FAILED: ", static_cast<int>(sync_err));
        }
        graph_lease = lease;
        capture_stream = nullptr;
        last_stream = nullptr;
    }

    void release_graph_lease(uint64_t lease) {
        std::lock_guard<std::mutex> lock(mu);
        TORCH_CHECK(lease != 0 && graph_lease == lease,
                    "TRILINEAR_V04_GRAPH_LEASE_MISMATCH: cannot release workspace for another graph");
        TORCH_CHECK(workspace, "TRILINEAR_V04_PLAN_CACHE_EMPTY_WORKSPACE");
        workspace->reuse_state.invalidate();
        plan.temporal_plan.valid = false;
        graph_lease = 0;
        capture_stream = nullptr;
        last_stream = nullptr;
    }

    std::shared_ptr<TrilinearV04PlanWorkspace> workspace_for_locked(
        void* stream, uint64_t captureLease) {
        TORCH_CHECK(workspace, "TRILINEAR_V04_PLAN_CACHE_EMPTY_WORKSPACE");
        if (captureLease != 0) {
            TORCH_CHECK(graph_lease == captureLease,
                        "TRILINEAR_V04_GRAPH_LEASE_MISMATCH: capture token does not own this cache");
            if (capture_stream == nullptr) capture_stream = stream;
            TORCH_CHECK(capture_stream == stream,
                        "TRILINEAR_V04_PLAN_CACHE_CAPTURE_CONFLICT: one captured graph owns this cache");
            last_stream = stream;
            return workspace;
        }
        TORCH_CHECK(graph_lease == 0,
                    "TRILINEAR_V04_PLAN_CACHE_GRAPH_OWNED: captured graph owns this workspace; "
                    "eager use is forbidden until graph reset and lease release");
        if (last_stream && last_stream != stream) {
            // Serialize cross-stream reuse explicitly.  Calls on one stream are
            // already ordered by that stream and do not pay a host sync.
            const aclError sync_err = aclrtSynchronizeStream(static_cast<aclrtStream>(last_stream));
            TORCH_CHECK(sync_err == ACL_SUCCESS,
                        "TRILINEAR_V04_PLAN_CACHE_STREAM_SYNC_FAILED: ", static_cast<int>(sync_err));
        }
        last_stream = stream;
        return workspace;
    }

    bool matches(int32_t h, int32_t w, int64_t n, int32_t bnd, uint64_t budget, int32_t dev_idx) const {
        return H == h && W == w && N == n && boundary == bnd &&
               coarse_budget_bytes == budget && device_index == dev_idx;
    }

    int32_t levels() const { return plan.levels; }
    int32_t coarse_start_level() const { return plan.coarse_start_level; }
    int32_t total_fine_tiles() const { return plan.total_fine_tiles; }
    int32_t total_fine_tasks() const { return plan.total_fine_tasks; }
    int32_t coarse_elements() const { return plan.coarse_elements; }
    uint64_t total_workspace_bytes() const { return plan.temporal_plan.total_workspace_bytes; }
};

static ascend_diffrast::trilinear_v04::TensorFingerprint make_tensor_fingerprint(
    const torch::Tensor& tensor) {
    ascend_diffrast::trilinear_v04::TensorFingerprint fp;
    auto* impl = tensor.unsafeGetTensorImpl();
    fp.identity = reinterpret_cast<std::uintptr_t>(impl);
    if (impl->version_counter().enabled()) {
        fp.version = impl->version_counter().current_version();
        fp.versioned = true;
    }
    return fp;
}

static ascend_diffrast::trilinear_v04::GeometryKey make_geometry_key(
    const torch::Tensor& uv,
    const torch::Tensor& triId,
    const std::optional<torch::Tensor>& lodOpt,
    const std::optional<torch::Tensor>& uvDaOpt) {
    ascend_diffrast::trilinear_v04::GeometryKey key;
    key.uv = make_tensor_fingerprint(uv);
    key.tri_id = make_tensor_fingerprint(triId);
    key.has_lod = lodOpt.has_value();
    key.has_uv_da = uvDaOpt.has_value();
    if (key.has_lod) key.lod = make_tensor_fingerprint(*lodOpt);
    if (key.has_uv_da) key.uv_da = make_tensor_fingerprint(*uvDaOpt);
    return key;
}

static void bind_workspace_geometry(
    TrilinearV04PlanWorkspace& ws,
    const ascend_diffrast::trilinear_v04::GeometryKey& key,
    const torch::Tensor& uv,
    const torch::Tensor& triId,
    const std::optional<torch::Tensor>& lodOpt,
    const std::optional<torch::Tensor>& uvDaOpt) {
    ws.bound_uv = uv;
    ws.bound_tri_id = triId;
    ws.bound_lod = lodOpt.has_value() ? *lodOpt : torch::Tensor();
    ws.bound_uv_da = uvDaOpt.has_value() ? *uvDaOpt : torch::Tensor();
    ws.reuse_state.bind(key);
}

static std::shared_ptr<TrilinearV04PlanCache> create_trilinear_v04_plan_cache(
    int32_t H,
    int32_t W,
    int64_t N,
    const torch::Device& dev,
    int32_t boundaryMode,
    uint64_t coarseBudgetBytes,
    bool frozenGeometry) {
    TORCH_CHECK(dev.type() == c10::DeviceType::PrivateUse1,
                "TrilinearV04PlanCache requires an NPU device");
    TORCH_CHECK(N >= 0, "sample_count must be non-negative");
    ascend_diffrast::trilinear_v04::Limits lim;
    lim.coarse_budget_bytes = coarseBudgetBytes;
    const auto planned = ascend_diffrast::trilinear_v04::plan(
        H, W, static_cast<uint64_t>(N), boundaryMode, lim);
    TORCH_CHECK(planned.ok(), "TRILINEAR_V04_PLAN_INVALID: ", planned.message);

    auto cache = std::make_shared<TrilinearV04PlanCache>();
    cache->H = H;
    cache->W = W;
    cache->N = N;
    cache->boundary = boundaryMode;
    cache->coarse_budget_bytes = coarseBudgetBytes;
    cache->device_index = dev.index();
    cache->frozen_geometry = frozenGeometry;
    cache->plan = planned.plan;
    cache->plan.temporal_plan.frozen_geometry = frozenGeometry;
    cache->plan_version = cache->plan.temporal_plan.plan_version;
    // Materialize the initial stream workspace at creation time so an
    // NPUGraph capture on the current stream never allocates inside capture.
    void* initial_stream = current_npu_stream(dev.index());
    std::lock_guard<std::mutex> lock(cache->mu);
    cache->workspace = allocate_trilinear_v04_workspace(cache->plan, N, dev);
    cache->last_stream = initial_stream;
    return cache;
}

static torch::Tensor py_mipmap_level(const torch::Tensor& tex, uint32_t blockDim) {
    check_npu_fp32(tex, "tex");
    TORCH_CHECK(tex.dim() == 3 && tex.size(0) >= 1, "tex must have shape [C, H, W] with C >= 1");
    const int32_t C = static_cast<int32_t>(tex.size(0));
    const int32_t H = static_cast<int32_t>(tex.size(1));
    const int32_t W = static_cast<int32_t>(tex.size(2));
    TORCH_CHECK(blockDim >= 1 && blockDim <= 32, "blockDim must be in [1, 32]");

    const auto planned = ascend_diffrast::mipmap::plan_level(H, W);
    TORCH_CHECK(planned.ok(), "MIPMAP_PLAN_INVALID: ", planned.message);
    const auto& plan = planned.plan;

    auto out = torch::empty({C, plan.out_h, plan.out_w}, tex.options());
    const int64_t horiz_elems = static_cast<int64_t>(C) * static_cast<int64_t>(H) * static_cast<int64_t>(plan.out_w);
    auto workspace = torch::empty({horiz_elems}, tex.options());
    auto tables = get_mipmap_level_tables(plan, tex.options(), /*need_bwd=*/false);

    void* stream = current_npu_stream(tex);
    mipmap_level_do(
        stream, blockDim, ptr_u8(tex), ptr_u8(workspace), ptr_u8(out),
        reinterpret_cast<uint8_t*>(tables.w_first.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(tables.w_num.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(tables.w_count.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(tables.h_first.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(tables.h_num.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(tables.h_count.data_ptr<int32_t>()),
        H, W, plan.out_h, plan.out_w, plan.width.den, plan.height.den, C);
    return out;
}

static torch::Tensor py_mipmap_level_backward(
    const torch::Tensor& grad_out,
    int32_t H,
    int32_t W,
    uint32_t blockDim) {
    check_npu_fp32(grad_out, "grad_out");
    TORCH_CHECK(grad_out.dim() == 3 && grad_out.size(0) >= 1,
                "grad_out must have shape [C, OH, OW] with C >= 1");
    const int32_t C = static_cast<int32_t>(grad_out.size(0));
    TORCH_CHECK(blockDim >= 1 && blockDim <= 32, "blockDim must be in [1, 32]");

    const auto planned = ascend_diffrast::mipmap::plan_level(H, W);
    TORCH_CHECK(planned.ok(), "MIPMAP_PLAN_INVALID: ", planned.message);
    const auto& plan = planned.plan;
    TORCH_CHECK(grad_out.size(1) == plan.out_h && grad_out.size(2) == plan.out_w,
                "grad_out shape must be [C, ", plan.out_h, ", ", plan.out_w, "] for input [", H, ", ", W, "]");

    auto d_input = torch::empty({C, H, W}, grad_out.options());
    const int64_t horiz_elems = static_cast<int64_t>(C) * static_cast<int64_t>(H) * static_cast<int64_t>(plan.out_w);
    auto workspace = torch::empty({horiz_elems}, grad_out.options());
    auto tables = get_mipmap_level_tables(plan, grad_out.options(), /*need_bwd=*/true);

    void* stream = current_npu_stream(grad_out);
    mipmap_level_backward_do(
        stream, blockDim, ptr_u8(grad_out), ptr_u8(workspace), ptr_u8(d_input),
        reinterpret_cast<uint8_t*>(tables.w_inv_out.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(tables.w_inv_num.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(tables.w_inv_count.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(tables.h_inv_out.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(tables.h_inv_num.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(tables.h_inv_count.data_ptr<int32_t>()),
        H, W, plan.out_h, plan.out_w, plan.width.den, plan.height.den, C);
    return d_input;
}

static torch::Tensor py_build_mipmap_pyramid(const torch::Tensor& tex, uint32_t blockDim) {
    check_npu_fp32(tex, "tex");
    TORCH_CHECK(tex.dim() == 3 && tex.size(0) >= 1, "tex must have shape [C, H, W] with C >= 1");
    const int32_t C = static_cast<int32_t>(tex.size(0));
    const int32_t H = static_cast<int32_t>(tex.size(1));
    const int32_t W = static_cast<int32_t>(tex.size(2));
    TORCH_CHECK(blockDim >= 1 && blockDim <= 32, "blockDim must be in [1, 32]");

    const auto planned = ascend_diffrast::trilinear_v05::build_plan(H, W, C, 1);
    TORCH_CHECK(planned.ok(), "TRILINEAR_V05_PLAN_INVALID: ", planned.message);
    const auto& tplan = planned.plan;

    // F4: every level slice is overwritten by level-0 copy or mipmap_level_do.
    auto pyramid = torch::empty({static_cast<int64_t>(tplan.pyramid_elements)}, tex.options());
    pyramid.narrow(0, 0, tplan.meta[0].elements).copy_(tex.reshape({-1}));

    std::vector<ascend_diffrast::mipmap::LevelPlan> lplans;
    lplans.reserve(static_cast<size_t>(std::max<int32_t>(0, tplan.levels - 1)));
    int64_t max_horiz = 0;
    for (int32_t l = 0; l + 1 < tplan.levels; ++l) {
        const auto& lm_in = tplan.meta[static_cast<size_t>(l)];
        const auto level_planned = ascend_diffrast::mipmap::plan_level(lm_in.h, lm_in.w);
        TORCH_CHECK(level_planned.ok(), "MIPMAP_PLAN_INVALID: ", level_planned.message);
        const int64_t h_elems = static_cast<int64_t>(C) * static_cast<int64_t>(lm_in.h) * static_cast<int64_t>(level_planned.plan.out_w);
        max_horiz = std::max<int64_t>(max_horiz, h_elems);
        lplans.push_back(level_planned.plan);
    }
    torch::Tensor workspace;
    if (max_horiz > 0) {
        workspace = torch::empty({max_horiz}, tex.options());
    }

    void* stream = current_npu_stream(tex);
    for (int32_t l = 0; l + 1 < tplan.levels; ++l) {
        const auto& lm_in = tplan.meta[static_cast<size_t>(l)];
        const auto& lm_out = tplan.meta[static_cast<size_t>(l + 1)];
        const auto& lplan = lplans[static_cast<size_t>(l)];

        auto in_slice = pyramid.narrow(0, lm_in.planar_offset, lm_in.elements);
        auto out_slice = pyramid.narrow(0, lm_out.planar_offset, lm_out.elements);
        auto tables = get_mipmap_level_tables(lplan, tex.options(), /*need_bwd=*/false);

        mipmap_level_do(
            stream, blockDim, ptr_u8(in_slice), ptr_u8(workspace), ptr_u8(out_slice),
            reinterpret_cast<uint8_t*>(tables.w_first.data_ptr<int32_t>()),
            reinterpret_cast<uint8_t*>(tables.w_num.data_ptr<int32_t>()),
            reinterpret_cast<uint8_t*>(tables.w_count.data_ptr<int32_t>()),
            reinterpret_cast<uint8_t*>(tables.h_first.data_ptr<int32_t>()),
            reinterpret_cast<uint8_t*>(tables.h_num.data_ptr<int32_t>()),
            reinterpret_cast<uint8_t*>(tables.h_count.data_ptr<int32_t>()),
            lm_in.h, lm_in.w, lplan.out_h, lplan.out_w, lplan.width.den, lplan.height.den, C);
    }
    return pyramid;
}

static torch::Tensor py_pullback_mipmap_pyramid(
    const torch::Tensor& d_levels,
    int32_t H,
    int32_t W,
    uint32_t blockDim,
    int32_t channels = 3) {
    check_npu_fp32(d_levels, "d_levels");
    TORCH_CHECK(channels >= 1, "channels must be >= 1");
    TORCH_CHECK(blockDim >= 1 && blockDim <= 32, "blockDim must be in [1, 32]");

    const auto planned = ascend_diffrast::trilinear_v05::build_plan(H, W, channels, 1);
    TORCH_CHECK(planned.ok(), "TRILINEAR_V05_PLAN_INVALID: ", planned.message);
    const auto& tplan = planned.plan;
    TORCH_CHECK(d_levels.dim() == 1 && d_levels.size(0) == tplan.pyramid_elements,
                "d_levels length must match packed pyramid size ", tplan.pyramid_elements);

    auto work = d_levels.clone();
    std::vector<ascend_diffrast::mipmap::LevelPlan> lplans;
    lplans.reserve(static_cast<size_t>(std::max<int32_t>(0, tplan.levels - 1)));
    int64_t max_horiz = 0;
    int64_t max_in_elems = 0;
    for (int32_t l = 0; l + 1 < tplan.levels; ++l) {
        const auto& lm_in = tplan.meta[static_cast<size_t>(l)];
        const auto level_planned = ascend_diffrast::mipmap::plan_level(lm_in.h, lm_in.w);
        TORCH_CHECK(level_planned.ok(), "MIPMAP_PLAN_INVALID: ", level_planned.message);
        const int64_t h_elems = static_cast<int64_t>(channels) * static_cast<int64_t>(lm_in.h) * static_cast<int64_t>(level_planned.plan.out_w);
        max_horiz = std::max<int64_t>(max_horiz, h_elems);
        max_in_elems = std::max<int64_t>(max_in_elems, static_cast<int64_t>(lm_in.elements));
        lplans.push_back(level_planned.plan);
    }
    torch::Tensor workspace;
    torch::Tensor d_in_buf;
    if (max_horiz > 0) {
        workspace = torch::empty({max_horiz}, d_levels.options());
        d_in_buf = torch::empty({max_in_elems}, d_levels.options());
    }

    for (int32_t l = tplan.levels - 2; l >= 0; --l) {
        const auto& lm_in = tplan.meta[static_cast<size_t>(l)];
        const auto& lm_out = tplan.meta[static_cast<size_t>(l + 1)];
        const auto& lplan = lplans[static_cast<size_t>(l)];

        auto grad_out_slice = work.narrow(0, lm_out.planar_offset, lm_out.elements);
        auto d_in_slice = d_in_buf.narrow(0, 0, lm_in.elements);
        auto tables = get_mipmap_level_tables(lplan, d_levels.options(), /*need_bwd=*/true);

        void* stream = current_npu_stream(d_levels);
        mipmap_level_backward_do(
            stream, blockDim, ptr_u8(grad_out_slice), ptr_u8(workspace), ptr_u8(d_in_slice),
            reinterpret_cast<uint8_t*>(tables.w_inv_out.data_ptr<int32_t>()),
            reinterpret_cast<uint8_t*>(tables.w_inv_num.data_ptr<int32_t>()),
            reinterpret_cast<uint8_t*>(tables.w_inv_count.data_ptr<int32_t>()),
            reinterpret_cast<uint8_t*>(tables.h_inv_out.data_ptr<int32_t>()),
            reinterpret_cast<uint8_t*>(tables.h_inv_num.data_ptr<int32_t>()),
            reinterpret_cast<uint8_t*>(tables.h_inv_count.data_ptr<int32_t>()),
            lm_in.h, lm_in.w, lplan.out_h, lplan.out_w, lplan.width.den, lplan.height.den, channels);

        work.narrow(0, lm_in.planar_offset, lm_in.elements).add_(d_in_slice);
    }
    return work.narrow(0, 0, tplan.meta[0].elements).reshape({channels, H, W}).contiguous();
}

static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> resolve_lod_on_npu(
    const std::optional<torch::Tensor>& lodOpt,
    const std::optional<torch::Tensor>& uvDaOpt,
    int32_t H,
    int32_t W,
    int64_t N) {
    TORCH_CHECK(lodOpt.has_value() != uvDaOpt.has_value(),
                "exactly one of lod or uv_da must be provided");
    if (lodOpt.has_value()) {
        const auto& lod = *lodOpt;
        check_npu_fp32(lod, "lod");
        TORCH_CHECK(lod.dim() == 1 && lod.size(0) == N, "lod must have shape [N]");
        torch::Tensor empty_t;
        return std::make_tuple(lod, empty_t, empty_t);
    }
    const auto& uv_da = *uvDaOpt;
    check_npu_fp32(uv_da, "uv_da");
    TORCH_CHECK(uv_da.dim() == 2 && uv_da.size(0) == 4 && uv_da.size(1) == N,
                "uv_da must have shape [4, N]");
    auto dudx = uv_da[0];
    auto dudy = uv_da[1];
    auto dvdx = uv_da[2];
    auto dvdy = uv_da[3];
    auto rx2 = (dudx * static_cast<float>(W)).square() + (dvdx * static_cast<float>(H)).square();
    auto ry2 = (dudy * static_cast<float>(W)).square() + (dvdy * static_cast<float>(H)).square();
    auto rho2 = torch::maximum(rx2, ry2);
    auto safe_rho2 = torch::where(rho2 > 0.0f, rho2, torch::ones_like(rho2));
    auto lod = torch::where(rho2 > 0.0f, 0.5f * torch::log2(safe_rho2), torch::zeros_like(rho2)).contiguous();
    return std::make_tuple(lod, rx2, ry2);
}

static torch::Tensor py_trilinear_forward(
    const torch::Tensor& pyramid,
    int32_t H,
    int32_t W,
    const torch::Tensor& uv,
    const torch::Tensor& triId,
    const std::optional<torch::Tensor>& lodOpt,
    const std::optional<torch::Tensor>& uvDaOpt,
    int32_t boundaryMode,
    uint32_t blockDim,
    const std::optional<torch::Tensor>& triangles) {
    if (triangles) {
        check_npu_fp32(*triangles, "triangles");
        TORCH_CHECK(triangles->device() == pyramid.device() && triangles->dim() == 3 &&
                    triangles->size(1) == 3 && triangles->size(2) == 2 &&
                    triangles->size(0) > 0 && triangles->size(0) <= INT32_MAX / 6,
                    "Expected packed triangle UVs [T,3,2] on the pyramid device");
    }
    check_npu_fp32(pyramid, "pyramid");
    check_npu_fp32(uv, "uv");
    TORCH_CHECK(triId.device().type() == c10::DeviceType::PrivateUse1 &&
                triId.is_contiguous() && triId.scalar_type() == torch::kInt32,
                "triId must be contiguous int32 on NPU");
    TORCH_CHECK(uv.dim() == 2 && uv.size(0) == 2, "uv must have shape [2, N]");
    const int64_t N = uv.size(1);
    TORCH_CHECK(triId.dim() == 1 && triId.size(0) == N, "triId must have shape [N]");
    TORCH_CHECK(boundaryMode == 0 || boundaryMode == 1, "boundaryMode must be 0 (wrap) or 1 (clamp)");
    TORCH_CHECK(blockDim >= 1 && blockDim <= 32, "blockDim must be in [1, 32]");

    const auto planned = ascend_diffrast::trilinear::plan(H, W, static_cast<uint64_t>(N));
    TORCH_CHECK(planned.ok(), "TRILINEAR_PLAN_INVALID: ", planned.message);
    const auto& tplan = planned.plan;
    TORCH_CHECK(pyramid.dim() == 1 && pyramid.size(0) == tplan.pyramid_elements,
                "pyramid length must match packed pyramid size ", tplan.pyramid_elements);

    TORCH_CHECK(uv.device() == pyramid.device() && triId.device() == pyramid.device() &&
                (!lodOpt || lodOpt->device() == pyramid.device()) &&
                (!uvDaOpt || uvDaOpt->device() == pyramid.device()), "Sampling device mismatch");
    auto lod_tuple = resolve_lod_on_npu(lodOpt, uvDaOpt, H, W, N);
    auto lod = std::get<0>(lod_tuple);

    auto out = torch::empty({3, N}, pyramid.options());
    if (N == 0) {
        return out;
    }

    auto meta_tables = get_trilinear_meta_tables(H, W, tplan, pyramid.options(), /*need_bwd=*/false);
    void* stream = current_npu_stream(pyramid);
    launch_trilinear_forward(
        stream, blockDim, ptr_u8(pyramid),
        reinterpret_cast<uint8_t*>(meta_tables.d_dims.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(meta_tables.d_offsets.data_ptr<int32_t>()),
        ptr_u8(uv), ptr_u8(lod), reinterpret_cast<uint8_t*>(triId.data_ptr<int32_t>()),
        ptr_u8(out), tplan.levels, static_cast<int32_t>(N), boundaryMode,
        triangles ? ptr_u8(*triangles) : ptr_u8(uv),
        triangles ? static_cast<int32_t>(triangles->size(0)) : 0);
    return out;
}

static torch::Tensor compute_d_uv_da(
    const torch::Tensor& uv_da,
    const torch::Tensor& rx2,
    const torch::Tensor& ry2,
    const torch::Tensor& lod,
    const torch::Tensor& d_lod_buf,
    int32_t H,
    int32_t W,
    int32_t levels) {
    constexpr float kInvLn2 = 1.4426950408889634f;
    auto rho2 = torch::maximum(rx2, ry2);
    auto active_da = (rho2 > 0.0f) & (lod >= 0.0f) & (lod < static_cast<float>(levels - 1));
    auto use_x = rx2 >= ry2;
    auto denom_x = torch::where(use_x & active_da, rx2, torch::ones_like(rx2));
    auto denom_y = torch::where((~use_x) & active_da, ry2, torch::ones_like(ry2));
    auto scale_x = torch::where(use_x & active_da, d_lod_buf * kInvLn2 / denom_x, torch::zeros_like(d_lod_buf));
    auto scale_y = torch::where((~use_x) & active_da, d_lod_buf * kInvLn2 / denom_y, torch::zeros_like(d_lod_buf));
    auto d_dudx = scale_x * (static_cast<float>(W) * static_cast<float>(W) * uv_da[0]);
    auto d_dvdx = scale_x * (static_cast<float>(H) * static_cast<float>(H) * uv_da[2]);
    auto d_dudy = scale_y * (static_cast<float>(W) * static_cast<float>(W) * uv_da[1]);
    auto d_dvdy = scale_y * (static_cast<float>(H) * static_cast<float>(H) * uv_da[3]);
    return torch::stack({d_dudx, d_dudy, d_dvdx, d_dvdy}, 0).contiguous();
}

static std::tuple<torch::Tensor, torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>>
py_trilinear_backward(
    const torch::Tensor& pyramid,
    int32_t H,
    int32_t W,
    const torch::Tensor& uv,
    const torch::Tensor& triId,
    const torch::Tensor& gradOut,
    const std::optional<torch::Tensor>& lodOpt,
    const std::optional<torch::Tensor>& uvDaOpt,
    int32_t boundaryMode,
    bool withLod,
    uint32_t blockDim) {
    check_npu_fp32(pyramid, "pyramid");
    check_npu_fp32(uv, "uv");
    check_npu_fp32(gradOut, "gradOut");
    TORCH_CHECK(gradOut.device() == pyramid.device(), "Gradient device mismatch");
    TORCH_CHECK(triId.device().type() == c10::DeviceType::PrivateUse1 &&
                triId.is_contiguous() && triId.scalar_type() == torch::kInt32,
                "triId must be contiguous int32 on NPU");
    TORCH_CHECK(uv.dim() == 2 && uv.size(0) == 2, "uv must have shape [2, N]");
    const int64_t N = uv.size(1);
    TORCH_CHECK(triId.dim() == 1 && triId.size(0) == N, "triId must have shape [N]");
    TORCH_CHECK(gradOut.dim() == 2 && gradOut.size(0) == 3 && gradOut.size(1) == N,
                "gradOut must have shape [3, N]");
    TORCH_CHECK(boundaryMode == 0 || boundaryMode == 1, "boundaryMode must be 0 (wrap) or 1 (clamp)");
    TORCH_CHECK(blockDim >= 1 && blockDim <= 32, "blockDim must be in [1, 32]");

    const auto planned = ascend_diffrast::trilinear::plan(H, W, static_cast<uint64_t>(N));
    TORCH_CHECK(planned.ok(), "TRILINEAR_PLAN_INVALID: ", planned.message);
    const auto& tplan = planned.plan;
    TORCH_CHECK(pyramid.dim() == 1 && pyramid.size(0) == tplan.pyramid_elements,
                "pyramid length must match packed pyramid size ", tplan.pyramid_elements);

    TORCH_CHECK(uv.device() == pyramid.device() && triId.device() == pyramid.device() &&
                (!lodOpt || lodOpt->device() == pyramid.device()) &&
                (!uvDaOpt || uvDaOpt->device() == pyramid.device()), "Sampling device mismatch");
    auto lod_tuple = resolve_lod_on_npu(lodOpt, uvDaOpt, H, W, N);
    auto lod = std::get<0>(lod_tuple);
    auto rx2 = std::get<1>(lod_tuple);
    auto ry2 = std::get<2>(lod_tuple);

    const bool need_lod_grad = withLod || uvDaOpt.has_value();
    auto d_levels = torch::zeros({static_cast<int64_t>(tplan.pyramid_elements)}, pyramid.options());
    // Every sample is written, including masked pixels. Keep packed padding zeroed.
    auto d_uv = torch::empty({2, N}, pyramid.options());
    std::optional<torch::Tensor> d_lod_ret = std::nullopt;
    std::optional<torch::Tensor> d_uv_da_ret = std::nullopt;
    if (N == 0) {
        if (withLod) d_lod_ret = torch::zeros({0}, pyramid.options());
        if (uvDaOpt.has_value()) d_uv_da_ret = torch::zeros({4, 0}, pyramid.options());
        return std::make_tuple(d_levels, d_uv, d_lod_ret, d_uv_da_ret);
    }

    auto d_lod_buf = need_lod_grad ? torch::empty({N}, pyramid.options()) : torch::empty({1}, pyramid.options());
    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(pyramid.device());

    auto p_tiles = torch::empty({N, 8}, i32_opts);
    auto counts = torch::empty({32, static_cast<int64_t>(tplan.tiles_stride)}, i32_opts);
    // The shared prefix kernel reads 32 rows, including inactive blocks.
    if (blockDim < 32) counts.narrow(0, blockDim, 32 - blockDim).zero_();
    auto write_off = torch::empty({32, static_cast<int64_t>(tplan.tiles_stride)}, i32_opts);
    auto tile_off = torch::empty({static_cast<int64_t>(tplan.total_tiles) + 8}, i32_opts);
    auto meta = torch::empty({8}, i32_opts);
    auto bin_pixels = torch::empty({static_cast<int64_t>(tplan.max_bin_entries)}, i32_opts);

    auto meta_tables = get_trilinear_meta_tables(H, W, tplan, pyramid.options(), /*need_bwd=*/true);

    void* stream = current_npu_stream(pyramid);
    trilinear_backward_do(
        stream, blockDim, ptr_u8(pyramid),
        reinterpret_cast<uint8_t*>(meta_tables.d_dims.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(meta_tables.d_offsets.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(meta_tables.d_ntx.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(meta_tables.d_tbase.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(meta_tables.d_tmeta.data_ptr<int32_t>()),
        ptr_u8(uv), ptr_u8(lod),
        reinterpret_cast<uint8_t*>(triId.data_ptr<int32_t>()),
        ptr_u8(gradOut),
        reinterpret_cast<uint8_t*>(p_tiles.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(counts.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(write_off.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(tile_off.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(meta.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(bin_pixels.data_ptr<int32_t>()),
        ptr_u8(d_levels), ptr_u8(d_uv), ptr_u8(d_lod_buf),
        tplan.levels, static_cast<int32_t>(N), tplan.total_tiles, tplan.tiles_stride,
        static_cast<uint32_t>(tplan.max_bin_entries), boundaryMode, need_lod_grad ? 1 : 0);

    if (withLod) {
        d_lod_ret = d_lod_buf;
    }
    if (uvDaOpt.has_value()) {
        d_uv_da_ret = compute_d_uv_da(*uvDaOpt, rx2, ry2, lod, d_lod_buf, H, W, tplan.levels);
    }
    return std::make_tuple(d_levels, d_uv, d_lod_ret, d_uv_da_ret);
}

static std::shared_ptr<TrilinearV04PlanCache> py_create_trilinear_v04_plan_cache(
    int32_t H,
    int32_t W,
    int64_t N,
    const torch::Device& dev,
    int32_t boundaryMode,
    uint64_t coarseBudgetBytes,
    bool frozenGeometry) {
    return create_trilinear_v04_plan_cache(
        H, W, N, dev, boundaryMode, coarseBudgetBytes, frozenGeometry);
}

static std::tuple<torch::Tensor, std::shared_ptr<TrilinearV04PlanCache>> py_trilinear_v04_forward(
    const torch::Tensor& pyramid,
    int32_t H,
    int32_t W,
    const torch::Tensor& uv,
    const torch::Tensor& triId,
    const std::optional<torch::Tensor>& lodOpt,
    const std::optional<torch::Tensor>& uvDaOpt,
    int32_t boundaryMode,
    uint32_t blockDim,
    std::shared_ptr<TrilinearV04PlanCache> cacheOpt,
    bool frozenGeometry,
    uint64_t coarseBudgetBytes,
    uint64_t captureLease) {
    check_npu_fp32(pyramid, "pyramid");
    check_npu_fp32(uv, "uv");
    TORCH_CHECK(triId.device().type() == c10::DeviceType::PrivateUse1 &&
                triId.is_contiguous() && triId.scalar_type() == torch::kInt32,
                "triId must be contiguous int32 on NPU");
    TORCH_CHECK(uv.dim() == 2 && uv.size(0) == 2, "uv must have shape [2, N]");
    const int64_t N = uv.size(1);
    TORCH_CHECK(triId.dim() == 1 && triId.size(0) == N, "triId must have shape [N]");
    TORCH_CHECK(boundaryMode == 0 || boundaryMode == 1, "boundaryMode must be 0 (wrap) or 1 (clamp)");
    TORCH_CHECK(blockDim >= 1 && blockDim <= 32, "blockDim must be in [1, 32]");

    std::shared_ptr<TrilinearV04PlanCache> cache = cacheOpt;
    if (!cache) {
        TORCH_CHECK(captureLease == 0,
                    "TRILINEAR_V04_PLAN_CACHE_REQUIRED_FOR_CAPTURE: pre-populate an explicit "
                    "plan_cache outside graph capture before capturing v0.4.0 ops");
        cache = create_trilinear_v04_plan_cache(
            H, W, N, pyramid.device(), boundaryMode, coarseBudgetBytes, frozenGeometry);
    } else {
        TORCH_CHECK(cache->matches(H, W, N, boundaryMode, coarseBudgetBytes, pyramid.device().index()),
                    "TRILINEAR_V04_PLAN_CACHE_MISMATCH: shape, boundary, budget, or device mismatch");
    }

    const auto& vplan = cache->plan;
    TORCH_CHECK(pyramid.dim() == 1 && pyramid.size(0) == vplan.pyramid_elements,
                "pyramid length must match packed pyramid size ", vplan.pyramid_elements);

    TORCH_CHECK(uv.device() == pyramid.device() && triId.device() == pyramid.device() &&
                (!lodOpt || lodOpt->device() == pyramid.device()) &&
                (!uvDaOpt || uvDaOpt->device() == pyramid.device()), "Sampling device mismatch");
    auto lod_tuple = resolve_lod_on_npu(lodOpt, uvDaOpt, H, W, N);
    auto lod = std::get<0>(lod_tuple);

    auto out = torch::empty({3, N}, pyramid.options());
    if (N == 0) {
        std::lock_guard<std::mutex> lock(cache->mu);
        cache->plan.temporal_plan.valid = true;
        return std::make_tuple(out, cache);
    }

    const auto geometry = make_geometry_key(uv, triId, lodOpt, uvDaOpt);
    void* stream = current_npu_stream(pyramid);
    std::lock_guard<std::mutex> lock(cache->mu);
    auto workspace = cache->workspace_for_locked(stream, captureLease);
    const bool use_frozen = frozenGeometry || cache->frozen_geometry;
    const bool run_postman = workspace->reuse_state.forward_needs_postman(use_frozen, geometry);
    if (run_postman && blockDim < 32 && vplan.total_fine_tiles > 0) {
        workspace->counts.narrow(0, blockDim, 32 - blockDim).zero_();
    }

    const auto& meta_tables = *workspace->meta_tables;
    trilinear_v04_forward_do(
        stream,
        blockDim,
        ptr_u8(pyramid),
        reinterpret_cast<uint8_t*>(meta_tables.d_dims.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(meta_tables.d_planar_offsets.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(meta_tables.d_coarse_offsets.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(meta_tables.d_ntx.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(meta_tables.d_fine_tile_base.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(meta_tables.d_tile_meta.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(meta_tables.d_task_meta.data_ptr<int32_t>()),
        ptr_u8(uv),
        ptr_u8(lod),
        reinterpret_cast<uint8_t*>(triId.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(workspace->p_tiles.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(workspace->counts.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(workspace->write_off.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(workspace->tile_off.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(workspace->meta.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(workspace->bin_entries.data_ptr<int32_t>()),
        ptr_u8(workspace->csr_u),
        ptr_u8(workspace->csr_v),
        ptr_u8(workspace->csr_lod),
        reinterpret_cast<uint8_t*>(workspace->pixel_to_csr.data_ptr<int32_t>()),
        ptr_u8(workspace->swizzled),
        ptr_u8(workspace->coarse_buf),
        ptr_u8(workspace->csr_fwd),
        ptr_u8(out),
        vplan.levels,
        vplan.coarse_start_level,
        vplan.coarse_elements,
        static_cast<int32_t>(N),
        vplan.total_fine_tiles,
        vplan.total_fine_tasks,
        vplan.tiles_stride,
        vplan.scatter_passes,
        static_cast<uint32_t>(vplan.max_fine_entries),
        boundaryMode,
        run_postman ? 1 : 0);

    bind_workspace_geometry(*workspace, geometry, uv, triId, lodOpt, uvDaOpt);
    cache->plan.temporal_plan.valid = true;
    return std::make_tuple(out, cache);
}

static std::tuple<torch::Tensor, torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>>
py_trilinear_v04_backward(
    const torch::Tensor& pyramid,
    int32_t H,
    int32_t W,
    const torch::Tensor& uv,
    const torch::Tensor& triId,
    const torch::Tensor& gradOut,
    const std::optional<torch::Tensor>& lodOpt,
    const std::optional<torch::Tensor>& uvDaOpt,
    int32_t boundaryMode,
    bool withLod,
    uint32_t blockDim,
    std::shared_ptr<TrilinearV04PlanCache> cacheOpt,
    uint64_t coarseBudgetBytes,
    bool usePregatherGo,
    uint64_t captureLease) {
    check_npu_fp32(pyramid, "pyramid");
    check_npu_fp32(uv, "uv");
    check_npu_fp32(gradOut, "gradOut");
    TORCH_CHECK(gradOut.device() == pyramid.device(), "Gradient device mismatch");
    TORCH_CHECK(triId.device().type() == c10::DeviceType::PrivateUse1 &&
                triId.is_contiguous() && triId.scalar_type() == torch::kInt32,
                "triId must be contiguous int32 on NPU");
    TORCH_CHECK(uv.dim() == 2 && uv.size(0) == 2, "uv must have shape [2, N]");
    const int64_t N = uv.size(1);
    TORCH_CHECK(triId.dim() == 1 && triId.size(0) == N, "triId must have shape [N]");
    TORCH_CHECK(gradOut.dim() == 2 && gradOut.size(0) == 3 && gradOut.size(1) == N,
                "gradOut must have shape [3, N]");
    TORCH_CHECK(boundaryMode == 0 || boundaryMode == 1, "boundaryMode must be 0 (wrap) or 1 (clamp)");
    TORCH_CHECK(blockDim >= 1 && blockDim <= 32, "blockDim must be in [1, 32]");

    std::shared_ptr<TrilinearV04PlanCache> cache = cacheOpt;
    if (!cache) {
        TORCH_CHECK(captureLease == 0,
                    "TRILINEAR_V04_PLAN_CACHE_REQUIRED_FOR_CAPTURE: pre-populate an explicit "
                    "plan_cache outside graph capture before capturing v0.4.0 ops");
        cache = create_trilinear_v04_plan_cache(
            H, W, N, pyramid.device(), boundaryMode, coarseBudgetBytes, false);
    } else {
        TORCH_CHECK(cache->matches(H, W, N, boundaryMode, coarseBudgetBytes, pyramid.device().index()),
                    "TRILINEAR_V04_PLAN_CACHE_MISMATCH: shape, boundary, budget, or device mismatch");
    }

    const auto& vplan = cache->plan;
    TORCH_CHECK(pyramid.dim() == 1 && pyramid.size(0) == vplan.pyramid_elements,
                "pyramid length must match packed pyramid size ", vplan.pyramid_elements);

    TORCH_CHECK(uv.device() == pyramid.device() && triId.device() == pyramid.device() &&
                (!lodOpt || lodOpt->device() == pyramid.device()) &&
                (!uvDaOpt || uvDaOpt->device() == pyramid.device()), "Sampling device mismatch");
    auto lod_tuple = resolve_lod_on_npu(lodOpt, uvDaOpt, H, W, N);
    auto lod = std::get<0>(lod_tuple);
    auto rx2 = std::get<1>(lod_tuple);
    auto ry2 = std::get<2>(lod_tuple);

    const bool need_lod_grad = withLod || uvDaOpt.has_value();
    auto d_levels = torch::zeros({static_cast<int64_t>(vplan.pyramid_elements)}, pyramid.options());
    auto d_uv = torch::empty({2, N}, pyramid.options());
    std::optional<torch::Tensor> d_lod_ret = std::nullopt;
    std::optional<torch::Tensor> d_uv_da_ret = std::nullopt;
    if (N == 0) {
        if (withLod) d_lod_ret = torch::zeros({0}, pyramid.options());
        if (uvDaOpt.has_value()) d_uv_da_ret = torch::zeros({4, 0}, pyramid.options());
        return std::make_tuple(d_levels, d_uv, d_lod_ret, d_uv_da_ret);
    }

    const auto geometry = make_geometry_key(uv, triId, lodOpt, uvDaOpt);
    void* stream = current_npu_stream(pyramid);
    std::lock_guard<std::mutex> lock(cache->mu);
    auto workspace = cache->workspace_for_locked(stream, captureLease);
    const bool run_postman = workspace->reuse_state.backward_needs_postman(geometry);
    auto d_lod_buf = need_lod_grad ? torch::empty({N}, pyramid.options()) : torch::empty({1}, pyramid.options());
    if (run_postman && blockDim < 32 && vplan.total_fine_tiles > 0) {
        workspace->counts.narrow(0, blockDim, 32 - blockDim).zero_();
    }

    const auto& meta_tables = *workspace->meta_tables;
    trilinear_v04_backward_do(
        stream,
        blockDim,
        ptr_u8(pyramid),
        reinterpret_cast<uint8_t*>(meta_tables.d_dims.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(meta_tables.d_planar_offsets.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(meta_tables.d_coarse_offsets.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(meta_tables.d_ntx.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(meta_tables.d_fine_tile_base.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(meta_tables.d_tile_meta.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(meta_tables.d_task_meta.data_ptr<int32_t>()),
        ptr_u8(uv),
        ptr_u8(lod),
        reinterpret_cast<uint8_t*>(triId.data_ptr<int32_t>()),
        ptr_u8(gradOut),
        reinterpret_cast<uint8_t*>(workspace->p_tiles.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(workspace->counts.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(workspace->write_off.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(workspace->tile_off.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(workspace->meta.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(workspace->bin_entries.data_ptr<int32_t>()),
        ptr_u8(workspace->csr_u),
        ptr_u8(workspace->csr_v),
        ptr_u8(workspace->csr_lod),
        ptr_u8(workspace->csr_go),
        reinterpret_cast<uint8_t*>(workspace->pixel_to_csr.data_ptr<int32_t>()),
        ptr_u8(workspace->swizzled),
        ptr_u8(workspace->coarse_buf),
        ptr_u8(workspace->csr_bwd),
        ptr_u8(workspace->d_interior),
        ptr_u8(workspace->halo_grad),
        ptr_u8(workspace->partial_coarse_grad),
        ptr_u8(d_levels),
        ptr_u8(d_uv),
        ptr_u8(d_lod_buf),
        vplan.levels,
        vplan.coarse_start_level,
        vplan.coarse_elements,
        static_cast<int32_t>(N),
        vplan.total_fine_tiles,
        vplan.total_fine_tasks,
        vplan.tiles_stride,
        vplan.scatter_passes,
        static_cast<uint32_t>(vplan.max_fine_entries),
        boundaryMode,
        need_lod_grad ? 1 : 0,
        run_postman ? 1 : 0,
        1,
        usePregatherGo ? 1 : 0);

    bind_workspace_geometry(*workspace, geometry, uv, triId, lodOpt, uvDaOpt);
    cache->plan.temporal_plan.valid = true;

    if (withLod) {
        d_lod_ret = d_lod_buf;
    }
    if (uvDaOpt.has_value()) {
        d_uv_da_ret = compute_d_uv_da(*uvDaOpt, rx2, ry2, lod, d_lod_buf, H, W, vplan.levels);
    }
    return std::make_tuple(d_levels, d_uv, d_lod_ret, d_uv_da_ret);
}

struct TrilinearV05Workspace {
    torch::Tensor d_dims;
    torch::Tensor d_planar_offsets;
    torch::Tensor d_coarse_offsets;
    torch::Tensor d_ntx;
    torch::Tensor d_fine_tile_base;
    torch::Tensor d_tile_meta;
    torch::Tensor d_task_meta;

    torch::Tensor swizzled;
    torch::Tensor coarse_buf;
    torch::Tensor p_tiles;
    torch::Tensor counts;
    torch::Tensor write_off;
    torch::Tensor tile_off;
    torch::Tensor prefix_meta;
    torch::Tensor bin_entries;
    torch::Tensor csr_u;
    torch::Tensor csr_v;
    torch::Tensor csr_lod;
    torch::Tensor pixel_to_csr;
    torch::Tensor slot_fwd_soa;
    torch::Tensor slot_bwd;
    torch::Tensor split_d_interior;
    torch::Tensor halo_grad;
    torch::Tensor partial_coarse_grad;
};

struct TrilinearV05PlanCache {
    int32_t H = 0;
    int32_t W = 0;
    int32_t channels = 3;
    int64_t N = 0;
    int32_t boundary = 0;
    int32_t storage_dtype = 0;
    uint64_t coarse_budget_bytes = ascend_diffrast::trilinear_v05::kDefaultCoarseBudgetBytes;
    torch::Device device = torch::Device(torch::kCPU);
    ascend_diffrast::trilinear_v05::Plan plan;
    TrilinearV05Workspace ws;
    bool valid = false;
    bool frozen_geometry = false;
    bool graph_owned = false;
    uint64_t graph_lease_token = 0;
    uint64_t last_stream_id = 0;
    bool has_last_stream = false;
    uint64_t plan_version = 1;

    bool is_valid() const { return valid; }
    void mark_valid() { valid = true; }
    bool get_frozen_geometry() const { return frozen_geometry; }
    void set_frozen_geometry(bool v) { frozen_geometry = v; }
    bool is_graph_owned() const { return graph_owned; }
    int32_t levels() const { return plan.levels; }
    int32_t coarse_start_level() const { return plan.coarse_start_level; }
    int32_t total_fine_tiles() const { return plan.total_fine_tiles; }
    int32_t num_binning_passes() const { return plan.num_binning_passes; }
    uint64_t total_workspace_bytes() const { return plan.total_workspace_bytes; }

    void invalidate() {
        TORCH_CHECK(!graph_owned, "TRILINEAR_V05_GRAPH_OWNED: cannot invalidate during NPUGraph ownership");
        valid = false;
        ++plan_version;
    }
    uint64_t prepare_graph_capture(uint64_t lease_token) {
        TORCH_CHECK(!graph_owned, "TRILINEAR_V05_GRAPH_OWNED: already claimed by another NPUGraph");
        graph_owned = true;
        graph_lease_token = lease_token;
        return lease_token;
    }
    void release_graph_lease(uint64_t lease_token) {
        TORCH_CHECK(graph_owned && graph_lease_token == lease_token,
                    "TRILINEAR_V05_GRAPH_LEASE_MISMATCH");
        graph_owned = false;
        graph_lease_token = 0;
        valid = false;
    }
};

static std::shared_ptr<TrilinearV05PlanCache> py_create_trilinear_v05_plan_cache(
    int32_t H,
    int32_t W,
    int32_t channels,
    int64_t N,
    const torch::Device& dev,
    int32_t boundaryMode,
    uint64_t coarseBudgetBytes,
    bool frozenGeometry,
    int32_t storageDtype = 0) {
    TORCH_CHECK(dev.type() == c10::DeviceType::PrivateUse1,
                "TRILINEAR_V05_NPU_UNAVAILABLE: PrivateUse1 NPU device required");
    ascend_diffrast::trilinear_v05::Limits lim;
    lim.coarse_budget_bytes = coarseBudgetBytes;
    lim.storage_dtype = storageDtype;
    const auto planned = ascend_diffrast::trilinear_v05::build_plan(
        H, W, channels, static_cast<uint64_t>(N), boundaryMode, lim);
    TORCH_CHECK(planned.ok(), "TRILINEAR_V05_PLAN_INVALID: ", planned.message);
    const auto& p = planned.plan;

    auto cache = std::make_shared<TrilinearV05PlanCache>();
    cache->H = H;
    cache->W = W;
    cache->channels = channels;
    cache->N = N;
    cache->boundary = boundaryMode;
    cache->storage_dtype = storageDtype;
    cache->coarse_budget_bytes = coarseBudgetBytes;
    cache->device = dev;
    cache->plan = p;
    cache->frozen_geometry = frozenGeometry;

    auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(dev);

    std::vector<int32_t> h_dims(p.levels * 2);
    std::vector<int32_t> h_poff(p.levels);
    std::vector<int32_t> h_coff(p.levels);
    std::vector<int32_t> h_ntx(p.levels);
    std::vector<int32_t> h_fbase(p.levels);
    for (int32_t l = 0; l < p.levels; ++l) {
        h_dims[l * 2 + 0] = p.meta[l].h;
        h_dims[l * 2 + 1] = p.meta[l].w;
        h_poff[l] = p.meta[l].planar_offset;
        h_coff[l] = p.meta[l].coarse_offset;
        h_ntx[l] = p.meta[l].ntx;
        h_fbase[l] = p.meta[l].fine_tile_base;
    }
    std::vector<int32_t> h_tmeta(std::max<int32_t>(1, p.total_fine_tiles) * 10, 0);
    for (int32_t t = 0; t < p.total_fine_tiles; ++t) {
        const auto& ft = p.fine_tiles[t];
        h_tmeta[t * 10 + 0] = ft.level;
        h_tmeta[t * 10 + 1] = ft.tx;
        h_tmeta[t * 10 + 2] = ft.ty;
        h_tmeta[t * 10 + 3] = ft.tw;
        h_tmeta[t * 10 + 4] = ft.th;
        h_tmeta[t * 10 + 5] = ft.left_tile;
        h_tmeta[t * 10 + 6] = ft.top_tile;
        h_tmeta[t * 10 + 7] = ft.topleft_tile;
        h_tmeta[t * 10 + 8] = ft.first_slot;
        h_tmeta[t * 10 + 9] = ft.split_count;
    }
    std::vector<int32_t> h_task(std::max<int32_t>(1, p.total_fine_tasks) * 4, 0);
    for (int32_t tk = 0; tk < p.total_fine_tasks; ++tk) {
        const auto& tm = p.fine_tasks[tk];
        h_task[tk * 4 + 0] = tm.tile_id;
        h_task[tk * 4 + 1] = tm.split_idx;
        h_task[tk * 4 + 2] = tm.split_count;
        h_task[tk * 4 + 3] = tm.slot_id;
    }

    auto upload_i32 = [&](const std::vector<int32_t>& v) {
        return torch::from_blob(const_cast<int32_t*>(v.data()), {static_cast<int64_t>(v.size())},
                                torch::kInt32).to(dev);
    };
    cache->ws.d_dims = upload_i32(h_dims);
    cache->ws.d_planar_offsets = upload_i32(h_poff);
    cache->ws.d_coarse_offsets = upload_i32(h_coff);
    cache->ws.d_ntx = upload_i32(h_ntx);
    cache->ws.d_fine_tile_base = upload_i32(h_fbase);
    cache->ws.d_tile_meta = upload_i32(h_tmeta);
    cache->ws.d_task_meta = upload_i32(h_task);

    auto swiz_dtype = torch::kFloat32;
    if (storageDtype == ascend_diffrast::trilinear_v05::kStorageBf16) {
        swiz_dtype = torch::kBFloat16;
    } else if (storageDtype == ascend_diffrast::trilinear_v05::kStorageFp16) {
        swiz_dtype = torch::kFloat16;
    }
    auto swiz_opts = torch::TensorOptions().dtype(swiz_dtype).device(dev);
    const int64_t max_ent = std::max<int64_t>(1, static_cast<int64_t>(p.max_fine_entries));
    cache->ws.swizzled = torch::empty({std::max<int64_t>(1, p.swizzled_elements)}, swiz_opts);
    cache->ws.coarse_buf = torch::empty({std::max<int64_t>(1, p.coarse_elements)}, f32_opts);
    cache->ws.p_tiles = torch::empty({N * 2}, i32_opts);
    cache->ws.counts = torch::empty({32, p.tiles_stride}, i32_opts);
    cache->ws.write_off = torch::empty({32, p.tiles_stride}, i32_opts);
    cache->ws.tile_off = torch::empty({std::max<int64_t>(1, p.total_fine_tiles) + 8}, i32_opts);
    cache->ws.prefix_meta = torch::empty({8}, i32_opts);
    cache->ws.bin_entries = torch::empty({max_ent}, i32_opts);
    cache->ws.csr_u = torch::empty({max_ent}, f32_opts);
    cache->ws.csr_v = torch::empty({max_ent}, f32_opts);
    cache->ws.csr_lod = torch::empty({max_ent}, f32_opts);
    cache->ws.pixel_to_csr = torch::empty({N * 2}, i32_opts);
    cache->ws.slot_fwd_soa = torch::empty({static_cast<int64_t>(channels) * max_ent}, f32_opts);
    cache->ws.slot_bwd = torch::empty({2 * max_ent}, f32_opts);
    cache->ws.split_d_interior = torch::empty(
        {std::max<int64_t>(1, p.total_fine_tasks) * static_cast<int64_t>(p.tile_elems)}, f32_opts);
    cache->ws.halo_grad = torch::empty({std::max<int64_t>(1, p.halo_grad_elements)}, f32_opts);
    cache->ws.partial_coarse_grad = torch::empty({32, std::max<int64_t>(1, p.coarse_elements)}, f32_opts);
    return cache;
}

static torch::Tensor py_trilinear_v05_forward(
    const torch::Tensor& pyramid,
    int32_t H,
    int32_t W,
    int32_t channels,
    const torch::Tensor& uv,
    const torch::Tensor& triId,
    const std::optional<torch::Tensor>& lodOpt,
    const std::optional<torch::Tensor>& uvDaOpt,
    int32_t boundaryMode,
    uint32_t blockDim,
    std::shared_ptr<TrilinearV05PlanCache> cache,
    bool frozenGeometry,
    uint64_t coarseBudgetBytes,
    uint64_t captureLease,
    int32_t storageDtype = 0) {
    check_npu_fp32(pyramid, "pyramid");
    check_npu_fp32(uv, "uv");
    TORCH_CHECK(triId.device().type() == c10::DeviceType::PrivateUse1 &&
                triId.scalar_type() == torch::kInt32 && triId.is_contiguous(),
                "tri_id must be a contiguous int32 NPU tensor");
    TORCH_CHECK(channels >= 1, "channels must be >= 1");
    TORCH_CHECK(uv.dim() == 2 && uv.size(0) == 2, "uv must have shape [2, N]");
    const int64_t N = uv.size(1);
    TORCH_CHECK(triId.dim() == 1 && triId.size(0) == N, "tri_id must have shape [N]");
    TORCH_CHECK(blockDim >= 1 && blockDim <= 32, "blockDim must be in [1, 32]");

    if (!cache) {
        cache = py_create_trilinear_v05_plan_cache(
            H, W, channels, N, pyramid.device(), boundaryMode, coarseBudgetBytes, frozenGeometry, storageDtype);
    } else {
        TORCH_CHECK(cache->H == H && cache->W == W && cache->channels == channels &&
                    cache->N == N && cache->boundary == boundaryMode &&
                    cache->storage_dtype == storageDtype,
                    "TrilinearV05PlanCache shape/channels/boundary/storage_dtype mismatch");
    }
    TORCH_CHECK(pyramid.size(0) == cache->plan.pyramid_elements,
                "pyramid length must match ", cache->plan.pyramid_elements);

    TORCH_CHECK(cache->device == pyramid.device() && cache->coarse_budget_bytes == coarseBudgetBytes &&
                uv.device() == pyramid.device() && triId.device() == pyramid.device() &&
                (!lodOpt || lodOpt->device() == pyramid.device()) &&
                (!uvDaOpt || uvDaOpt->device() == pyramid.device()) &&
                pyramid.dim() == 1 && pyramid.numel() == cache->plan.pyramid_elements,
                "v05 device, budget or pyramid mismatch");
    auto [lod, rx2, ry2] = resolve_lod_on_npu(lodOpt, uvDaOpt, H, W, N);
    auto tri_f = triId.to(torch::kFloat32);
    auto out = torch::empty({channels, N}, pyramid.options());
    void* stream = current_npu_stream(pyramid);
    const uint64_t stream_id = reinterpret_cast<uint64_t>(stream);
    const bool capturing = (captureLease != 0);
    // Raw caller-owned caches do not carry trusted UV/LOD version information.
    const bool run_postman = true;
    if (capturing) {
        TORCH_CHECK(cache->graph_owned && cache->graph_lease_token == captureLease,
                    "TRILINEAR_V05_GRAPH_OWNERSHIP: plan_cache not claimed for capture");
    }
    if (!capturing && cache->has_last_stream && cache->last_stream_id != stream_id) {
        TORCH_CHECK(false, "v05 plan cannot cross NPU streams");
    }

    if (blockDim < 32 && run_postman) {
        cache->ws.counts.narrow(0, blockDim, 32 - blockDim).zero_();
    }
    const auto& p = cache->plan;
    trilinear_v05_forward_do(
        stream, blockDim, ptr_u8(pyramid), ptr_any_u8(cache->ws.swizzled), ptr_u8(cache->ws.coarse_buf),
        ptr_i32_u8(cache->ws.d_dims), ptr_i32_u8(cache->ws.d_planar_offsets), ptr_i32_u8(cache->ws.d_coarse_offsets),
        ptr_i32_u8(cache->ws.d_ntx), ptr_i32_u8(cache->ws.d_fine_tile_base), ptr_i32_u8(cache->ws.d_tile_meta),
        ptr_i32_u8(cache->ws.d_task_meta), ptr_u8(uv), ptr_u8(lod), ptr_u8(tri_f),
        ptr_i32_u8(cache->ws.p_tiles), ptr_i32_u8(cache->ws.counts), ptr_i32_u8(cache->ws.write_off),
        ptr_i32_u8(cache->ws.tile_off), ptr_i32_u8(cache->ws.prefix_meta), ptr_i32_u8(cache->ws.bin_entries),
        ptr_u8(cache->ws.csr_u), ptr_u8(cache->ws.csr_v), ptr_u8(cache->ws.csr_lod),
        ptr_i32_u8(cache->ws.pixel_to_csr), ptr_u8(cache->ws.slot_fwd_soa), ptr_u8(out),
        channels, p.tile_elems, p.levels, p.coarse_start_level, p.coarse_elements,
        p.total_fine_tiles, p.total_fine_tasks, p.tiles_stride,
        static_cast<int32_t>(N), static_cast<int32_t>(p.max_fine_entries),
        boundaryMode, run_postman ? 1 : 0, cache->storage_dtype, p.fwd_vec_len);

    cache->mark_valid();
    cache->has_last_stream = true;
    cache->last_stream_id = stream_id;
    return out;
}

static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> py_trilinear_v05_backward(
    const torch::Tensor& pyramid,
    int32_t H,
    int32_t W,
    int32_t channels,
    const torch::Tensor& uv,
    const torch::Tensor& triId,
    const torch::Tensor& gradOut,
    const std::optional<torch::Tensor>& lodOpt,
    const std::optional<torch::Tensor>& uvDaOpt,
    int32_t boundaryMode,
    bool withLod,
    uint32_t blockDim,
    std::shared_ptr<TrilinearV05PlanCache> cache,
    uint64_t coarseBudgetBytes,
    uint64_t captureLease,
    bool needGradUv = true) {
    check_npu_fp32(pyramid, "pyramid");
    check_npu_fp32(uv, "uv");
    TORCH_CHECK(triId.device().type() == c10::DeviceType::PrivateUse1 &&
                triId.scalar_type() == torch::kInt32 && triId.is_contiguous(),
                "tri_id must be a contiguous int32 NPU tensor");
    check_npu_fp32(gradOut, "grad_out");
    TORCH_CHECK(channels >= 1, "channels must be >= 1");
    const int64_t N = uv.size(1);
    TORCH_CHECK(gradOut.dim() == 2 && gradOut.size(0) == channels && gradOut.size(1) == N,
                "grad_out must have shape [C, N]");
    TORCH_CHECK(cache != nullptr && cache->is_valid(),
                "TRILINEAR_V05_CACHE_INVALID: forward must populate cache before backward");

    TORCH_CHECK(cache->device == pyramid.device() && cache->coarse_budget_bytes == coarseBudgetBytes &&
                uv.device() == pyramid.device() && triId.device() == pyramid.device() &&
                (!lodOpt || lodOpt->device() == pyramid.device()) &&
                (!uvDaOpt || uvDaOpt->device() == pyramid.device()) &&
                pyramid.dim() == 1 && pyramid.numel() == cache->plan.pyramid_elements,
                "v05 device, budget or pyramid mismatch");
    TORCH_CHECK(uv.dim() == 2 && uv.size(0) == 2 && triId.dim() == 1 && triId.numel() == N &&
                gradOut.device() == pyramid.device() && blockDim >= 1 && blockDim <= 32 &&
                cache->H == H && cache->W == W && cache->N == N && cache->channels == channels &&
                cache->boundary == boundaryMode && cache->has_last_stream &&
                cache->last_stream_id == reinterpret_cast<uint64_t>(current_npu_stream(pyramid)),
                "v05 backward state, stream or shape mismatch");
    auto [lod, rx2, ry2] = resolve_lod_on_npu(lodOpt, uvDaOpt, H, W, N);
    auto tri_f = triId.to(torch::kFloat32);
    const auto& p = cache->plan;
    auto d_levels = torch::zeros({static_cast<int64_t>(p.pyramid_elements)}, pyramid.options());
    torch::Tensor d_uv;
    torch::Tensor d_lod_buf;
    if (needGradUv) {
        d_uv = torch::empty({2, N}, pyramid.options());
        d_lod_buf = torch::empty({N}, pyramid.options());
    }
    void* stream = current_npu_stream(pyramid);

    trilinear_v05_backward_do(
        stream, blockDim, ptr_any_u8(cache->ws.swizzled), ptr_u8(cache->ws.coarse_buf),
        ptr_i32_u8(cache->ws.d_dims), ptr_i32_u8(cache->ws.d_planar_offsets), ptr_i32_u8(cache->ws.d_coarse_offsets),
        ptr_i32_u8(cache->ws.d_tile_meta), ptr_i32_u8(cache->ws.d_task_meta),
        ptr_u8(uv), ptr_u8(lod), ptr_u8(tri_f),
        ptr_i32_u8(cache->ws.tile_off), ptr_i32_u8(cache->ws.bin_entries),
        ptr_u8(cache->ws.csr_u), ptr_u8(cache->ws.csr_v), ptr_u8(cache->ws.csr_lod),
        ptr_i32_u8(cache->ws.pixel_to_csr), ptr_u8(cache->ws.slot_fwd_soa), ptr_u8(cache->ws.slot_bwd),
        ptr_u8(gradOut), ptr_u8(cache->ws.split_d_interior), ptr_u8(cache->ws.halo_grad),
        ptr_u8(cache->ws.partial_coarse_grad), ptr_u8(d_levels),
        needGradUv ? ptr_u8(d_uv) : nullptr,
        needGradUv ? ptr_u8(d_lod_buf) : nullptr,
        channels, p.tile_elems, p.halo_strip_elems, p.levels, p.coarse_start_level, p.coarse_elements,
        p.total_fine_tiles, p.total_fine_tasks, static_cast<int32_t>(N),
        static_cast<int32_t>(p.max_fine_entries), boundaryMode,
        needGradUv ? 1 : 0, cache->storage_dtype);

    torch::Tensor d_lod_ret;
    torch::Tensor d_uv_da_ret;
    if (needGradUv) {
        if (withLod) d_lod_ret = d_lod_buf;
        if (uvDaOpt.has_value()) {
            d_uv_da_ret = compute_d_uv_da(*uvDaOpt, rx2, ry2, lod, d_lod_buf, H, W, p.levels);
        }
    }
    return std::make_tuple(d_levels, d_uv, d_lod_ret, d_uv_da_ret);
}

PYBIND11_MODULE(_ascend_diffrast_c, m) {
    m.doc() = "Zero-copy Ascend C SIMD differentiable rasterization kernels for Ascend 910C + torch_npu";
    m.def("rasterize_fwd", &py_rasterize_fwd, "Ascend C SIMD rasterize forward");
    m.def("rasterize_bwd", &py_rasterize_bwd, "Ascend C SIMD rasterize backward");
    m.def("interpolate_fwd", &py_interpolate_fwd, "Ascend C SIMD interpolate forward");
    m.def("interpolate_bwd", &py_interpolate_bwd, "Ascend C SIMD interpolate backward");
    m.def("antialias_fwd", &py_antialias_fwd, "Ascend C SIMD antialias forward");
    m.def("antialias_bwd", &py_antialias_bwd, "Ascend C SIMD antialias backward");
    m.def("antialias_sparse_delta_fwd", &py_antialias_sparse_delta_fwd,
          py::arg("img_soa"), py::arg("rast_soa"), py::arg("tri_params"),
          py::arg("h"), py::arg("w"), py::arg("block_dim") = 32, py::arg("max_edges_per_core") = 8192,
          "F3 In-place Delta SparseAA forward (zero full-frame copy)");
    m.def("antialias_sparse_delta_bwd", &py_antialias_sparse_delta_bwd,
          py::arg("d_out_soa_inplace"), py::arg("tri_params"),
          py::arg("active_edges"), py::arg("core_counts"), py::arg("delta_buf"),
          py::arg("h"), py::arg("w"), py::arg("block_dim") = 32,
          "F3 In-place Delta SparseAA backward (zero full-frame copy)");
    m.def("texture_fwd", &py_texture_fwd, "Ascend C SIMD bilinear texture forward");
    m.def("texture_bwd", &py_texture_bwd, "Ascend C SIMD bilinear texture backward");
    m.def("mipmap_level", &py_mipmap_level, py::arg("tex"), py::arg("block_dim") = 32,
          "Experimental area-weighted NPOT mipmap forward for one level (NPU only)");
    m.def("mipmap_level_backward", &py_mipmap_level_backward, py::arg("grad_out"), py::arg("h"),
          py::arg("w"), py::arg("block_dim") = 32,
          "Experimental adjoint of one area-weighted NPOT mipmap level (NPU only)");
    m.def("build_mipmap_pyramid", &py_build_mipmap_pyramid, py::arg("tex"), py::arg("block_dim") = 32,
          "Build packed 512B-aligned area-weighted NPOT mipmap pyramid on NPU");
    m.def("pullback_mipmap_pyramid", &py_pullback_mipmap_pyramid, py::arg("d_levels"),
          py::arg("h"), py::arg("w"), py::arg("block_dim") = 32, py::arg("channels") = 3,
          "Pull back packed pyramid gradients to the base texture on NPU");
    m.def("trilinear_forward", &py_trilinear_forward, py::arg("pyramid"), py::arg("h"), py::arg("w"),
          py::arg("uv"), py::arg("tri_id"), py::arg("lod") = py::none(), py::arg("uv_da") = py::none(),
          py::arg("boundary_mode") = 0, py::arg("block_dim") = 32,
          py::arg("triangles") = py::none(),
          "Trilinear forward sampling over a packed mipmap pyramid (NPU only)");
    m.def("trilinear_backward", &py_trilinear_backward, py::arg("pyramid"), py::arg("h"), py::arg("w"),
          py::arg("uv"), py::arg("tri_id"), py::arg("grad_out"), py::arg("lod") = py::none(),
          py::arg("uv_da") = py::none(), py::arg("boundary_mode") = 0, py::arg("with_lod") = true,
          py::arg("block_dim") = 32,
          "Experimental trilinear backward over a packed mipmap pyramid (zero GM atomics, NPU only)");

    py::class_<TrilinearV04PlanCache, std::shared_ptr<TrilinearV04PlanCache>>(m, "TrilinearV04PlanCache")
        .def_readonly("H", &TrilinearV04PlanCache::H)
        .def_readonly("W", &TrilinearV04PlanCache::W)
        .def_readonly("N", &TrilinearV04PlanCache::N)
        .def_readonly("boundary", &TrilinearV04PlanCache::boundary)
        .def_readonly("coarse_budget_bytes", &TrilinearV04PlanCache::coarse_budget_bytes)
        .def_property_readonly("valid", &TrilinearV04PlanCache::is_valid)
        .def_property("frozen_geometry", &TrilinearV04PlanCache::get_frozen_geometry,
                      &TrilinearV04PlanCache::set_frozen_geometry)
        .def_property_readonly("graph_owned", &TrilinearV04PlanCache::is_graph_owned)
        .def_readonly("plan_version", &TrilinearV04PlanCache::plan_version)
        .def_property_readonly("levels", &TrilinearV04PlanCache::levels)
        .def_property_readonly("coarse_start_level", &TrilinearV04PlanCache::coarse_start_level)
        .def_property_readonly("total_fine_tiles", &TrilinearV04PlanCache::total_fine_tiles)
        .def_property_readonly("total_fine_tasks", &TrilinearV04PlanCache::total_fine_tasks)
        .def_property_readonly("coarse_elements", &TrilinearV04PlanCache::coarse_elements)
        .def_property_readonly("total_workspace_bytes", &TrilinearV04PlanCache::total_workspace_bytes)
        .def("invalidate", &TrilinearV04PlanCache::invalidate,
             "Invalidate cached Postman CSR plans on every NPU stream")
        .def("prepare_graph_capture", &TrilinearV04PlanCache::prepare_graph_capture,
             "Acquire exclusive graph-capture ownership for this workspace")
        .def("release_graph_lease", &TrilinearV04PlanCache::release_graph_lease,
             "Release graph ownership after NPUGraph.reset");

    m.def("create_trilinear_v04_plan_cache", &py_create_trilinear_v04_plan_cache,
          py::arg("h"), py::arg("w"), py::arg("n"), py::arg("device"),
          py::arg("boundary_mode") = 0,
          py::arg("coarse_budget_bytes") = ascend_diffrast::trilinear_v04::kDefaultCoarseBudgetBytes,
          py::arg("frozen_geometry") = false,
          "Allocate static NPU plan cache for v0.4.0 trilinear sampling (NPUGraph compatible)");

    m.def("trilinear_v04_forward", &py_trilinear_v04_forward,
          py::arg("pyramid"), py::arg("h"), py::arg("w"), py::arg("uv"), py::arg("tri_id"),
          py::arg("lod") = py::none(), py::arg("uv_da") = py::none(),
          py::arg("boundary_mode") = 0, py::arg("block_dim") = 32,
          py::arg("plan_cache") = nullptr, py::arg("frozen_geometry") = false,
          py::arg("coarse_budget_bytes") = ascend_diffrast::trilinear_v04::kDefaultCoarseBudgetBytes,
          py::arg("capture_lease") = 0,
          "v0.4.0 Shared Postman + 33x33 Swizzled + Mode A/B trilinear forward (NPU only)");

    m.def("trilinear_v04_backward", &py_trilinear_v04_backward,
          py::arg("pyramid"), py::arg("h"), py::arg("w"), py::arg("uv"), py::arg("tri_id"),
          py::arg("grad_out"), py::arg("lod") = py::none(), py::arg("uv_da") = py::none(),
          py::arg("boundary_mode") = 0, py::arg("with_lod") = true, py::arg("block_dim") = 32,
          py::arg("plan_cache") = nullptr,
          py::arg("coarse_budget_bytes") = ascend_diffrast::trilinear_v04::kDefaultCoarseBudgetBytes,
          py::arg("use_pregather_go") = false,
          py::arg("capture_lease") = 0,
          "v0.4.0 atomic-free trilinear backward reusing Shared Postman CSR (NPU only)");

    py::class_<TrilinearV05PlanCache, std::shared_ptr<TrilinearV05PlanCache>>(m, "TrilinearV05PlanCache")
        .def_readonly("H", &TrilinearV05PlanCache::H)
        .def_readonly("W", &TrilinearV05PlanCache::W)
        .def_readonly("channels", &TrilinearV05PlanCache::channels)
        .def_readonly("N", &TrilinearV05PlanCache::N)
        .def_readonly("boundary", &TrilinearV05PlanCache::boundary)
        .def_readonly("coarse_budget_bytes", &TrilinearV05PlanCache::coarse_budget_bytes)
        .def_property_readonly("valid", &TrilinearV05PlanCache::is_valid)
        .def_property("frozen_geometry", &TrilinearV05PlanCache::get_frozen_geometry,
                      &TrilinearV05PlanCache::set_frozen_geometry)
        .def_property_readonly("graph_owned", &TrilinearV05PlanCache::is_graph_owned)
        .def_readonly("plan_version", &TrilinearV05PlanCache::plan_version)
        .def_property_readonly("levels", &TrilinearV05PlanCache::levels)
        .def_property_readonly("coarse_start_level", &TrilinearV05PlanCache::coarse_start_level)
        .def_property_readonly("total_fine_tiles", &TrilinearV05PlanCache::total_fine_tiles)
        .def_property_readonly("num_binning_passes", &TrilinearV05PlanCache::num_binning_passes)
        .def_property_readonly("total_workspace_bytes", &TrilinearV05PlanCache::total_workspace_bytes)
        .def("invalidate", &TrilinearV05PlanCache::invalidate)
        .def("prepare_graph_capture", &TrilinearV05PlanCache::prepare_graph_capture)
        .def("release_graph_lease", &TrilinearV05PlanCache::release_graph_lease);

    m.def("create_trilinear_v05_plan_cache", &py_create_trilinear_v05_plan_cache,
          py::arg("h"), py::arg("w"), py::arg("channels"), py::arg("n"), py::arg("device"),
          py::arg("boundary_mode") = 0,
          py::arg("coarse_budget_bytes") = ascend_diffrast::trilinear_v05::kDefaultCoarseBudgetBytes,
          py::arg("frozen_geometry") = false,
          py::arg("storage_dtype") = 0,
          "Allocate static NPU plan cache for v0.5.0 C-channel / multi-pass trilinear sampling");

    m.def("trilinear_v05_forward", &py_trilinear_v05_forward,
          py::arg("pyramid"), py::arg("h"), py::arg("w"), py::arg("channels"),
          py::arg("uv"), py::arg("tri_id"),
          py::arg("lod") = py::none(), py::arg("uv_da") = py::none(),
          py::arg("boundary_mode") = 0, py::arg("block_dim") = 32,
          py::arg("plan_cache") = nullptr, py::arg("frozen_geometry") = false,
          py::arg("coarse_budget_bytes") = ascend_diffrast::trilinear_v05::kDefaultCoarseBudgetBytes,
          py::arg("capture_lease") = 0,
          py::arg("storage_dtype") = 0,
          "v0.5.0 C-channel + multi-pass trilinear forward (NPU only)");

    m.def("trilinear_v05_backward", &py_trilinear_v05_backward,
          py::arg("pyramid"), py::arg("h"), py::arg("w"), py::arg("channels"),
          py::arg("uv"), py::arg("tri_id"), py::arg("grad_out"),
          py::arg("lod") = py::none(), py::arg("uv_da") = py::none(),
          py::arg("boundary_mode") = 0, py::arg("with_lod") = true, py::arg("block_dim") = 32,
          py::arg("plan_cache") = nullptr,
          py::arg("coarse_budget_bytes") = ascend_diffrast::trilinear_v05::kDefaultCoarseBudgetBytes,
          py::arg("capture_lease") = 0,
          py::arg("need_grad_uv") = true,
          "v0.5.0 C-channel + multi-pass atomic-free trilinear backward (NPU only)");

    py::class_<RenderWorkspace>(m, "RenderWorkspace")
        .def(py::init<uint32_t, uint32_t, uint32_t, uint32_t, torch::Device>(),
             py::arg("H"), py::arg("W"), py::arg("num_tris"), py::arg("block_dim"), py::arg("device"))
        .def(py::init<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, torch::Device>(),
             py::arg("B"), py::arg("H"), py::arg("W"), py::arg("num_tris"), py::arg("block_dim"), py::arg("device"))
        .def_readonly("generation", &RenderWorkspace::generation)
        .def_readonly("B", &RenderWorkspace::B)
        .def_readonly("H", &RenderWorkspace::H)
        .def_readonly("W", &RenderWorkspace::W)
        .def_readonly("num_tris", &RenderWorkspace::numTris)
        .def_readonly("block_dim", &RenderWorkspace::blockDim);

    m.def("fused_render_fwd", &fused_render_fwd,
          py::arg("ws"), py::arg("tri_params"), py::arg("tri_attr"), py::arg("enable_cull") = true,
          "Fused rasterize + interpolate + antialias forward using persistent RenderWorkspace");
    m.def("fused_render_bwd", &fused_render_bwd,
          py::arg("ws"), py::arg("grad_out_soa"), py::arg("tri_params"), py::arg("tri_attr"),
          "Fused antialias + interpolate + rasterize backward using persistent RenderWorkspace");
}
