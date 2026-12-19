// Host-side planning and CPU reference simulation for ascend-diffrast v0.5.0
// Step 1: dr.interpolate backward supporting numTris > 32 without GM atomics.
//
// Architecture:
//   * Fast path (numTris <= 32): preserves existing single-kernel UB buffer.
//   * Large-mesh path (numTris > 32): Triangle-Group CSR Reduction
//       - Partition triangles into groups of kTrisPerGroup = 32.
//       - Multi-pass group binning (<= 8192 groups/pass = 262,144 tris/pass)
//         over covered pixels (1 <= tri_id <= numTris), ignoring background
//         (tri_id <= 0) with 0 GM atomics.
//       - Each group loads its <= 32 triangles' vertex attributes into UB,
//         processes its CSR pixel slice in 256-pixel batches, writes d_u/d_v
//         directly (each pixel belongs to <= 1 group), accumulates d_attr in UB,
//         and writes group d_attr directly (each triangle belongs to 1 group).
#pragma once

#include "trilinear_v04_plan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace ascend_diffrast {
namespace interpolate_v05 {
namespace v04 = trilinear_v04;

constexpr int32_t kTrisPerGroup = 32;
constexpr int32_t kMaxGroupsPerBinningPass = 8192;  // 262,144 triangles per pass
constexpr int32_t kUbBatchPixels = 256;
constexpr uint64_t kSafeUbBytes = 229376;           // 224 KiB
constexpr uint64_t kKernelScratchUbBytes = 16384;   // 16 KiB

struct Limits {
    int32_t max_dim = 16384;
    int32_t max_tris = 10000000;
    int32_t max_attr_channels = 64;
    uint64_t ub_limit_bytes = kSafeUbBytes;
    uint64_t max_workspace_bytes = 2ull << 30;
};

struct Plan {
    int32_t h = 0;
    int32_t w = 0;
    int32_t num_tris = 0;
    int32_t attr_channels = 3;
    int32_t attr_stride_elems = 16;  // align_up(3 * attr_channels, 8)
    uint64_t total_pixels = 0;

    bool use_fast_path = true;       // true iff num_tris <= 32
    int32_t num_groups = 0;          // ceil(num_tris / 32)
    int32_t num_binning_passes = 0;  // ceil(num_groups / 8192)
    int32_t groups_stride = 0;       // align_up(num_groups, 8)

    uint64_t ub_per_core_bytes = 0;
    uint64_t workspace_bytes = 0;
};

struct Result {
    int status = 0;  // 0 ok, 1 invalid, 2 overflow / UB exceeded
    const char* message = "ok";
    Plan plan;
    bool ok() const { return status == 0; }
};

inline uint64_t estimate_ub_bytes(int32_t attr_channels, int32_t attr_stride_elems) {
    // tri_attr[32, stride] + d_attr[32, stride] + batch(u, v, d_u, d_v + C d_img) + scratch
    const uint64_t group_buf_bytes =
        2ull * static_cast<uint64_t>(kTrisPerGroup) * static_cast<uint64_t>(attr_stride_elems) * sizeof(float);
    const uint64_t batch_bytes =
        static_cast<uint64_t>(4 + attr_channels) * static_cast<uint64_t>(kUbBatchPixels) * sizeof(float);
    return group_buf_bytes + batch_bytes + kKernelScratchUbBytes;
}

inline Result build_plan(
    int32_t h,
    int32_t w,
    int32_t num_tris,
    int32_t attr_channels = 3,
    const Limits& limits = Limits()) {
    Result res;
    if (h < 1 || w < 1 || num_tris < 1 || attr_channels < 1) {
        res.status = 1;
        res.message = "INTERPOLATE_V05_INVALID_SHAPE";
        return res;
    }
    if (h > limits.max_dim || w > limits.max_dim ||
        num_tris > limits.max_tris || attr_channels > limits.max_attr_channels) {
        res.status = 2;
        res.message = "INTERPOLATE_V05_LIMIT_EXCEEDED";
        return res;
    }

    uint64_t total_px = 0;
    if (!v04::mul_u64(static_cast<uint64_t>(h), static_cast<uint64_t>(w), &total_px) ||
        total_px > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        res.status = 2;
        res.message = "INTERPOLATE_V05_PIXELS_OVERFLOW";
        return res;
    }

    const int32_t raw_attr_elems = 3 * attr_channels;
    const int32_t attr_stride =
        static_cast<int32_t>(v04::align_up_u64(static_cast<uint64_t>(std::max(16, raw_attr_elems)), 8u));
    const uint64_t ub_bytes = estimate_ub_bytes(attr_channels, attr_stride);
    if (ub_bytes > limits.ub_limit_bytes) {
        res.status = 2;
        res.message = "INTERPOLATE_V05_UB_BUDGET_EXCEEDED";
        return res;
    }

    Plan plan;
    plan.h = h;
    plan.w = w;
    plan.num_tris = num_tris;
    plan.attr_channels = attr_channels;
    plan.attr_stride_elems = attr_stride;
    plan.total_pixels = total_px;
    plan.ub_per_core_bytes = ub_bytes;

    if (num_tris <= kTrisPerGroup) {
        plan.use_fast_path = true;
        plan.num_groups = 1;
        plan.num_binning_passes = 0;
        plan.groups_stride = 8;
        plan.workspace_bytes =
            static_cast<uint64_t>(v04::kDefaultBlockDim) * static_cast<uint64_t>(num_tris) *
            static_cast<uint64_t>(attr_stride) * sizeof(float);
    } else {
        plan.use_fast_path = false;
        plan.num_groups = (num_tris + kTrisPerGroup - 1) / kTrisPerGroup;
        plan.num_binning_passes =
            (plan.num_groups + kMaxGroupsPerBinningPass - 1) / kMaxGroupsPerBinningPass;
        plan.groups_stride =
            static_cast<int32_t>(v04::align_up_u64(static_cast<uint64_t>(plan.num_groups), 8u));

        const uint64_t gs = static_cast<uint64_t>(plan.groups_stride);
        // Histogram + offsets + CSR pixel_id (<= total_px)
        const uint64_t csr_bytes = (32ull * gs + gs + total_px) * sizeof(uint32_t);
        if (csr_bytes > limits.max_workspace_bytes) {
            res.status = 2;
            res.message = "INTERPOLATE_V05_WORKSPACE_EXCEEDS_MAX";
            return res;
        }
        plan.workspace_bytes = csr_bytes;
    }

    res.plan = plan;
    return res;
}

// Host CPU simulation of Triangle-Group CSR backward (FP32) for numTris > 32.
// Inputs:
//   rast_u, rast_v, rast_tri_id: [N] (1-based tri_id; <= 0 or > num_tris = uncovered)
//   d_img: [C, N] SoA FP32
//   tri_attr: [num_tris, attr_stride] where slots [0..3*C-1] store (v0_c, v1_c, v2_c)
// Outputs:
//   d_u, d_v: [N] FP32
//   d_attr: [num_tris, attr_stride] FP32 (atomic-free group accumulation)
inline void simulate_bwd_v05_fp32(
    const Plan& plan,
    const std::vector<float>& rast_u,
    const std::vector<float>& rast_v,
    const std::vector<int32_t>& rast_tri_id,
    const std::vector<float>& d_img,
    const std::vector<float>& tri_attr,
    std::vector<float>* d_u_out,
    std::vector<float>* d_v_out,
    std::vector<float>* d_attr_out) {
    const size_t N = static_cast<size_t>(plan.total_pixels);
    const int32_t C = plan.attr_channels;
    const int32_t stride = plan.attr_stride_elems;

    d_u_out->assign(N, 0.0f);
    d_v_out->assign(N, 0.0f);
    d_attr_out->assign(static_cast<size_t>(plan.num_tris) * static_cast<size_t>(stride), 0.0f);

    // Phase 1: Multi-pass group CSR binning (counts + prefix sum + scatter)
    std::vector<int32_t> group_counts(static_cast<size_t>(plan.num_groups), 0);
    for (int32_t pass = 0; pass < plan.num_binning_passes; ++pass) {
        const int32_t g_start = pass * kMaxGroupsPerBinningPass;
        const int32_t g_end = std::min<int32_t>(plan.num_groups, g_start + kMaxGroupsPerBinningPass);
        for (size_t p = 0; p < N; ++p) {
            const int32_t tid = rast_tri_id[p];
            if (tid >= 1 && tid <= plan.num_tris) {
                const int32_t g = (tid - 1) / kTrisPerGroup;
                if (g >= g_start && g < g_end) {
                    group_counts[g] += 1;
                }
            }
        }
    }

    std::vector<int32_t> group_offsets(static_cast<size_t>(plan.num_groups) + 1, 0);
    for (int32_t g = 0; g < plan.num_groups; ++g) {
        group_offsets[g + 1] = group_offsets[g] + group_counts[g];
    }
    const int32_t total_covered = group_offsets[plan.num_groups];
    std::vector<int32_t> csr_pixels(static_cast<size_t>(total_covered), 0);
    std::vector<int32_t> cursor = group_offsets;

    for (size_t p = 0; p < N; ++p) {
        const int32_t tid = rast_tri_id[p];
        if (tid >= 1 && tid <= plan.num_tris) {
            const int32_t g = (tid - 1) / kTrisPerGroup;
            csr_pixels[cursor[g]++] = static_cast<int32_t>(p);
        }
    }

    // Phase 2: Per-group UB accumulation (0 GM atomics)
    for (int32_t g = 0; g < plan.num_groups; ++g) {
        const int32_t tri_base = g * kTrisPerGroup;
        const int32_t tri_end = std::min<int32_t>(plan.num_tris, tri_base + kTrisPerGroup);
        const int32_t local_tris = tri_end - tri_base;
        std::vector<float> local_d_attr(static_cast<size_t>(local_tris) * static_cast<size_t>(stride), 0.0f);

        for (int32_t idx = group_offsets[g]; idx < group_offsets[g + 1]; ++idx) {
            const size_t p = static_cast<size_t>(csr_pixels[idx]);
            const int32_t tid = rast_tri_id[p];
            const int32_t lt = (tid - 1) - tri_base;
            const float u = rast_u[p];
            const float v = rast_v[p];
            const float w = 1.0f - u - v;

            const size_t attr_base = static_cast<size_t>(tid - 1) * static_cast<size_t>(stride);
            const size_t l_base = static_cast<size_t>(lt) * static_cast<size_t>(stride);
            float du = 0.0f;
            float dv = 0.0f;
            for (int32_t c = 0; c < C; ++c) {
                const float g_out = d_img[static_cast<size_t>(c) * N + p];
                const float a0 = tri_attr[attr_base + static_cast<size_t>(c) * 3 + 0];
                const float a1 = tri_attr[attr_base + static_cast<size_t>(c) * 3 + 1];
                const float a2 = tri_attr[attr_base + static_cast<size_t>(c) * 3 + 2];
                du += g_out * (a0 - a2);
                dv += g_out * (a1 - a2);
                local_d_attr[l_base + static_cast<size_t>(c) * 3 + 0] += g_out * u;
                local_d_attr[l_base + static_cast<size_t>(c) * 3 + 1] += g_out * v;
                local_d_attr[l_base + static_cast<size_t>(c) * 3 + 2] += g_out * w;
            }
            (*d_u_out)[p] = du;
            (*d_v_out)[p] = dv;
        }

        for (int32_t lt = 0; lt < local_tris; ++lt) {
            const size_t dst = static_cast<size_t>(tri_base + lt) * static_cast<size_t>(stride);
            const size_t src = static_cast<size_t>(lt) * static_cast<size_t>(stride);
            for (int32_t k = 0; k < 3 * C; ++k) {
                (*d_attr_out)[dst + k] = local_d_attr[src + k];
            }
        }
    }
}

// Independent FP64 oracle for verification.
inline void oracle_bwd_fp64(
    int32_t total_pixels,
    int32_t num_tris,
    int32_t attr_channels,
    int32_t attr_stride,
    const std::vector<float>& rast_u,
    const std::vector<float>& rast_v,
    const std::vector<int32_t>& rast_tri_id,
    const std::vector<float>& d_img,
    const std::vector<float>& tri_attr,
    std::vector<double>* d_u_out,
    std::vector<double>* d_v_out,
    std::vector<double>* d_attr_out) {
    const size_t N = static_cast<size_t>(total_pixels);
    d_u_out->assign(N, 0.0);
    d_v_out->assign(N, 0.0);
    d_attr_out->assign(static_cast<size_t>(num_tris) * static_cast<size_t>(attr_stride), 0.0);

    for (size_t p = 0; p < N; ++p) {
        const int32_t tid = rast_tri_id[p];
        if (tid < 1 || tid > num_tris) continue;
        const double u = static_cast<double>(rast_u[p]);
        const double v = static_cast<double>(rast_v[p]);
        const double w = 1.0 - u - v;
        const size_t attr_base = static_cast<size_t>(tid - 1) * static_cast<size_t>(attr_stride);
        double du = 0.0;
        double dv = 0.0;
        for (int32_t c = 0; c < attr_channels; ++c) {
            const double g_out = static_cast<double>(d_img[static_cast<size_t>(c) * N + p]);
            const double a0 = static_cast<double>(tri_attr[attr_base + static_cast<size_t>(c) * 3 + 0]);
            const double a1 = static_cast<double>(tri_attr[attr_base + static_cast<size_t>(c) * 3 + 1]);
            const double a2 = static_cast<double>(tri_attr[attr_base + static_cast<size_t>(c) * 3 + 2]);
            du += g_out * (a0 - a2);
            dv += g_out * (a1 - a2);
            (*d_attr_out)[attr_base + static_cast<size_t>(c) * 3 + 0] += g_out * u;
            (*d_attr_out)[attr_base + static_cast<size_t>(c) * 3 + 1] += g_out * v;
            (*d_attr_out)[attr_base + static_cast<size_t>(c) * 3 + 2] += g_out * w;
        }
        (*d_u_out)[p] = du;
        (*d_v_out)[p] = dv;
    }
}

}  // namespace interpolate_v05
}  // namespace ascend_diffrast
