// Host-side planning for the V03 experimental area-weighted NPOT mipmap level.
//
// This file is deliberately free of CANN/ACL/torch dependencies: it is the
// single source of truth for level dimensions, exact integer area weights and
// buffer sizes. The Ascend C kernels consume the compact tables produced here;
// they never build dense weight matrices.
//
// Contract (research/V03-CPU-04.md, research/MIPMAP_NATIVE_SPEC.md):
//   * input is planar SoA [3, H, W] FP32
//   * next level is [3, ceil(H/2), ceil(W/2)]
//   * level l+1 texel j covers [j * n / m, (j + 1) * n / m) of level l
//   * weight of input texel i is the overlap length divided by n, so the
//     weights of every output texel sum exactly to one
//   * at most three non-zero taps per axis for m = ceil(n / 2)
//
// The weights are built as exact integers in units of 1/n before any FP32
// conversion. A kernel may divide the integer numerator by n, but it must not
// reconstruct the rational from a rounded float endpoint.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace ascend_diffrast {
namespace mipmap {

constexpr int32_t kMaxTaps = 3;
// The forward output interval is n/m in [1, 2) texels wide, so one input texel
// can intersect at most two output intervals. The inverse map therefore has at
// most two contributions per input texel (proved in V03-NATIVE-02).
constexpr int32_t kMaxInverseTaps = 2;
constexpr int32_t kChannels = 3;
constexpr uint32_t kDefaultBlockDim = 32;
constexpr int32_t kDefaultMaxDim = 16384;
constexpr uint64_t kDefaultMaxElements = 1ull << 28;              // 268,435,456 FP32 values (1 GiB)
constexpr uint64_t kDefaultMaxWorkspaceBytes = 1ull << 30;        // 1 GiB

enum class PlanStatus {
    Ok = 0,
    InvalidShape,
    InvalidOutput,
    TooManyTaps,
    ArithmeticOverflow,
    TooLarge,
};

inline const char* plan_status_text(PlanStatus status) {
    switch (status) {
        case PlanStatus::Ok: return "ok";
        case PlanStatus::InvalidShape: return "invalid input dimensions";
        case PlanStatus::InvalidOutput: return "invalid output dimensions";
        case PlanStatus::TooManyTaps: return "more than three area taps on one axis";
        case PlanStatus::ArithmeticOverflow: return "size arithmetic overflow";
        case PlanStatus::TooLarge: return "level exceeds a configured safe limit";
    }
    return "unknown plan status";
}

// One axis of a level transition. The kernel table is three parallel arrays:
//   first[out_size]          index of the first contributing input texel
//   num[out_size * 3]        exact integer weight numerators (unused slots = 0)
//   count[out_size]          number of used slots, 1..3
// Every weight is num / den; den == in_size.
struct AxisPlan {
    int32_t in_size = 0;
    int32_t out_size = 0;
    uint32_t den = 0;
    std::vector<int32_t> first;
    std::vector<uint32_t> num;
    std::vector<uint32_t> count;

    // Inverse (gather) map for the adjoint: for each input texel, the output
    // texels it contributes to and the same exact weight numerators. At most
    // two output texels per input texel.
    std::vector<int32_t> inv_out;
    std::vector<uint32_t> inv_num;
    std::vector<uint32_t> inv_count;

    uint64_t table_bytes() const {
        return static_cast<uint64_t>(first.size()) * sizeof(int32_t) +
               static_cast<uint64_t>(num.size()) * sizeof(uint32_t) +
               static_cast<uint64_t>(count.size()) * sizeof(uint32_t);
    }

    uint64_t inverse_table_bytes() const {
        return static_cast<uint64_t>(inv_out.size()) * sizeof(int32_t) +
               static_cast<uint64_t>(inv_num.size()) * sizeof(uint32_t) +
               static_cast<uint64_t>(inv_count.size()) * sizeof(uint32_t);
    }
};

struct LevelPlan {
    int32_t in_h = 0;
    int32_t in_w = 0;
    int32_t out_h = 0;
    int32_t out_w = 0;
    AxisPlan height;
    AxisPlan width;
    uint32_t block_dim = kDefaultBlockDim;

    // [3, in_h, out_w] FP32, the result of the horizontal pass.
    uint64_t horizontal_elems = 0;
    // [3, out_h, out_w] FP32, the operator output.
    uint64_t output_elems = 0;
    // Both tables are uploaded once per level and shared by the two passes.
    uint64_t table_bytes = 0;
    // Aligned workspace for the horizontal pass only; the output is separate.
    uint64_t workspace_bytes = 0;

    bool ok() const { return out_h > 0 && out_w > 0; }
};

struct PlanLimits {
    int32_t max_dim = kDefaultMaxDim;
    uint64_t max_elements = kDefaultMaxElements;
    uint64_t max_workspace_bytes = kDefaultMaxWorkspaceBytes;
};

struct PlanResult {
    PlanStatus status = PlanStatus::Ok;
    const char* message = "ok";
    LevelPlan plan;

    bool ok() const { return status == PlanStatus::Ok; }
};

inline uint64_t align_up_u64(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1u) / alignment * alignment;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

// Build one axis with exact integer area weights. The caller must use the
// mipmap transition size m = ceil(n / 2); this keeps the number of taps <= 3.
inline PlanStatus plan_axis_area(int32_t n, int32_t m, AxisPlan* out, const char** why) {
    if (out == nullptr) {
        if (why != nullptr) *why = "null axis plan";
        return PlanStatus::InvalidOutput;
    }
    if (n < 1 || m < 1 || m > n || static_cast<int64_t>(m) * 2 < static_cast<int64_t>(n)) {
        if (why != nullptr) *why = "axis must satisfy m = ceil(n / 2)";
        return PlanStatus::InvalidOutput;
    }

    out->in_size = n;
    out->out_size = m;
    out->den = static_cast<uint32_t>(n);
    out->first.assign(static_cast<size_t>(m), 0);
    out->num.assign(static_cast<size_t>(m) * kMaxTaps, 0u);
    out->count.assign(static_cast<size_t>(m), 0u);

    for (int32_t j = 0; j < m; ++j) {
        const int64_t a = static_cast<int64_t>(j) * n;       // output interval in units of 1/m
        const int64_t b = static_cast<int64_t>(j + 1) * n;
        int32_t i = static_cast<int32_t>(a / m);             // floor, a >= 0
        int32_t used = 0;
        for (; i < n && static_cast<int64_t>(i) * m < b; ++i) {
            const int64_t lo = a > static_cast<int64_t>(i) * m ? a : static_cast<int64_t>(i) * m;
            const int64_t hi = b < static_cast<int64_t>(i + 1) * m ? b : static_cast<int64_t>(i + 1) * m;
            if (hi <= lo) {
                continue;
            }
            if (used >= kMaxTaps) {
                if (why != nullptr) *why = "area interval touches more than three input texels";
                return PlanStatus::TooManyTaps;
            }
            if (used == 0) {
                out->first[static_cast<size_t>(j)] = i;
            }
            out->num[static_cast<size_t>(j) * kMaxTaps + used] = static_cast<uint32_t>(hi - lo);
            ++used;
        }
        if (used < 1 || used > kMaxTaps) {
            if (why != nullptr) *why = "area interval produced an invalid tap count";
            return PlanStatus::TooManyTaps;
        }
        out->count[static_cast<size_t>(j)] = static_cast<uint32_t>(used);

        // The exact integer construction must sum to the denominator.
        uint64_t sum = 0;
        for (int32_t k = 0; k < used; ++k) {
            sum += out->num[static_cast<size_t>(j) * kMaxTaps + k];
        }
        if (sum != out->den) {
            if (why != nullptr) *why = "area weights do not sum to one";
            return PlanStatus::ArithmeticOverflow;
        }
    }

    // Exact transpose of the forward tap table, built without a dense matrix.
    // Each forward non-zero appears exactly once in the inverse table.
    out->inv_out.assign(static_cast<size_t>(n) * kMaxInverseTaps, 0);
    out->inv_num.assign(static_cast<size_t>(n) * kMaxInverseTaps, 0u);
    out->inv_count.assign(static_cast<size_t>(n), 0u);
    for (int32_t j = 0; j < m; ++j) {
        const int32_t first = out->first[static_cast<size_t>(j)];
        const uint32_t taps = out->count[static_cast<size_t>(j)];
        for (uint32_t k = 0; k < taps; ++k) {
            const int32_t i = first + static_cast<int32_t>(k);
            const uint32_t slot = out->inv_count[static_cast<size_t>(i)];
            if (slot >= static_cast<uint32_t>(kMaxInverseTaps)) {
                if (why != nullptr) *why = "one input texel contributes to more than two outputs";
                return PlanStatus::TooManyTaps;
            }
            out->inv_out[static_cast<size_t>(i) * kMaxInverseTaps + slot] = j;
            out->inv_num[static_cast<size_t>(i) * kMaxInverseTaps + slot] =
                out->num[static_cast<size_t>(j) * kMaxTaps + k];
            out->inv_count[static_cast<size_t>(i)] = slot + 1u;
        }
    }
    for (int32_t i = 0; i < n; ++i) {
        if (out->inv_count[static_cast<size_t>(i)] < 1u) {
            if (why != nullptr) *why = "input texel has no output contribution";
            return PlanStatus::ArithmeticOverflow;
        }
    }
    return PlanStatus::Ok;
}

inline PlanResult plan_level(int32_t h, int32_t w, const PlanLimits& limits = PlanLimits{}) {
    PlanResult result;
    if (h < 1 || w < 1) {
        result.status = PlanStatus::InvalidShape;
        result.message = plan_status_text(result.status);
        return result;
    }
    if (h > limits.max_dim || w > limits.max_dim) {
        result.status = PlanStatus::TooLarge;
        result.message = plan_status_text(result.status);
        return result;
    }

    const int32_t oh = (h + 1) / 2;
    const int32_t ow = (w + 1) / 2;
    if (oh < 1 || ow < 1) {
        result.status = PlanStatus::InvalidOutput;
        result.message = plan_status_text(result.status);
        return result;
    }

    const char* why = nullptr;
    PlanStatus hs = plan_axis_area(h, oh, &result.plan.height, &why);
    if (hs != PlanStatus::Ok) {
        result.status = hs;
        result.message = why != nullptr ? why : plan_status_text(hs);
        return result;
    }
    PlanStatus ws = plan_axis_area(w, ow, &result.plan.width, &why);
    if (ws != PlanStatus::Ok) {
        result.status = ws;
        result.message = why != nullptr ? why : plan_status_text(ws);
        return result;
    }

    result.plan.in_h = h;
    result.plan.in_w = w;
    result.plan.out_h = oh;
    result.plan.out_w = ow;
    result.plan.block_dim = kDefaultBlockDim;

    uint64_t horizontal = 0;
    uint64_t output = 0;
    if (!checked_mul_u64(static_cast<uint64_t>(kChannels) * static_cast<uint64_t>(h),
                         static_cast<uint64_t>(ow), &horizontal) ||
        !checked_mul_u64(static_cast<uint64_t>(kChannels) * static_cast<uint64_t>(oh),
                         static_cast<uint64_t>(ow), &output)) {
        result.status = PlanStatus::ArithmeticOverflow;
        result.message = plan_status_text(result.status);
        return result;
    }
    result.plan.horizontal_elems = horizontal;
    result.plan.output_elems = output;
    result.plan.table_bytes = result.plan.height.table_bytes() + result.plan.width.table_bytes() +
                              result.plan.height.inverse_table_bytes() + result.plan.width.inverse_table_bytes();

    if (horizontal > limits.max_elements || output > limits.max_elements) {
        result.status = PlanStatus::TooLarge;
        result.message = plan_status_text(result.status);
        return result;
    }

    uint64_t workspace_bytes = 0;
    if (!checked_mul_u64(horizontal, sizeof(float), &workspace_bytes)) {
        result.status = PlanStatus::ArithmeticOverflow;
        result.message = plan_status_text(result.status);
        return result;
    }
    workspace_bytes = align_up_u64(workspace_bytes, 64u);
    if (workspace_bytes > limits.max_workspace_bytes) {
        result.status = PlanStatus::TooLarge;
        result.message = plan_status_text(result.status);
        return result;
    }
    result.plan.workspace_bytes = workspace_bytes;
    result.status = PlanStatus::Ok;
    result.message = "ok";
    return result;
}

// Level sizes from [h, w] down to [1, 1]. Used by the pyramid benchmark and by
// tests; it is not a second filtering implementation.
inline std::vector<std::pair<int32_t, int32_t>> level_sizes(int32_t h, int32_t w, int32_t max_levels = 0) {
    std::vector<std::pair<int32_t, int32_t>> sizes;
    if (h < 1 || w < 1) {
        return sizes;
    }
    sizes.emplace_back(h, w);
    while (sizes.back().first != 1 || sizes.back().second != 1) {
        if (max_levels > 0 && static_cast<int32_t>(sizes.size()) >= max_levels) {
            break;
        }
        const int32_t nh = (sizes.back().first + 1) / 2;
        const int32_t nw = (sizes.back().second + 1) / 2;
        sizes.emplace_back(nh, nw);
    }
    return sizes;
}

}  // namespace mipmap
}  // namespace ascend_diffrast
