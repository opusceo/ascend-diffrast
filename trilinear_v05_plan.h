// Host-side planning for ascend-diffrast v0.5.0:
//   1. General C-channel SoA textures and feature maps ([C, H, W], C >= 1)
//      with dynamic 512B/32B alignment and fail-closed UB budget checks.
//   2. Multi-pass chunked binning removing the v0.4.0 kMaxBinnedTiles = 8192
//      ceiling for large atlases (e.g., 4096x4608), preserving 100% static
//      NPUGraph shapes, 0 GM atomics, and guarded int32/uint32 indexing.
//   3. Full backward compatibility with v0.4.0 (C == 3, <= 8192 tiles).
#pragma once

#include "trilinear_v04_plan.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace ascend_diffrast {
namespace trilinear_v05 {
namespace v04 = trilinear_v04;

constexpr int32_t kTileInterior = v04::kTileInterior;       // 32
constexpr int32_t kTileHalo = v04::kTileHalo;               // 33
constexpr int32_t kTileHaloElems = v04::kTileHaloElems;     // 1089
constexpr int32_t kTileChanStride = v04::kTileChanStride;   // 1096 (32B aligned)
constexpr int32_t kHaloStripPerChan = v04::kHaloStripPerChan; // 72 (32B aligned)

constexpr int32_t kMaxTilesPerBinningPass = v04::kMaxBinnedTiles; // 8192
constexpr int32_t kMaxFineTilesPerScatterPass = v04::kMaxFineTilesPerPass; // 1024
constexpr int32_t kMaxSplitPerTile = v04::kMaxSplitPerTile; // 8

constexpr uint64_t kAiCoreUbBytes = 262144;                 // 256 KiB hardware UB
constexpr uint64_t kSafeUbBytes = 229376;                   // 224 KiB (32 KiB safety reserve)
constexpr uint64_t kKernelScratchUbBytes = 16384;           // 16 KiB scalar/vector scratch
constexpr int32_t kUbBatchPixels = 256;

constexpr uint64_t kDefaultCoarseBudgetBytes = v04::kDefaultCoarseBudgetBytes; // 80 KiB
constexpr uint64_t kDefaultMaxWorkspaceBytes = 4ull << 30;  // 4 GiB for large atlases

constexpr int32_t kStorageFp32 = 0;
constexpr int32_t kStorageBf16 = 1;
constexpr int32_t kStorageFp16 = 2;

inline uint64_t storage_elem_bytes(int32_t storage_dtype) {
    return (storage_dtype == kStorageBf16 || storage_dtype == kStorageFp16) ? 2ull : 4ull;
}

inline int32_t tile_total_elems(int32_t channels, int32_t storage_dtype = kStorageFp32) {
    // 512B DMA aligned per [C, 33, 33] swizzled tile: 128 elems for FP32, 256 elems for BF16/FP16.
    const uint64_t align_elems = (storage_elem_bytes(storage_dtype) == 2ull) ? 256u : 128u;
    return static_cast<int32_t>(v04::align_up_u64(
        static_cast<uint64_t>(channels) * static_cast<uint64_t>(kTileChanStride), align_elems));
}

inline int32_t halo_strip_total_elems(int32_t channels) {
    // 32B aligned per slot: C * 72 FP32.
    return channels * kHaloStripPerChan;
}

inline int32_t choose_fwd_vec_len(int32_t channels, int32_t storage_dtype = kStorageFp32, uint64_t ub_limit_bytes = kSafeUbBytes) {
    const uint64_t fp32_tile_bytes = static_cast<uint64_t>(tile_total_elems(channels, storage_dtype)) * sizeof(float);
    const uint64_t raw_tile_bytes = (storage_elem_bytes(storage_dtype) == 2ull) ? (fp32_tile_bytes / 2ull) : 0ull;
    const uint64_t fixed = fp32_tile_bytes + raw_tile_bytes + kKernelScratchUbBytes;
    const uint64_t per_px = static_cast<uint64_t>(11 + channels) * sizeof(float);
    if (fixed + 256ull * per_px <= ub_limit_bytes && channels <= 8) {
        return 256;
    }
    return 64;
}

inline uint64_t estimate_fwd_fine_ub_bytes(
    int32_t channels,
    int32_t storage_dtype = kStorageFp32,
    int32_t vec_len = -1) {
    if (vec_len <= 0) {
        vec_len = choose_fwd_vec_len(channels, storage_dtype);
    }
    const uint64_t tile_bytes = static_cast<uint64_t>(tile_total_elems(channels, storage_dtype)) * sizeof(float);
    const uint64_t raw_tile_bytes = (storage_elem_bytes(storage_dtype) == 2ull) ? (tile_bytes / 2ull) : 0ull;
    // Batch buffers: u, v, lod + 4 byte offsets + 4 bilinear weights + C output channels
    const uint64_t batch_bytes =
        static_cast<uint64_t>(11 + channels) * static_cast<uint64_t>(vec_len) * sizeof(float);
    return tile_bytes + raw_tile_bytes + batch_bytes + kKernelScratchUbBytes;
}

inline uint64_t estimate_bwd_fine_ub_bytes(
    int32_t channels,
    bool need_grad_uv = true,
    int32_t storage_dtype = kStorageFp32) {
    const uint64_t tile_bytes = static_cast<uint64_t>(tile_total_elems(channels, storage_dtype)) * sizeof(float);
    const uint64_t halo_bytes = static_cast<uint64_t>(halo_strip_total_elems(channels)) * sizeof(float);
    if (!need_grad_uv) {
        // Grad-only fast-path: 0 forward texture in UB, precomputed (idx00, w00..w11) + C grad_out.
        const uint64_t batch_bytes =
            static_cast<uint64_t>(6 + channels) * static_cast<uint64_t>(kUbBatchPixels) * sizeof(float);
        return tile_bytes + halo_bytes + batch_bytes + kKernelScratchUbBytes;
    }
    // Full path: double tile (tex_ub + dtex_ub; 16-bit Cast reuses dtex_ub before zeroing), halo, precomputed idx/w + uv grads.
    const uint64_t batch_bytes =
        static_cast<uint64_t>(12 + channels) * static_cast<uint64_t>(kUbBatchPixels) * sizeof(float);
    return 2ull * tile_bytes + halo_bytes + batch_bytes + kKernelScratchUbBytes;
}

inline uint64_t estimate_bwd_coarse_ub_bytes(
    int32_t channels,
    uint64_t coarse_budget_bytes,
    bool need_grad_uv = true) {
    if (!need_grad_uv) {
        const uint64_t batch_bytes =
            static_cast<uint64_t>(1 + channels) * static_cast<uint64_t>(kUbBatchPixels) * sizeof(float);
        return coarse_budget_bytes + batch_bytes + kKernelScratchUbBytes;
    }
    const uint64_t batch_bytes =
        static_cast<uint64_t>(6 + channels) * static_cast<uint64_t>(kUbBatchPixels) * sizeof(float);
    return 2ull * coarse_budget_bytes + batch_bytes + kKernelScratchUbBytes;
}

struct Limits {
    int32_t max_dim = v04::kDefaultMaxDim;
    int32_t max_tiles_per_binning_pass = kMaxTilesPerBinningPass;
    uint64_t coarse_budget_bytes = kDefaultCoarseBudgetBytes;
    uint64_t ub_limit_bytes = kSafeUbBytes;
    uint64_t max_elements = 1ull << 30;
    uint64_t max_workspace_bytes = kDefaultMaxWorkspaceBytes;
    int32_t storage_dtype = kStorageFp32;
    bool need_grad_uv = true;
};

struct LevelMeta {
    int32_t h = 0;
    int32_t w = 0;
    int32_t channels = 0;
    int32_t planar_offset = 0;
    int32_t plane = 0;
    int32_t elements = 0;
    int32_t ntx = 0;
    int32_t nty = 0;
    int32_t fine_tile_base = 0;
    int32_t swizzled_offset = 0;
    int32_t coarse_offset = 0;
    int32_t is_coarse = 0;
    int32_t split_count = 1;
};

struct BinningPassDesc {
    int32_t pass_idx = 0;
    int32_t tile_start = 0;
    int32_t tile_count = 0;          // <= max_tiles_per_binning_pass (8192)
    int32_t scatter_subpasses = 0;   // ceil(tile_count / 1024)
    uint64_t pass_histogram_bytes = 0;
};

struct UbBudgetReport {
    uint64_t ub_limit_bytes = kSafeUbBytes;
    uint64_t fwd_fine_ub_bytes = 0;
    uint64_t bwd_fine_ub_bytes = 0;
    uint64_t bwd_coarse_ub_bytes = 0;
    uint64_t bwd_fine_no_uv_ub_bytes = 0;
    uint64_t bwd_coarse_no_uv_ub_bytes = 0;
    uint64_t tile_swizzled_bytes = 0;
    uint64_t halo_strip_bytes = 0;
    int32_t fwd_vec_len = 256;
    int32_t storage_dtype = kStorageFp32;
    bool need_grad_uv = true;
    bool fits = false;
};

struct Plan {
    int32_t h = 0;
    int32_t w = 0;
    int32_t channels = 3;
    int32_t levels = 0;
    int32_t boundary = v04::kWrap;
    int32_t storage_dtype = kStorageFp32;
    int32_t fwd_vec_len = 256;
    int32_t coarse_start_level = 0;
    int32_t tile_elems = 0;
    int32_t halo_strip_elems = 0;
    int32_t pyramid_elements = 0;
    int32_t swizzled_elements = 0;
    int32_t halo_grad_elements = 0;
    int32_t coarse_elements = 0;
    int32_t total_fine_tiles = 0;
    int32_t total_fine_tasks = 0;
    int32_t tiles_stride = 0;
    int32_t num_binning_passes = 0;
    uint64_t pyramid_bytes = 0;
    uint64_t max_fine_entries = 0;
    uint64_t total_workspace_bytes = 0;

    UbBudgetReport ub_report;
    std::vector<LevelMeta> meta;
    std::vector<v04::FineTileMeta> fine_tiles;
    std::vector<v04::FineTaskMeta> fine_tasks;
    std::vector<BinningPassDesc> binning_passes;
};

struct Result {
    int status = 0;  // 0 ok, 1 invalid, 2 too large / UB overflow / workspace overflow
    const char* message = "ok";
    Plan plan;
    bool ok() const { return status == 0; }
};

inline int32_t compute_coarse_start_level(
    const std::vector<std::pair<int32_t, int32_t>>& sizes,
    int32_t channels,
    uint64_t coarse_budget_bytes) {
    const int32_t levels = static_cast<int32_t>(sizes.size());
    if (coarse_budget_bytes == 0 || levels == 0) {
        return levels;
    }
    uint64_t used_elems = 0;
    int32_t start = levels;
    for (int32_t lv = levels - 1; lv >= 0; --lv) {
        const uint64_t plane =
            static_cast<uint64_t>(sizes[lv].first) * static_cast<uint64_t>(sizes[lv].second);
        uint64_t lv_elems = 0;
        if (!v04::mul_u64(static_cast<uint64_t>(channels), plane, &lv_elems)) break;
        const uint64_t aligned = v04::align_up_u64(lv_elems, v04::kCoarseLevelAlignBytes / sizeof(float));
        uint64_t next_elems = 0;
        if (!v04::add_u64(used_elems, aligned, &next_elems)) break;
        uint64_t next_bytes = 0;
        if (!v04::mul_u64(next_elems, sizeof(float), &next_bytes)) break;
        if (next_bytes > coarse_budget_bytes) {
            break;
        }
        used_elems = next_elems;
        start = lv;
    }
    return start;
}

inline Result build_plan(
    int32_t h,
    int32_t w,
    int32_t channels,
    uint64_t sample_count,
    int32_t boundary = v04::kWrap,
    const Limits& limits = Limits()) {
    Result res;
    if (h < 1 || w < 1 || channels < 1 || sample_count == 0) {
        res.status = 1;
        res.message = "TRILINEAR_V05_INVALID_SHAPE";
        return res;
    }
    if (h > limits.max_dim || w > limits.max_dim) {
        res.status = 2;
        res.message = "TRILINEAR_V05_DIM_EXCEEDS_MAX";
        return res;
    }
    if (boundary != v04::kWrap && boundary != v04::kClamp) {
        res.status = 1;
        res.message = "TRILINEAR_V05_INVALID_BOUNDARY";
        return res;
    }
    if (sample_count > 0x7FFFFFFFull) {
        // Bit 31 of packed CSR entry encodes (l0 vs l1).
        res.status = 2;
        res.message = "TRILINEAR_V05_SAMPLE_COUNT_EXCEEDS_31BIT";
        return res;
    }
    if (limits.max_tiles_per_binning_pass < 1 ||
        limits.max_tiles_per_binning_pass > kMaxTilesPerBinningPass) {
        res.status = 1;
        res.message = "TRILINEAR_V05_INVALID_BINNING_PASS_LIMIT";
        return res;
    }

    if (limits.storage_dtype != kStorageFp32 &&
        limits.storage_dtype != kStorageBf16 &&
        limits.storage_dtype != kStorageFp16) {
        res.status = 1;
        res.message = "TRILINEAR_V05_INVALID_STORAGE_DTYPE";
        return res;
    }

    // Check UB budgets before allocating or planning.
    const int32_t vec_len = choose_fwd_vec_len(channels, limits.storage_dtype, limits.ub_limit_bytes);
    UbBudgetReport ub;
    ub.ub_limit_bytes = limits.ub_limit_bytes;
    ub.fwd_vec_len = vec_len;
    ub.storage_dtype = limits.storage_dtype;
    ub.need_grad_uv = limits.need_grad_uv;
    ub.tile_swizzled_bytes =
        static_cast<uint64_t>(tile_total_elems(channels, limits.storage_dtype)) *
        storage_elem_bytes(limits.storage_dtype);
    ub.halo_strip_bytes = static_cast<uint64_t>(halo_strip_total_elems(channels)) * sizeof(float);
    ub.fwd_fine_ub_bytes = estimate_fwd_fine_ub_bytes(channels, limits.storage_dtype, vec_len);
    ub.bwd_fine_ub_bytes = estimate_bwd_fine_ub_bytes(channels, limits.need_grad_uv, limits.storage_dtype);
    ub.bwd_coarse_ub_bytes = estimate_bwd_coarse_ub_bytes(channels, limits.coarse_budget_bytes, limits.need_grad_uv);
    ub.bwd_fine_no_uv_ub_bytes = estimate_bwd_fine_ub_bytes(channels, false, limits.storage_dtype);
    ub.bwd_coarse_no_uv_ub_bytes = estimate_bwd_coarse_ub_bytes(channels, limits.coarse_budget_bytes, false);
    ub.fits = (ub.fwd_fine_ub_bytes <= ub.ub_limit_bytes) &&
              (ub.bwd_fine_ub_bytes <= ub.ub_limit_bytes) &&
              (ub.bwd_coarse_ub_bytes <= ub.ub_limit_bytes);
    res.plan.ub_report = ub;
    if (!ub.fits) {
        res.status = 2;
        res.message = "TRILINEAR_V05_UB_BUDGET_EXCEEDED";
        return res;
    }

    const auto sizes = v04::level_sizes(h, w);
    const int32_t levels = static_cast<int32_t>(sizes.size());
    const int32_t coarse_start = compute_coarse_start_level(sizes, channels, limits.coarse_budget_bytes);

    Plan plan;
    plan.h = h;
    plan.w = w;
    plan.channels = channels;
    plan.levels = levels;
    plan.boundary = boundary;
    plan.storage_dtype = limits.storage_dtype;
    plan.fwd_vec_len = vec_len;
    plan.coarse_start_level = coarse_start;
    plan.tile_elems = tile_total_elems(channels, limits.storage_dtype);
    plan.halo_strip_elems = halo_strip_total_elems(channels);
    plan.ub_report = ub;
    plan.meta.resize(levels);

    uint64_t planar_off = 0;
    uint64_t swizzled_off = 0;
    uint64_t coarse_off = 0;
    int32_t fine_tile_cursor = 0;
    int32_t slot_cursor = 0;
    const uint64_t i32_max = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());

    for (int32_t lv = 0; lv < levels; ++lv) {
        const int32_t lh = sizes[lv].first;
        const int32_t lw = sizes[lv].second;
        uint64_t plane = 0;
        uint64_t elems = 0;
        if (!v04::mul_u64(static_cast<uint64_t>(lh), static_cast<uint64_t>(lw), &plane) ||
            !v04::mul_u64(static_cast<uint64_t>(channels), plane, &elems)) {
            res.status = 2;
            res.message = "TRILINEAR_V05_ELEMENT_OVERFLOW";
            return res;
        }
        const uint64_t aligned_planar = v04::align_up_u64(elems, v04::kAlignmentBytes / sizeof(float));
        if (planar_off > i32_max || elems > i32_max) {
            res.status = 2;
            res.message = "TRILINEAR_V05_INT32_OFFSET_OVERFLOW";
            return res;
        }

        LevelMeta& m = plan.meta[lv];
        m.h = lh;
        m.w = lw;
        m.channels = channels;
        m.planar_offset = static_cast<int32_t>(planar_off);
        m.plane = static_cast<int32_t>(plane);
        m.elements = static_cast<int32_t>(elems);
        m.ntx = (lw + kTileInterior - 1) / kTileInterior;
        m.nty = (lh + kTileInterior - 1) / kTileInterior;

        if (!v04::add_u64(planar_off, aligned_planar, &planar_off)) {
            res.status = 2;
            res.message = "TRILINEAR_V05_PYRAMID_OVERFLOW";
            return res;
        }

        if (lv < coarse_start) {
            m.is_coarse = 0;
            m.coarse_offset = -1;
            m.fine_tile_base = fine_tile_cursor;
            if (swizzled_off > i32_max) {
                res.status = 2;
                res.message = "TRILINEAR_V05_SWIZZLED_OFFSET_OVERFLOW";
                return res;
            }
            m.swizzled_offset = static_cast<int32_t>(swizzled_off);

            const int32_t lv_tiles = m.ntx * m.nty;
            int32_t lv_splits = 1;
            if (lv_tiles > 0 && lv_tiles < static_cast<int32_t>(v04::kDefaultBlockDim)) {
                lv_splits = static_cast<int32_t>(v04::kDefaultBlockDim) / lv_tiles;
                if (lv_splits > kMaxSplitPerTile) lv_splits = kMaxSplitPerTile;
                if (lv_splits < 1) lv_splits = 1;
            }
            m.split_count = lv_splits;

            for (int32_t ty = 0; ty < m.nty; ++ty) {
                for (int32_t tx = 0; tx < m.ntx; ++tx) {
                    const int32_t tile_id = fine_tile_cursor++;
                    v04::FineTileMeta ft;
                    ft.level = lv;
                    ft.tx = tx;
                    ft.ty = ty;
                    ft.tw = std::min<int32_t>(kTileInterior, lw - tx * kTileInterior);
                    ft.th = std::min<int32_t>(kTileInterior, lh - ty * kTileInterior);

                    if (tx > 0) ft.left_tile = m.fine_tile_base + ty * m.ntx + (tx - 1);
                    else if (boundary == v04::kWrap && m.ntx > 1) ft.left_tile = m.fine_tile_base + ty * m.ntx + (m.ntx - 1);

                    if (ty > 0) ft.top_tile = m.fine_tile_base + (ty - 1) * m.ntx + tx;
                    else if (boundary == v04::kWrap && m.nty > 1) ft.top_tile = m.fine_tile_base + (m.nty - 1) * m.ntx + tx;

                    if (ft.left_tile >= 0 && ft.top_tile >= 0) {
                        const int32_t lx = (tx > 0) ? (tx - 1) : (m.ntx - 1);
                        const int32_t ty_top = (ty > 0) ? (ty - 1) : (m.nty - 1);
                        ft.topleft_tile = m.fine_tile_base + ty_top * m.ntx + lx;
                    }
                    ft.first_slot = slot_cursor;
                    ft.split_count = lv_splits;
                    plan.fine_tiles.push_back(ft);

                    for (int32_t sp = 0; sp < lv_splits; ++sp) {
                        v04::FineTaskMeta task;
                        task.tile_id = tile_id;
                        task.split_idx = sp;
                        task.split_count = lv_splits;
                        task.slot_id = slot_cursor++;
                        plan.fine_tasks.push_back(task);
                    }
                }
            }
            uint64_t lv_swiz_elems = 0;
            if (!v04::mul_u64(static_cast<uint64_t>(lv_tiles),
                              static_cast<uint64_t>(plan.tile_elems),
                              &lv_swiz_elems) ||
                !v04::add_u64(swizzled_off, lv_swiz_elems, &swizzled_off)) {
                res.status = 2;
                res.message = "TRILINEAR_V05_SWIZZLED_OVERFLOW";
                return res;
            }
        } else {
            m.is_coarse = 1;
            m.fine_tile_base = -1;
            m.swizzled_offset = -1;
            m.coarse_offset = static_cast<int32_t>(coarse_off);
            const uint64_t aligned_coarse =
                v04::align_up_u64(elems, v04::kCoarseLevelAlignBytes / sizeof(float));
            if (!v04::add_u64(coarse_off, aligned_coarse, &coarse_off)) {
                res.status = 2;
                res.message = "TRILINEAR_V05_COARSE_OVERFLOW";
                return res;
            }
        }
    }

    if (planar_off > limits.max_elements || swizzled_off > limits.max_elements) {
        res.status = 2;
        res.message = "TRILINEAR_V05_ELEMENTS_EXCEED_MAX";
        return res;
    }
    if (planar_off > i32_max || swizzled_off > i32_max || coarse_off > i32_max) {
        res.status = 2;
        res.message = "TRILINEAR_V05_INT32_BUFFER_OVERFLOW";
        return res;
    }

    plan.pyramid_elements = static_cast<int32_t>(planar_off);
    plan.pyramid_bytes = planar_off * sizeof(float);
    plan.swizzled_elements = static_cast<int32_t>(swizzled_off);
    plan.coarse_elements = static_cast<int32_t>(coarse_off);
    plan.total_fine_tiles = fine_tile_cursor;
    plan.total_fine_tasks = slot_cursor;
    plan.tiles_stride = static_cast<int32_t>(v04::align_up_u64(
        static_cast<uint64_t>(std::max<int32_t>(1, fine_tile_cursor)), 8u));

    uint64_t halo_elems_u64 = 0;
    if (!v04::mul_u64(static_cast<uint64_t>(std::max<int32_t>(1, slot_cursor)),
                      static_cast<uint64_t>(plan.halo_strip_elems),
                      &halo_elems_u64) ||
        halo_elems_u64 > i32_max) {
        res.status = 2;
        res.message = "TRILINEAR_V05_HALO_OVERFLOW";
        return res;
    }
    plan.halo_grad_elements = static_cast<int32_t>(halo_elems_u64);

    // Multi-pass chunked binning (removes kMaxBinnedTiles = 8192 ceiling).
    const int32_t max_pass_tiles = limits.max_tiles_per_binning_pass;
    if (plan.total_fine_tiles > 0) {
        plan.num_binning_passes = (plan.total_fine_tiles + max_pass_tiles - 1) / max_pass_tiles;
        for (int32_t p = 0; p < plan.num_binning_passes; ++p) {
            BinningPassDesc bp;
            bp.pass_idx = p;
            bp.tile_start = p * max_pass_tiles;
            bp.tile_count = std::min<int32_t>(max_pass_tiles, plan.total_fine_tiles - bp.tile_start);
            bp.scatter_subpasses =
                (bp.tile_count + kMaxFineTilesPerScatterPass - 1) / kMaxFineTilesPerScatterPass;
            bp.pass_histogram_bytes = static_cast<uint64_t>(bp.tile_count) * sizeof(uint32_t);
            plan.binning_passes.push_back(bp);
        }
    }

    uint64_t max_entries = 0;
    if (!v04::mul_u64(sample_count, 2ull, &max_entries) || max_entries > i32_max) {
        res.status = 2;
        res.message = "TRILINEAR_V05_ENTRIES_OVERFLOW";
        return res;
    }
    plan.max_fine_entries = max_entries;

    // Workspace byte accounting (CSR + payload + swizzled + halo + split d_interior + coarse).
    const uint64_t ts = static_cast<uint64_t>(plan.tiles_stride);
    const uint64_t postman_bytes =
        (32ull * ts + ts + max_entries) * sizeof(uint32_t) +
        (sample_count * 4ull * sizeof(int32_t)) +
        (sample_count * sizeof(float));
    const uint64_t csr_payload_bytes = max_entries * 3ull * sizeof(float);
    const uint64_t swizzled_bytes = swizzled_off * storage_elem_bytes(limits.storage_dtype);
    const uint64_t halo_bytes = halo_elems_u64 * sizeof(float);
    const uint64_t split_d_interior_bytes =
        static_cast<uint64_t>(std::max<int32_t>(1, slot_cursor)) *
        static_cast<uint64_t>(plan.tile_elems) * sizeof(float);
    const uint64_t partial_coarse_bytes =
        static_cast<uint64_t>(v04::kDefaultBlockDim) *
        static_cast<uint64_t>(std::max<int32_t>(1, plan.coarse_elements)) * sizeof(float);
    const uint64_t slot_fwd_bytes =
        v04::align_up_u64(max_entries * static_cast<uint64_t>(channels) * sizeof(float), 512u);

    uint64_t total_ws = 0;
    const uint64_t parts[] = {
        postman_bytes, csr_payload_bytes, swizzled_bytes, halo_bytes,
        split_d_interior_bytes, partial_coarse_bytes, slot_fwd_bytes};
    for (uint64_t part : parts) {
        if (!v04::add_u64(total_ws, part, &total_ws)) {
            res.status = 2;
            res.message = "TRILINEAR_V05_WORKSPACE_OVERFLOW";
            return res;
        }
    }
    if (total_ws > limits.max_workspace_bytes) {
        res.status = 2;
        res.message = "TRILINEAR_V05_WORKSPACE_EXCEEDS_MAX";
        return res;
    }
    plan.total_workspace_bytes = total_ws;
    res.plan = std::move(plan);
    return res;
}

}  // namespace trilinear_v05
}  // namespace ascend_diffrast
