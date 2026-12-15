// Host-side planning for ascend-diffrast v0.4.0 trilinear mipmap sampling.
//
// Three-pillar architecture + CSR payload packing & split-tile extensions:
//   Pillar 1 (Shared Postman): Single tile-centric CSR sorting of covered pixels
//     into 32x32 fine anchor tiles (max 2 entries/pixel) shared between Forward
//     and Backward, packing (u, v, lod) in CSR order via 32B WC bursts, plus
//     UB-resident Mode B for coarse levels (<= 80 KB total by default).
//   Pillar 2 (Tile-Swizzled 33x33 Layout): Prepacked [tile_id, 3, 33, 33] fine
//     tiles with 1-texel right/bottom/corner halo and 512B tile stride for single
//     contiguous DataCopy into UB, plus split-tile parallelism for fine levels
//     with < 32 tiles and deterministic atomic-free Halo Fold.
//   Pillar 3 (Temporal Plan Reuse): Explicit TemporalPlanDescriptor handle for
//     RenderWorkspace with 100% static buffer shapes for NPUGraph capture.
//
// Contract (compatible with v0.3.0 research/MIPMAP_NATIVE_SPEC.md):
//   * base texture is planar SoA [3, H, W] FP32
//   * level sizes are ceil(H/2), ceil(W/2) down to 1x1
//   * planar pyramid levels are aligned to 512 bytes (128 FP32 elements)
//   * uv is [2, N] FP32; lod is explicit [N] or derived from uv_da [4, N]
//   * coverage is tri_id > 0
//   * boundary enum: WRAP = 0, CLAMP = 1
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace ascend_diffrast {
namespace trilinear_v04 {

constexpr int32_t kChannels = 3;
constexpr int32_t kTileInterior = 32;
constexpr int32_t kTileHalo = 33;                      // 32 + 1 right/bottom/corner halo
constexpr int32_t kTileHaloElems = kTileHalo * kTileHalo;  // 1089 FP32 per channel
constexpr int32_t kTileChanStride = 1096;              // align_up(1089, 8) -> 32B aligned
constexpr int32_t kTileTotalElems = 3328;              // align_up(3 * 1096, 128) -> 13,312 B (512B aligned)

constexpr int32_t kHaloRightElems = 32;
constexpr int32_t kHaloBottomElems = 32;
constexpr int32_t kHaloCornerElems = 1;
constexpr int32_t kHaloStripPerChan = 72;                // align_up(32 + 32 + 1, 8) -> 32B aligned
constexpr int32_t kHaloStripTotalElems = kChannels * kHaloStripPerChan;  // 216 FP32 = 864 B/slot

constexpr uint64_t kDefaultCoarseBudgetBytes = 81920;  // 80 KB UB resident budget (includes 64x64 on 512x512)
constexpr int32_t kMaxFineTilesPerPass = 1024;         // 4x32B WC scatter burst -> 143 KB UB max
constexpr int32_t kMaxSplitPerTile = 8;
constexpr int32_t kMaxBinnedTiles = 8192;
constexpr uint32_t kDefaultBlockDim = 32;
constexpr int32_t kDefaultMaxDim = 16384;
constexpr uint64_t kDefaultMaxElements = 1ull << 28;
constexpr uint64_t kDefaultMaxWorkspaceBytes = 1ull << 30;
constexpr uint64_t kAlignmentBytes = 512;
constexpr uint64_t kCoarseLevelAlignBytes = 32;

// Compile-time UB sanity checks (AI Core UB = 256 KB = 262,144 B).
static_assert(static_cast<uint64_t>(kTileTotalElems) * sizeof(float) == 13312ull,
              "Swizzled 33x33 tile size must be 13,312 B (512B aligned)");
static_assert(static_cast<uint64_t>(kHaloStripTotalElems) * sizeof(float) == 864ull,
              "Halo strip size per slot must be 864 B (32B aligned)");
static_assert(static_cast<uint64_t>(kMaxFineTilesPerPass) * 4ull * 8ull * sizeof(uint32_t) +
                  static_cast<uint64_t>(kMaxFineTilesPerPass) * 2ull * sizeof(uint32_t) + 16384ull <=
                  204800ull,
              "4-stream scatter pass UB must stay safely under 200 KB");
static_assert(2ull * kDefaultCoarseBudgetBytes + 16384ull <= 229376ull,
              "Mode B backward coarse UB must stay safely under 224 KB");

enum BoundaryMode : int32_t {
    kWrap = 0,
    kClamp = 1,
};

struct Limits {
    int32_t max_dim = kDefaultMaxDim;
    int32_t max_binned_tiles = kMaxBinnedTiles;
    uint64_t coarse_budget_bytes = kDefaultCoarseBudgetBytes;
    uint64_t max_elements = kDefaultMaxElements;
    uint64_t max_workspace_bytes = kDefaultMaxWorkspaceBytes;
};

struct LevelMeta {
    int32_t h = 0;
    int32_t w = 0;
    int32_t planar_offset = 0;    // FP32 element offset in planar packed pyramid
    int32_t plane = 0;            // h * w
    int32_t elements = 0;         // 3 * h * w
    int32_t ntx = 0;              // ceil(w / 32)
    int32_t nty = 0;              // ceil(h / 32)
    int32_t fine_tile_base = 0;   // starting tile index in Mode A fine tile space (-1 if coarse)
    int32_t swizzled_offset = 0;  // FP32 element offset in swizzled fine buffer (-1 if coarse)
    int32_t coarse_offset = 0;    // FP32 element offset in Mode B UB-resident buffer (-1 if fine)
    int32_t is_coarse = 0;        // 1 if Mode B (UB-resident), 0 if Mode A (Fine)
    int32_t split_count = 1;      // static split tasks per tile when level has < 32 tiles
};

struct FineTileMeta {
    int32_t level = 0;
    int32_t tx = 0;
    int32_t ty = 0;
    int32_t tw = 0;
    int32_t th = 0;
    int32_t left_tile = -1;       // neighbor (tx-1, ty) for deterministic right-halo fold
    int32_t top_tile = -1;        // neighbor (tx, ty-1) for deterministic bottom-halo fold
    int32_t topleft_tile = -1;    // neighbor (tx-1, ty-1) for deterministic corner-halo fold
    int32_t first_slot = 0;       // starting slot in split-tile d_interior / halo_grad
    int32_t split_count = 1;      // number of deterministic splits for this tile
};

struct FineTaskMeta {
    int32_t tile_id = 0;
    int32_t split_idx = 0;
    int32_t split_count = 1;
    int32_t slot_id = 0;
};

struct SampleMeta {
    int32_t l0 = 0;
    int32_t l1 = 0;
    float t = 0.0f;
    uint32_t active = 0;          // right LOD derivative active: 0 <= lod < L - 1
};

// Pillar 3: Reusable explicit plan descriptor stored inside RenderWorkspace.
// All buffer sizes depend only on static (h, w, sample_count, boundary, limits).
struct TemporalPlanDescriptor {
    int32_t h = 0;
    int32_t w = 0;
    uint64_t sample_count = 0;
    int32_t boundary = kWrap;
    int32_t coarse_start_level = 0;
    int32_t total_fine_tiles = 0;
    int32_t total_fine_tasks = 0;
    int32_t tiles_stride = 0;
    uint64_t max_fine_entries = 0;
    int32_t swizzled_elements = 0;
    int32_t halo_grad_elements = 0;
    int32_t coarse_elements = 0;

    uint64_t postman_bytes = 0;
    uint64_t csr_payload_bytes = 0;       // csr_u, csr_v, csr_lod
    uint64_t csr_go_bytes = 0;            // interleaved csr_go[max_entries, 4]
    uint64_t swizzled_bytes = 0;
    uint64_t halo_grad_bytes = 0;
    uint64_t partial_coarse_grad_bytes = 0;
    uint64_t slot_fwd_bytes = 0;
    uint64_t slot_bwd_bytes = 0;
    uint64_t total_workspace_bytes = 0;

    uint64_t plan_version = 0;
    bool valid = false;
    bool frozen_geometry = false;
};

struct Plan {
    int32_t h = 0;
    int32_t w = 0;
    int32_t levels = 0;
    int32_t boundary = kWrap;
    int32_t coarse_start_level = 0;
    int32_t pyramid_elements = 0;
    int32_t swizzled_elements = 0;
    int32_t halo_grad_elements = 0;
    int32_t coarse_elements = 0;
    int32_t total_fine_tiles = 0;
    int32_t total_fine_tasks = 0;
    int32_t tiles_stride = 0;      // aligned up to multiple of 8 for 32B DataCopy
    int32_t scatter_passes = 0;
    uint64_t pyramid_bytes = 0;
    uint64_t level_texels = 0;
    uint64_t max_fine_entries = 0;

    std::vector<LevelMeta> meta;
    std::vector<FineTileMeta> fine_tiles;
    std::vector<FineTaskMeta> fine_tasks;
    std::vector<int32_t> level_dims;            // [levels * 2]: (h, w)
    std::vector<int32_t> level_planar_offsets;  // [levels]
    std::vector<int32_t> level_coarse_offsets;  // [levels] (-1 if fine)
    std::vector<int32_t> level_ntx;             // [levels]
    std::vector<int32_t> level_fine_tile_base;  // [levels] (-1 if coarse)
    std::vector<int32_t> tile_meta_flat;        // [total_fine_tiles * 10]
    std::vector<int32_t> task_meta_flat;        // [total_fine_tasks * 4]

    TemporalPlanDescriptor temporal_plan;
};

struct Result {
    int status = 0;               // 0 ok, 1 invalid, 2 too large / overflow
    const char* message = "ok";
    Plan plan;
    bool ok() const { return status == 0; }
};

inline uint64_t align_up_u64(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1u) / alignment * alignment;
}

inline bool mul_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    *out = a * b;
    return true;
}

inline bool add_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    *out = a + b;
    return true;
}

// Bit-packed CSR entry for Shared Postman:
//   bit 31: which level slot (0 = l0, 1 = l1)
//   bits [30:0]: pixel index (< 2^31)
inline uint32_t pack_entry(uint32_t pixel_id, uint32_t which) {
    return ((which & 1u) << 31) | (pixel_id & 0x7FFFFFFFu);
}

inline uint32_t entry_pixel(uint32_t entry) {
    return entry & 0x7FFFFFFFu;
}

inline uint32_t entry_which(uint32_t entry) {
    return (entry >> 31) & 1u;
}

inline std::vector<std::pair<int32_t, int32_t>> level_sizes(int32_t h, int32_t w) {
    std::vector<std::pair<int32_t, int32_t>> sizes;
    if (h < 1 || w < 1) return sizes;
    sizes.emplace_back(h, w);
    while (sizes.back().first != 1 || sizes.back().second != 1) {
        sizes.emplace_back((sizes.back().first + 1) / 2, (sizes.back().second + 1) / 2);
    }
    return sizes;
}

inline int32_t compute_coarse_start_level(
    const std::vector<std::pair<int32_t, int32_t>>& sizes,
    uint64_t coarse_budget_bytes) {
    const int32_t levels = static_cast<int32_t>(sizes.size());
    uint64_t accum_bytes = 0;
    int32_t coarse_start = levels;
    for (int32_t l = levels - 1; l >= 0; --l) {
        const uint64_t plane = static_cast<uint64_t>(sizes[static_cast<size_t>(l)].first) *
                               static_cast<uint64_t>(sizes[static_cast<size_t>(l)].second);
        const uint64_t raw_bytes = plane * static_cast<uint64_t>(kChannels) * sizeof(float);
        const uint64_t aligned_bytes = align_up_u64(raw_bytes, kCoarseLevelAlignBytes);
        if (accum_bytes + aligned_bytes > coarse_budget_bytes) {
            break;
        }
        accum_bytes += aligned_bytes;
        coarse_start = l;
    }
    return coarse_start;
}

inline Result plan(int32_t h, int32_t w, uint64_t sample_count,
                   int32_t boundary = kWrap,
                   const Limits& limits = Limits{}) {
    Result r;
    if (h < 1 || w < 1) {
        r.status = 1;
        r.message = "invalid base dimensions";
        return r;
    }
    if (boundary != kWrap && boundary != kClamp) {
        r.status = 1;
        r.message = "invalid boundary mode";
        return r;
    }
    if (h > limits.max_dim || w > limits.max_dim) {
        r.status = 2;
        r.message = "dimension exceeds the configured limit";
        return r;
    }
    if (sample_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max() / 8)) {
        r.status = 2;
        r.message = "sample count exceeds interleaved CSR indexing";
        return r;
    }

    const auto sizes = level_sizes(h, w);
    const int32_t levels = static_cast<int32_t>(sizes.size());
    const int32_t coarse_start = compute_coarse_start_level(sizes, limits.coarse_budget_bytes);

    r.plan.h = h;
    r.plan.w = w;
    r.plan.levels = levels;
    r.plan.boundary = boundary;
    r.plan.coarse_start_level = coarse_start;
    r.plan.meta.resize(static_cast<size_t>(levels));
    r.plan.level_dims.reserve(static_cast<size_t>(levels) * 2u);
    r.plan.level_planar_offsets.reserve(static_cast<size_t>(levels));
    r.plan.level_coarse_offsets.reserve(static_cast<size_t>(levels));
    r.plan.level_ntx.reserve(static_cast<size_t>(levels));
    r.plan.level_fine_tile_base.reserve(static_cast<size_t>(levels));

    uint64_t planar_offset = 0;
    uint64_t swizzled_offset = 0;
    uint64_t coarse_offset = 0;
    uint64_t fine_tile_cursor = 0;
    uint64_t fine_slot_cursor = 0;

    for (int32_t l = 0; l < levels; ++l) {
        const int32_t lh = sizes[static_cast<size_t>(l)].first;
        const int32_t lw = sizes[static_cast<size_t>(l)].second;
        const uint64_t plane = static_cast<uint64_t>(lh) * static_cast<uint64_t>(lw);
        uint64_t elements = 0;
        if (!mul_u64(plane, kChannels, &elements) || plane > limits.max_elements ||
            elements > limits.max_elements ||
            elements > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            r.status = 2;
            r.message = "level exceeds the element limit";
            return r;
        }
        if (planar_offset > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            r.status = 2;
            r.message = "pyramid offset exceeds int32 indexing";
            return r;
        }

        const int32_t ntx = (lw + kTileInterior - 1) / kTileInterior;
        const int32_t nty = (lh + kTileInterior - 1) / kTileInterior;
        const bool is_coarse = (l >= coarse_start);

        LevelMeta& m = r.plan.meta[static_cast<size_t>(l)];
        m.h = lh;
        m.w = lw;
        m.planar_offset = static_cast<int32_t>(planar_offset);
        m.plane = static_cast<int32_t>(plane);
        m.elements = static_cast<int32_t>(elements);
        m.ntx = ntx;
        m.nty = nty;
        m.is_coarse = is_coarse ? 1 : 0;

        if (!is_coarse) {
            const uint64_t level_tiles = static_cast<uint64_t>(ntx) * static_cast<uint64_t>(nty);
            if (fine_tile_cursor + level_tiles > static_cast<uint64_t>(limits.max_binned_tiles)) {
                r.status = 2;
                r.message = "fine tile count exceeds UB histogram capacity";
                return r;
            }
            const int32_t lt_i32 = static_cast<int32_t>(level_tiles);
            const int32_t splits = (lt_i32 >= static_cast<int32_t>(kDefaultBlockDim))
                ? 1
                : std::min<int32_t>(kMaxSplitPerTile, (static_cast<int32_t>(kDefaultBlockDim) + lt_i32 - 1) / lt_i32);

            m.fine_tile_base = static_cast<int32_t>(fine_tile_cursor);
            m.swizzled_offset = static_cast<int32_t>(swizzled_offset);
            m.coarse_offset = -1;
            m.split_count = splits;

            for (int32_t ty = 0; ty < nty; ++ty) {
                const int32_t y_start = ty * kTileInterior;
                const int32_t th = std::min(kTileInterior, lh - y_start);
                const bool has_top = (ty > 0) || (boundary == kWrap);
                const int32_t ty_prev = (ty > 0) ? (ty - 1) : (nty - 1);

                for (int32_t tx = 0; tx < ntx; ++tx) {
                    const int32_t x_start = tx * kTileInterior;
                    const int32_t tw = std::min(kTileInterior, lw - x_start);
                    const bool has_left = (tx > 0) || (boundary == kWrap);
                    const int32_t tx_prev = (tx > 0) ? (tx - 1) : (ntx - 1);
                    const int32_t cur_tid = m.fine_tile_base + ty * ntx + tx;

                    FineTileMeta ft;
                    ft.level = l;
                    ft.tx = tx;
                    ft.ty = ty;
                    ft.tw = tw;
                    ft.th = th;
                    ft.left_tile = has_left ? (m.fine_tile_base + ty * ntx + tx_prev) : -1;
                    ft.top_tile = has_top ? (m.fine_tile_base + ty_prev * ntx + tx) : -1;
                    ft.topleft_tile = (has_left && has_top) ? (m.fine_tile_base + ty_prev * ntx + tx_prev) : -1;
                    ft.first_slot = static_cast<int32_t>(fine_slot_cursor);
                    ft.split_count = splits;

                    r.plan.fine_tiles.push_back(ft);
                    r.plan.tile_meta_flat.push_back(ft.level);
                    r.plan.tile_meta_flat.push_back(ft.tx);
                    r.plan.tile_meta_flat.push_back(ft.ty);
                    r.plan.tile_meta_flat.push_back(ft.tw);
                    r.plan.tile_meta_flat.push_back(ft.th);
                    r.plan.tile_meta_flat.push_back(ft.left_tile);
                    r.plan.tile_meta_flat.push_back(ft.top_tile);
                    r.plan.tile_meta_flat.push_back(ft.topleft_tile);
                    r.plan.tile_meta_flat.push_back(ft.first_slot);
                    r.plan.tile_meta_flat.push_back(ft.split_count);

                    for (int32_t s = 0; s < splits; ++s) {
                        FineTaskMeta tm;
                        tm.tile_id = cur_tid;
                        tm.split_idx = s;
                        tm.split_count = splits;
                        tm.slot_id = ft.first_slot + s;
                        r.plan.fine_tasks.push_back(tm);
                        r.plan.task_meta_flat.push_back(tm.tile_id);
                        r.plan.task_meta_flat.push_back(tm.split_idx);
                        r.plan.task_meta_flat.push_back(tm.split_count);
                        r.plan.task_meta_flat.push_back(tm.slot_id);
                    }
                    fine_slot_cursor += static_cast<uint64_t>(splits);
                }
            }

            uint64_t swz_add = 0;
            if (!mul_u64(level_tiles, static_cast<uint64_t>(kTileTotalElems), &swz_add) ||
                swizzled_offset > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) - swz_add) {
                r.status = 2;
                r.message = "swizzled buffer exceeds int32 indexing";
                return r;
            }
            swizzled_offset += swz_add;
            fine_tile_cursor += level_tiles;
        } else {
            m.fine_tile_base = -1;
            m.swizzled_offset = -1;
            m.coarse_offset = static_cast<int32_t>(coarse_offset);
            m.split_count = 1;
            const uint64_t aligned_elems =
                align_up_u64(elements * sizeof(float), kCoarseLevelAlignBytes) / sizeof(float);
            coarse_offset += aligned_elems;
        }

        r.plan.level_dims.push_back(lh);
        r.plan.level_dims.push_back(lw);
        r.plan.level_planar_offsets.push_back(m.planar_offset);
        r.plan.level_coarse_offsets.push_back(m.coarse_offset);
        r.plan.level_ntx.push_back(ntx);
        r.plan.level_fine_tile_base.push_back(m.fine_tile_base);

        r.plan.level_texels += elements;
        const uint64_t level_bytes = align_up_u64(elements * sizeof(float), kAlignmentBytes);
        planar_offset += level_bytes / sizeof(float);
    }

    if (planar_offset > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        r.plan.level_texels > limits.max_elements) {
        r.status = 2;
        r.message = "packed pyramid exceeds element or int32 limit";
        return r;
    }
    r.plan.pyramid_elements = static_cast<int32_t>(planar_offset);
    r.plan.pyramid_bytes = planar_offset * sizeof(float);
    r.plan.swizzled_elements = static_cast<int32_t>(swizzled_offset);
    r.plan.coarse_elements = static_cast<int32_t>(coarse_offset);
    r.plan.total_fine_tiles = static_cast<int32_t>(fine_tile_cursor);
    r.plan.total_fine_tasks = static_cast<int32_t>(fine_slot_cursor);
    r.plan.tiles_stride = static_cast<int32_t>(align_up_u64(fine_tile_cursor, 8u));
    r.plan.scatter_passes = (r.plan.total_fine_tiles == 0)
        ? 0
        : (r.plan.total_fine_tiles + kMaxFineTilesPerPass - 1) / kMaxFineTilesPerPass;

    uint64_t halo_elems = 0;
    if (!mul_u64(fine_slot_cursor, static_cast<uint64_t>(kHaloStripTotalElems), &halo_elems) ||
        halo_elems > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        r.status = 2;
        r.message = "halo gradient buffer exceeds int32 indexing";
        return r;
    }
    r.plan.halo_grad_elements = static_cast<int32_t>(halo_elems);

    uint64_t max_entries = 0;
    if (!mul_u64(sample_count, 2u, &max_entries)) {
        r.status = 2;
        r.message = "fine entry count overflow";
        return r;
    }
    r.plan.max_fine_entries = max_entries;

    const uint64_t n_pad = sample_count > 0 ? sample_count : 1u;
    const uint64_t entries_pad = max_entries > 0 ? max_entries : 1u;
    const uint64_t t_stride = static_cast<uint64_t>(r.plan.tiles_stride);
    const uint64_t t_fine = static_cast<uint64_t>(r.plan.total_fine_tiles);

    uint64_t postman_bytes = 0;
    uint64_t csr_payload_bytes = 0;
    uint64_t csr_go_bytes = 0;
    uint64_t slot_fwd_bytes = 0;
    uint64_t slot_bwd_bytes = 0;
    if (t_fine > 0) {
        uint64_t tmp = 0;
        if (!mul_u64(n_pad * 4u, sizeof(int32_t), &tmp) ||
            !add_u64(postman_bytes, tmp, &postman_bytes)) {
            r.status = 2;
            r.message = "postman workspace overflow";
            return r;
        }
        postman_bytes += 2ull * 32ull * t_stride * sizeof(uint32_t);
        postman_bytes += (t_fine + 8ull) * sizeof(uint32_t);
        postman_bytes += 8ull * sizeof(uint32_t);
        if (!mul_u64(entries_pad, sizeof(uint32_t), &tmp) ||
            !add_u64(postman_bytes, tmp, &postman_bytes)) {
            r.status = 2;
            r.message = "postman bin_entries overflow";
            return r;
        }
        if (!mul_u64(entries_pad * 3u, sizeof(float), &csr_payload_bytes) ||
            !mul_u64(entries_pad * 4u, sizeof(float), &csr_go_bytes) ||
            !mul_u64(entries_pad * 4u, sizeof(float), &slot_fwd_bytes) ||
            !mul_u64(entries_pad * 4u, sizeof(float), &slot_bwd_bytes)) {
            r.status = 2;
            r.message = "CSR payload buffer overflow";
            return r;
        }
    }

    const uint64_t swizzled_bytes = static_cast<uint64_t>(r.plan.swizzled_elements) * sizeof(float);
    const uint64_t halo_grad_bytes = static_cast<uint64_t>(r.plan.halo_grad_elements) * sizeof(float);
    const uint64_t partial_coarse_bytes =
        static_cast<uint64_t>(kDefaultBlockDim) * static_cast<uint64_t>(r.plan.coarse_elements) * sizeof(float);

    uint64_t total_ws = r.plan.pyramid_bytes;
    const uint64_t parts[] = {
        postman_bytes, csr_payload_bytes, csr_go_bytes, swizzled_bytes,
        halo_grad_bytes, partial_coarse_bytes, slot_fwd_bytes, slot_bwd_bytes,
    };
    for (uint64_t part : parts) {
        if (!add_u64(total_ws, part, &total_ws)) {
            r.status = 2;
            r.message = "total workspace bytes overflow";
            return r;
        }
    }
    if (total_ws > limits.max_workspace_bytes) {
        r.status = 2;
        r.message = "total workspace exceeds configured limit";
        return r;
    }

    TemporalPlanDescriptor& tp = r.plan.temporal_plan;
    tp.h = h;
    tp.w = w;
    tp.sample_count = sample_count;
    tp.boundary = boundary;
    tp.coarse_start_level = coarse_start;
    tp.total_fine_tiles = r.plan.total_fine_tiles;
    tp.total_fine_tasks = r.plan.total_fine_tasks;
    tp.tiles_stride = r.plan.tiles_stride;
    tp.max_fine_entries = max_entries;
    tp.swizzled_elements = r.plan.swizzled_elements;
    tp.halo_grad_elements = r.plan.halo_grad_elements;
    tp.coarse_elements = r.plan.coarse_elements;
    tp.postman_bytes = postman_bytes;
    tp.csr_payload_bytes = csr_payload_bytes;
    tp.csr_go_bytes = csr_go_bytes;
    tp.swizzled_bytes = swizzled_bytes;
    tp.halo_grad_bytes = halo_grad_bytes;
    tp.partial_coarse_grad_bytes = partial_coarse_bytes;
    tp.slot_fwd_bytes = slot_fwd_bytes;
    tp.slot_bwd_bytes = slot_bwd_bytes;
    tp.total_workspace_bytes = total_ws;
    tp.plan_version = 1;
    tp.valid = true;
    tp.frozen_geometry = false;

    return r;
}

inline float lod_from_rho2(float rho2) {
    if (!(rho2 > 0.0f) || !std::isfinite(rho2)) return 0.0f;
    return 0.5f * std::log2(rho2);
}

inline float lod_from_uv_da(float dudx, float dudy, float dvdx, float dvdy, int32_t h, int32_t w) {
    const float sx = static_cast<float>(w) * dudx;
    const float sy_x = static_cast<float>(h) * dvdx;
    const float sy = static_cast<float>(w) * dudy;
    const float sy_y = static_cast<float>(h) * dvdy;
    const float rx2 = sx * sx + sy_x * sy_x;
    const float ry2 = sy * sy + sy_y * sy_y;
    const float rho2 = rx2 >= ry2 ? rx2 : ry2;
    return lod_from_rho2(rho2);
}

inline SampleMeta sample_meta(float lod, int32_t levels) {
    SampleMeta m;
    const float last = static_cast<float>(levels - 1);
    const float eff = std::min(std::max(lod, 0.0f), last);
    const float floor_lod = std::floor(eff);
    const int32_t l0 = std::min(static_cast<int32_t>(floor_lod), levels - 1);
    m.l0 = l0;
    m.l1 = std::min(l0 + 1, levels - 1);
    m.t = eff - static_cast<float>(l0);
    m.active = (lod >= 0.0f && lod < last) ? 1u : 0u;
    return m;
}

inline int32_t map_index(int32_t i, int32_t n, int32_t boundary) {
    if (boundary == kWrap) {
        const int32_t r = i % n;
        return (r < 0) ? (r + n) : r;
    }
    return (i < 0) ? 0 : (i >= n ? (n - 1) : i);
}

inline void tile_local_coords(
    int32_t x0, int32_t x1, int32_t y0, int32_t y1,
    int32_t x_start, int32_t y_start,
    int32_t* lx0, int32_t* lx1, int32_t* ly0, int32_t* ly1) {
    const int32_t a0 = x0 - x_start;
    const int32_t b0 = y0 - y_start;
    *lx0 = a0;
    *lx1 = (x1 == x0) ? a0 : (a0 + 1);
    *ly0 = b0;
    *ly1 = (y1 == y0) ? b0 : (b0 + 1);
}

}  // namespace trilinear_v04
}  // namespace ascend_diffrast
