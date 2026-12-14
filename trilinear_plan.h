// Host-side planning for the V03-NATIVE-03 trilinear mipmap sampler.
//
// This header describes the packed pyramid layout, 32x32 texel-tile metadata
// for lock-free backward binning, UV derivative to LOD transform, and safe
// buffer/overflow checks. It contains no CANN/ACL/torch dependency and never
// executes kernels on the host.
//
// Contract (research/MIPMAP_NATIVE_SPEC.md):
//   * base texture is planar SoA [3, H, W] FP32
//   * level sizes are ceil(H/2), ceil(W/2) down to 1x1
//   * each level is aligned to 512 bytes (128 FP32 elements)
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
namespace trilinear {

constexpr int32_t kChannels = 3;
constexpr int32_t kTexelTile = 32;
constexpr int32_t kMaxBinnedTiles = 8192;  // 32 KB UB per core for tile counts
constexpr uint32_t kDefaultBlockDim = 32;
constexpr int32_t kDefaultMaxDim = 16384;
constexpr uint64_t kDefaultMaxElements = 1ull << 28;        // 268M FP32 (< INT32_MAX)
constexpr uint64_t kDefaultMaxWorkspaceBytes = 1ull << 30;  // 1 GiB
constexpr uint64_t kAlignmentBytes = 512;

enum BoundaryMode : int32_t {
    kWrap = 0,
    kClamp = 1,
};

struct Limits {
    int32_t max_dim = kDefaultMaxDim;
    int32_t max_binned_tiles = kMaxBinnedTiles;
    uint64_t max_elements = kDefaultMaxElements;
    uint64_t max_workspace_bytes = kDefaultMaxWorkspaceBytes;
};

struct LevelMeta {
    int32_t h = 0;
    int32_t w = 0;
    int32_t offset = 0;        // FP32 element offset in the packed pyramid
    int32_t plane = 0;         // elements per channel = h * w
    int32_t elements = 0;      // 3 * h * w
    int32_t ntx = 0;           // ceil(w / 32)
    int32_t nty = 0;           // ceil(h / 32)
    int32_t tile_base = 0;     // starting tile index in global pyramid tile space
};

struct SampleMeta {
    int32_t l0 = 0;
    int32_t l1 = 0;
    float t = 0.0f;
    uint32_t active = 0;       // right LOD derivative active: 0 <= lod < L - 1
};

struct Plan {
    int32_t h = 0;
    int32_t w = 0;
    int32_t levels = 0;
    int32_t pyramid_elements = 0;
    int32_t total_tiles = 0;
    int32_t tiles_stride = 0;  // aligned up to multiple of 8 for 32B DataCopy
    uint64_t pyramid_bytes = 0;
    uint64_t level_texels = 0;
    uint64_t max_bin_entries = 0;
    uint64_t backward_workspace_bytes = 0;

    std::vector<LevelMeta> meta;
    std::vector<int32_t> level_dims;       // [levels * 2]: (h, w)
    std::vector<int32_t> level_offsets;    // [levels]
    std::vector<int32_t> level_ntx;        // [levels]
    std::vector<int32_t> level_tile_base;  // [levels]
    std::vector<int32_t> tile_meta;        // [total_tiles * 4]: (level, tx, ty, 0)
};

struct Result {
    int status = 0;            // 0 ok, 1 invalid, 2 too large / overflow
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

inline std::vector<std::pair<int32_t, int32_t>> level_sizes(int32_t h, int32_t w) {
    std::vector<std::pair<int32_t, int32_t>> sizes;
    if (h < 1 || w < 1) return sizes;
    sizes.emplace_back(h, w);
    while (sizes.back().first != 1 || sizes.back().second != 1) {
        sizes.emplace_back((sizes.back().first + 1) / 2, (sizes.back().second + 1) / 2);
    }
    return sizes;
}

inline Result plan(int32_t h, int32_t w, uint64_t sample_count,
                   const Limits& limits = Limits{}) {
    Result r;
    if (h < 1 || w < 1) {
        r.status = 1;
        r.message = "invalid base dimensions";
        return r;
    }
    if (h > limits.max_dim || w > limits.max_dim) {
        r.status = 2;
        r.message = "dimension exceeds the configured limit";
        return r;
    }
    if (sample_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max() / 8)) {
        r.status = 2;
        r.message = "sample count exceeds int32 bin indexing";
        return r;
    }

    const auto sizes = level_sizes(h, w);
    r.plan.h = h;
    r.plan.w = w;
    r.plan.levels = static_cast<int32_t>(sizes.size());
    r.plan.meta.reserve(sizes.size());
    r.plan.level_dims.reserve(sizes.size() * 2);
    r.plan.level_offsets.reserve(sizes.size());
    r.plan.level_ntx.reserve(sizes.size());
    r.plan.level_tile_base.reserve(sizes.size());

    uint64_t offset = 0;
    uint64_t tile_cursor = 0;
    for (int32_t l = 0; l < r.plan.levels; ++l) {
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
        if (offset > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            r.status = 2;
            r.message = "pyramid offset exceeds int32 indexing";
            return r;
        }

        const int32_t ntx = (lw + kTexelTile - 1) / kTexelTile;
        const int32_t nty = (lh + kTexelTile - 1) / kTexelTile;
        const uint64_t level_tiles = static_cast<uint64_t>(ntx) * static_cast<uint64_t>(nty);
        if (tile_cursor + level_tiles > static_cast<uint64_t>(limits.max_binned_tiles)) {
            r.status = 2;
            r.message = "total 32x32 texel tiles exceed UB histogram limit";
            return r;
        }

        LevelMeta m;
        m.h = lh;
        m.w = lw;
        m.offset = static_cast<int32_t>(offset);
        m.plane = static_cast<int32_t>(plane);
        m.elements = static_cast<int32_t>(elements);
        m.ntx = ntx;
        m.nty = nty;
        m.tile_base = static_cast<int32_t>(tile_cursor);
        r.plan.meta.push_back(m);
        r.plan.level_dims.push_back(lh);
        r.plan.level_dims.push_back(lw);
        r.plan.level_offsets.push_back(m.offset);
        r.plan.level_ntx.push_back(ntx);
        r.plan.level_tile_base.push_back(m.tile_base);

        for (int32_t ty = 0; ty < nty; ++ty) {
            for (int32_t tx = 0; tx < ntx; ++tx) {
                r.plan.tile_meta.push_back(l);
                r.plan.tile_meta.push_back(tx);
                r.plan.tile_meta.push_back(ty);
                r.plan.tile_meta.push_back(0);
            }
        }

        tile_cursor += level_tiles;
        r.plan.level_texels += elements;
        const uint64_t level_bytes = align_up_u64(elements * sizeof(float), kAlignmentBytes);
        offset += level_bytes / sizeof(float);
    }

    if (offset > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        r.plan.level_texels > limits.max_elements) {
        r.status = 2;
        r.message = "packed pyramid exceeds element or int32 limit";
        return r;
    }
    r.plan.pyramid_elements = static_cast<int32_t>(offset);
    r.plan.pyramid_bytes = offset * sizeof(float);
    if (r.plan.pyramid_bytes > limits.max_workspace_bytes) {
        r.status = 2;
        r.message = "packed pyramid exceeds workspace limit";
        return r;
    }

    r.plan.total_tiles = static_cast<int32_t>(tile_cursor);
    r.plan.tiles_stride = static_cast<int32_t>(align_up_u64(tile_cursor, 8u));

    // At most 8 unique 32x32 tiles per covered sample (4 in l0 + 4 in l1).
    uint64_t max_entries = 0;
    if (!mul_u64(sample_count, 8u, &max_entries)) {
        r.status = 2;
        r.message = "bin entry count overflow";
        return r;
    }
    r.plan.max_bin_entries = max_entries;

    // Static backward workspace bytes:
    //   p_tiles[max(1, N)*8] int32 + counts[32*tiles_stride] u32 +
    //   write_off[32*tiles_stride] u32 + tile_off[total_tiles+8] u32 +
    //   meta[8] u32 + bin_pixels[max(1, max_entries)] i32
    const uint64_t n_pad = sample_count > 0 ? sample_count : 1u;
    const uint64_t entries_pad = max_entries > 0 ? max_entries : 1u;
    uint64_t bwd_ws = 0;
    uint64_t tmp = 0;
    if (!mul_u64(n_pad * 8u, sizeof(int32_t), &tmp)) {
        r.status = 2;
        r.message = "backward workspace overflow";
        return r;
    }
    bwd_ws += tmp;
    bwd_ws += 2ull * 32ull * static_cast<uint64_t>(r.plan.tiles_stride) * sizeof(uint32_t);
    bwd_ws += (static_cast<uint64_t>(r.plan.total_tiles) + 8ull) * sizeof(uint32_t);
    bwd_ws += 8ull * sizeof(uint32_t);
    if (!mul_u64(entries_pad, sizeof(int32_t), &tmp) || bwd_ws > std::numeric_limits<uint64_t>::max() - tmp) {
        r.status = 2;
        r.message = "backward workspace overflow";
        return r;
    }
    bwd_ws += tmp;
    if (bwd_ws > limits.max_workspace_bytes) {
        r.status = 2;
        r.message = "backward workspace exceeds configured limit";
        return r;
    }
    r.plan.backward_workspace_bytes = bwd_ws;
    return r;
}

// Continuous LOD from screen-space UV footprint rho^2.
// Explicit branch for rho2 <= 0 (degenerate triangle) -> 0.0f (zero NaN/Inf).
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

// Sample metadata of the trilinear contract:
//   * lod_eff = clamp(lod, 0, L - 1)
//   * l0 = floor(lod_eff), l1 = min(l0 + 1, L - 1), t = lod_eff - l0
//   * active = (0 <= lod < L - 1) -- right derivative at lod == 0, inactive for lod < 0 or lod >= L - 1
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

}  // namespace trilinear
}  // namespace ascend_diffrast
