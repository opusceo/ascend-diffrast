// Host-only deterministic tests and CPU reference prototype for ascend-diffrast v0.4.0.
//
// This test does not link CANN and does not run on an NPU. It verifies:
//   1. v0.4.0 host planner (Mode A / Mode B split, 33x33 swizzled tile sizing,
//      neighbor halo metadata, temporal plan descriptor, UB budget assertions,
//      and fail-closed overflow/limit checks).
//   2. Exact CPU simulation of Shared Postman + 33x33 Tile-Swizzled Forward &
//      Backward (with Halo Fold and 32-core deterministic Mode B reduction) against
//      ALL 13 FP64 golden reference vectors in research/reference/mipmap/vectors/
//      across 3 coarse-budget regimes:
//        - default 64 KB (Mode B coarse / Mode A fine)
//        - forced 0 B (100% Mode A: every level via Shared Postman + 33x33 + Halo Fold)
//        - tight 128 B (mixed Mode A fine + Mode B coarse simultaneously)
//   3. Tile-boundary (31 -> 32, 63 -> 64, WRAP seam W-1 -> 0, CLAMP edges,
//      POT & NPOT, 1xN, Nx1, 1x1) accuracy against an independent FP64 oracle
//      and linear adjoint identity <g, T(base)> = <T^T(g), base>.
//   4. Pillar 3 Temporal Plan Reuse: reusing PostmanOutput across texture updates
//      with bit-identical forward and backward results.

#include <cstdio>
#include <cstdlib>
#include "../mipmap_plan.h"
#include "../trilinear_v04_plan.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace mip = ascend_diffrast::mipmap;
namespace v04 = ascend_diffrast::trilinear_v04;

static int failures = 0;

static void check(bool condition, const std::string& what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// ---------------------------------------------------------------------------
// Minimal self-contained JSON parser for the 13 portable test vectors
// ---------------------------------------------------------------------------
struct JsonVal {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const std::string& s;
    size_t pos = 0;

    void skip_ws() {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    }

    std::string parse_str() {
        ++pos;
        std::string out;
        while (pos < s.size() && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < s.size()) {
                ++pos;
                char c = s[pos++];
                if (c == 'n') out.push_back('\n');
                else if (c == 't') out.push_back('\t');
                else out.push_back(c);
            } else {
                out.push_back(s[pos++]);
            }
        }
        if (pos < s.size() && s[pos] == '"') ++pos;
        return out;
    }

    JsonVal parse() {
        skip_ws();
        JsonVal v;
        if (pos >= s.size()) return v;
        char c = s[pos];
        if (c == 'n') {
            pos += 4;
            v.kind = JsonVal::Null;
            return v;
        }
        if (c == 't') {
            pos += 4;
            v.kind = JsonVal::Bool;
            v.b = true;
            return v;
        }
        if (c == 'f') {
            pos += 5;
            v.kind = JsonVal::Bool;
            v.b = false;
            return v;
        }
        if (c == '"') {
            v.kind = JsonVal::Str;
            v.str = parse_str();
            return v;
        }
        if (c == '[') {
            v.kind = JsonVal::Arr;
            ++pos;
            skip_ws();
            if (pos < s.size() && s[pos] == ']') {
                ++pos;
                return v;
            }
            while (pos < s.size()) {
                v.arr.push_back(parse());
                skip_ws();
                if (pos < s.size() && s[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (pos < s.size() && s[pos] == ']') {
                    ++pos;
                    break;
                }
                break;
            }
            return v;
        }
        if (c == '{') {
            v.kind = JsonVal::Obj;
            ++pos;
            skip_ws();
            if (pos < s.size() && s[pos] == '}') {
                ++pos;
                return v;
            }
            while (pos < s.size()) {
                skip_ws();
                std::string k = parse_str();
                skip_ws();
                if (pos < s.size() && s[pos] == ':') ++pos;
                v.obj[k] = parse();
                skip_ws();
                if (pos < s.size() && s[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (pos < s.size() && s[pos] == '}') {
                    ++pos;
                    break;
                }
                break;
            }
            return v;
        }
        size_t start = pos;
        if (s[pos] == '-') ++pos;
        while (pos < s.size() && (std::isdigit(static_cast<unsigned char>(s[pos])) ||
                                  s[pos] == '.' || s[pos] == 'e' || s[pos] == 'E' ||
                                  s[pos] == '+' || s[pos] == '-')) {
            ++pos;
        }
        v.kind = JsonVal::Num;
        v.num = std::strtod(s.substr(start, pos - start).c_str(), nullptr);
        return v;
    }
};

static std::string read_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return "";
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static void flatten_nums(const JsonVal& v, std::vector<double>& out) {
    if (v.kind == JsonVal::Num) {
        out.push_back(v.num);
    } else if (v.kind == JsonVal::Arr) {
        for (const auto& item : v.arr) flatten_nums(item, out);
    }
}

static int32_t floor_f32(float x) {
    int32_t i = static_cast<int32_t>(x);
    if (static_cast<float>(i) > x) --i;
    return i;
}

// ---------------------------------------------------------------------------
// Area-weighted NPOT pyramid (unchanged from v0.3.0)
// ---------------------------------------------------------------------------
static std::vector<float> build_packed_pyramid_fp32(const std::vector<float>& base, const v04::Plan& p) {
    std::vector<float> pyr(static_cast<size_t>(p.pyramid_elements), 0.0f);
    std::copy(base.begin(), base.end(), pyr.begin());

    for (int32_t l = 0; l + 1 < p.levels; ++l) {
        const auto& lm_in = p.meta[static_cast<size_t>(l)];
        const auto& lm_out = p.meta[static_cast<size_t>(l + 1)];
        const auto lp = mip::plan_level(lm_in.h, lm_in.w).plan;
        const float inv_w = 1.0f / static_cast<float>(lp.width.den);
        const float inv_h = 1.0f / static_cast<float>(lp.height.den);

        std::vector<float> horiz(static_cast<size_t>(lp.horizontal_elems), 0.0f);
        for (int32_t c = 0; c < 3; ++c) {
            for (int32_t y = 0; y < lm_in.h; ++y) {
                for (int32_t j = 0; j < lp.out_w; ++j) {
                    const uint32_t taps = lp.width.count[static_cast<size_t>(j)];
                    const int32_t first = lp.width.first[static_cast<size_t>(j)];
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < taps; ++k) {
                        const float w = static_cast<float>(lp.width.num[static_cast<size_t>(j) * mip::kMaxTaps + k]) * inv_w;
                        acc += pyr[static_cast<size_t>(lm_in.planar_offset + (c * lm_in.h + y) * lm_in.w + first + static_cast<int32_t>(k))] * w;
                    }
                    horiz[static_cast<size_t>((c * lm_in.h + y) * lp.out_w + j)] = acc;
                }
            }
        }
        for (int32_t c = 0; c < 3; ++c) {
            for (int32_t j = 0; j < lp.out_h; ++j) {
                const uint32_t taps = lp.height.count[static_cast<size_t>(j)];
                const int32_t first = lp.height.first[static_cast<size_t>(j)];
                for (int32_t x = 0; x < lp.out_w; ++x) {
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < taps; ++k) {
                        const float w = static_cast<float>(lp.height.num[static_cast<size_t>(j) * mip::kMaxTaps + k]) * inv_h;
                        acc += horiz[static_cast<size_t>((c * lm_in.h + first + static_cast<int32_t>(k)) * lp.out_w + x)] * w;
                    }
                    pyr[static_cast<size_t>(lm_out.planar_offset + (c * lm_out.h + j) * lm_out.w + x)] = acc;
                }
            }
        }
    }
    return pyr;
}

static std::vector<float> pullback_packed_pyramid_fp32(const std::vector<float>& d_levels, const v04::Plan& p) {
    std::vector<float> work = d_levels;
    for (int32_t l = p.levels - 2; l >= 0; --l) {
        const auto& lm_in = p.meta[static_cast<size_t>(l)];
        const auto& lm_out = p.meta[static_cast<size_t>(l + 1)];
        const auto lp = mip::plan_level(lm_in.h, lm_in.w).plan;
        const float inv_h = 1.0f / static_cast<float>(lp.height.den);
        const float inv_w = 1.0f / static_cast<float>(lp.width.den);

        std::vector<float> d_ws(static_cast<size_t>(lp.horizontal_elems), 0.0f);
        for (int32_t c = 0; c < 3; ++c) {
            for (int32_t i = 0; i < lm_in.h; ++i) {
                const uint32_t taps = lp.height.inv_count[static_cast<size_t>(i)];
                for (int32_t x = 0; x < lp.out_w; ++x) {
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < taps; ++k) {
                        const int32_t j = lp.height.inv_out[static_cast<size_t>(i) * mip::kMaxInverseTaps + k];
                        const float w = static_cast<float>(lp.height.inv_num[static_cast<size_t>(i) * mip::kMaxInverseTaps + k]) * inv_h;
                        acc += work[static_cast<size_t>(lm_out.planar_offset + (c * lm_out.h + j) * lm_out.w + x)] * w;
                    }
                    d_ws[static_cast<size_t>((c * lm_in.h + i) * lp.out_w + x)] = acc;
                }
            }
        }
        for (int32_t c = 0; c < 3; ++c) {
            for (int32_t y = 0; y < lm_in.h; ++y) {
                for (int32_t i = 0; i < lm_in.w; ++i) {
                    const uint32_t taps = lp.width.inv_count[static_cast<size_t>(i)];
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < taps; ++k) {
                        const int32_t j = lp.width.inv_out[static_cast<size_t>(i) * mip::kMaxInverseTaps + k];
                        const float w = static_cast<float>(lp.width.inv_num[static_cast<size_t>(i) * mip::kMaxInverseTaps + k]) * inv_w;
                        acc += d_ws[static_cast<size_t>((c * lm_in.h + y) * lp.out_w + j)] * w;
                    }
                    work[static_cast<size_t>(lm_in.planar_offset + (c * lm_in.h + y) * lm_in.w + i)] += acc;
                }
            }
        }
    }
    return std::vector<float>(work.begin(), work.begin() + p.meta[0].elements);
}

// ---------------------------------------------------------------------------
// v0.4.0 CPU Reference Prototype (Pillar 1 + Pillar 2 + Pillar 3)
// ---------------------------------------------------------------------------
struct PostmanOutput {
    std::vector<uint32_t> tile_off;     // [total_fine_tiles + 1]
    std::vector<uint32_t> bin_entries;  // packed (which << 31) | pixel_id
    std::vector<float> csr_u;
    std::vector<float> csr_v;
    std::vector<float> csr_lod;
    uint64_t plan_version = 0;
};

// Pillar 2: Pack planar fine levels [0, coarse_start_level) into [tile_id, 3, 33, 33].
static std::vector<float> pack_swizzled_fine_levels_cpu(
    const std::vector<float>& planar_pyr,
    const v04::Plan& p) {
    std::vector<float> swizzled(static_cast<size_t>(p.swizzled_elements), 0.0f);
    for (int32_t tid = 0; tid < p.total_fine_tiles; ++tid) {
        const auto& ft = p.fine_tiles[static_cast<size_t>(tid)];
        const auto& lm = p.meta[static_cast<size_t>(ft.level)];
        const int32_t x_start = ft.tx * v04::kTileInterior;
        const int32_t y_start = ft.ty * v04::kTileInterior;
        const size_t tile_base = static_cast<size_t>(tid) * static_cast<size_t>(v04::kTileTotalElems);

        for (int32_t c = 0; c < v04::kChannels; ++c) {
            const size_t dst_c = tile_base + static_cast<size_t>(c) * static_cast<size_t>(v04::kTileChanStride);
            const size_t src_c = static_cast<size_t>(lm.planar_offset + c * lm.plane);
            for (int32_t ly = 0; ly <= ft.th; ++ly) {
                const int32_t gy = v04::map_index(y_start + ly, lm.h, p.boundary);
                for (int32_t lx = 0; lx <= ft.tw; ++lx) {
                    const int32_t gx = v04::map_index(x_start + lx, lm.w, p.boundary);
                    swizzled[dst_c + static_cast<size_t>(ly * v04::kTileHalo + lx)] =
                        planar_pyr[src_c + static_cast<size_t>(gy * lm.w + gx)];
                }
            }
        }
    }
    return swizzled;
}

// Mode B helper: Extract coarse levels [coarse_start_level, L) into UB-sized buffer.
static std::vector<float> extract_coarse_resident_cpu(
    const std::vector<float>& planar_pyr,
    const v04::Plan& p) {
    std::vector<float> coarse(static_cast<size_t>(p.coarse_elements), 0.0f);
    for (int32_t l = p.coarse_start_level; l < p.levels; ++l) {
        const auto& lm = p.meta[static_cast<size_t>(l)];
        std::copy(
            planar_pyr.begin() + lm.planar_offset,
            planar_pyr.begin() + lm.planar_offset + lm.elements,
            coarse.begin() + lm.coarse_offset);
    }
    return coarse;
}

// Pillar 1: Shared Postman (simulates 32-core count, columnar prefix sum, 32B WC scatter).
// Emits at most 2 anchor-tile entries per covered pixel (l0 and, if l1 != l0, l1).
// Note: emits l1 whenever (l1 != l0) && (t > 0 || lod_active) so the EXACT SAME CSR
// serves both Forward and Backward (including d_lod at lod == 0.0f).
static PostmanOutput shared_postman_build_cpu(
    const v04::Plan& p,
    const std::vector<float>& uv,
    const std::vector<float>& lod,
    const std::vector<int32_t>& tri_id) {
    PostmanOutput out;
    out.plan_version = p.temporal_plan.plan_version;
    const int32_t n = static_cast<int32_t>(lod.size());
    if (p.total_fine_tiles == 0 || n == 0) {
        out.tile_off.assign(static_cast<size_t>(p.total_fine_tiles + 1), 0u);
        return out;
    }

    constexpr int32_t kCores = 32;
    const int32_t p_per_core = ((n + kCores - 1) / kCores + 3) / 4 * 4;
    std::vector<int32_t> p_tiles(static_cast<size_t>(n) * 2u, -1);
    std::vector<uint32_t> counts(static_cast<size_t>(kCores) * static_cast<size_t>(p.tiles_stride), 0u);

    // Pass 1: Per-core histogram + compact p_tiles[N, 2]
    for (int32_t cid = 0; cid < kCores; ++cid) {
        const int32_t p_start = cid * p_per_core;
        const int32_t p_end = std::min(p_start + p_per_core, n);
        for (int32_t s = p_start; s < p_end; ++s) {
            if (tri_id[static_cast<size_t>(s)] <= 0) continue;
            const auto sm = v04::sample_meta(lod[static_cast<size_t>(s)], p.levels);
            const float u = uv[static_cast<size_t>(s)];
            const float v = uv[static_cast<size_t>(n + s)];
            const bool need_l1 = (sm.l1 != sm.l0) && ((sm.t > 0.0f) || (sm.active != 0));

            for (int32_t which = 0; which < 2; ++which) {
                if (which == 1 && !need_l1) continue;
                const int32_t lv = (which == 0) ? sm.l0 : sm.l1;
                const auto& lm = p.meta[static_cast<size_t>(lv)];
                if (lm.is_coarse) continue;

                const float cx = u * static_cast<float>(lm.w) - 0.5f;
                const float cy = v * static_cast<float>(lm.h) - 0.5f;
                const int32_t x0 = v04::map_index(floor_f32(cx), lm.w, p.boundary);
                const int32_t y0 = v04::map_index(floor_f32(cy), lm.h, p.boundary);
                const int32_t tx0 = x0 / v04::kTileInterior;
                const int32_t ty0 = y0 / v04::kTileInterior;
                const int32_t tid = lm.fine_tile_base + ty0 * lm.ntx + tx0;

                p_tiles[static_cast<size_t>(s) * 2u + static_cast<size_t>(which)] = tid;
                counts[static_cast<size_t>(cid) * static_cast<size_t>(p.tiles_stride) + static_cast<size_t>(tid)] += 1u;
            }
        }
    }

    // Pass 2: Columnar prefix sum across cores
    std::vector<uint32_t> write_off(counts.size(), 0u);
    out.tile_off.assign(static_cast<size_t>(p.total_fine_tiles + 1), 0u);
    uint32_t global_cursor = 0;
    for (int32_t tid = 0; tid < p.total_fine_tiles; ++tid) {
        out.tile_off[static_cast<size_t>(tid)] = global_cursor;
        for (int32_t cid = 0; cid < kCores; ++cid) {
            const size_t idx = static_cast<size_t>(cid) * static_cast<size_t>(p.tiles_stride) + static_cast<size_t>(tid);
            write_off[idx] = global_cursor;
            global_cursor += counts[idx];
        }
    }
    out.tile_off[static_cast<size_t>(p.total_fine_tiles)] = global_cursor;
    out.bin_entries.assign(global_cursor, 0u);
    out.csr_u.assign(global_cursor, 0.0f);
    out.csr_v.assign(global_cursor, 0.0f);
    out.csr_lod.assign(global_cursor, 0.0f);

    // Pass 3: Scatter packed (which << 31) | pixel_id + (u, v, lod) payload into CSR
    for (int32_t cid = 0; cid < kCores; ++cid) {
        const int32_t p_start = cid * p_per_core;
        const int32_t p_end = std::min(p_start + p_per_core, n);
        std::vector<uint32_t> cursor(static_cast<size_t>(p.total_fine_tiles), 0u);
        for (int32_t tid = 0; tid < p.total_fine_tiles; ++tid) {
            cursor[static_cast<size_t>(tid)] =
                write_off[static_cast<size_t>(cid) * static_cast<size_t>(p.tiles_stride) + static_cast<size_t>(tid)];
        }
        for (int32_t s = p_start; s < p_end; ++s) {
            for (int32_t which = 0; which < 2; ++which) {
                const int32_t tid = p_tiles[static_cast<size_t>(s) * 2u + static_cast<size_t>(which)];
                if (tid < 0) continue;
                const uint32_t dst = cursor[static_cast<size_t>(tid)]++;
                out.bin_entries[dst] = v04::pack_entry(static_cast<uint32_t>(s), static_cast<uint32_t>(which));
                out.csr_u[dst] = uv[static_cast<size_t>(s)];
                out.csr_v[dst] = uv[static_cast<size_t>(n + s)];
                out.csr_lod[dst] = lod[static_cast<size_t>(s)];
            }
        }
    }
    return out;
}

// Shared bilinear helper over a 33x33 UB tile (for Mode A) or planar coarse UB buffer (for Mode B).
static std::vector<float> trilinear_v04_forward_cpu(
    const std::vector<float>& swizzled_pyr,
    const std::vector<float>& coarse_ub,
    const PostmanOutput& postman,
    const v04::Plan& p,
    const std::vector<float>& uv,
    const std::vector<float>& lod,
    const std::vector<int32_t>& tri_id) {
    const int32_t n = static_cast<int32_t>(lod.size());
    std::vector<float> out(static_cast<size_t>(3) * n, 0.0f);
    if (n == 0) return out;

    // Static two-slot sample buffers [2, 3, N] for Mode A -> Combine
    std::vector<float> slot_fwd(static_cast<size_t>(2) * 3u * n, 0.0f);

    // Stage 1: Mode A (Fine tasks via Shared Postman + CSR payload + 33x33 tile load)
    for (int32_t task_id = 0; task_id < p.total_fine_tasks; ++task_id) {
        const auto& tm = p.fine_tasks[static_cast<size_t>(task_id)];
        const int32_t tid = tm.tile_id;
        const uint32_t full_beg = postman.tile_off[static_cast<size_t>(tid)];
        const uint32_t full_end = postman.tile_off[static_cast<size_t>(tid + 1)];
        const uint32_t total_cnt = (full_end > full_beg) ? (full_end - full_beg) : 0u;
        const uint32_t sc = static_cast<uint32_t>(tm.split_count);
        const uint32_t si = static_cast<uint32_t>(tm.split_idx);
        const uint32_t beg = full_beg + (total_cnt * si) / sc;
        const uint32_t end = full_beg + (total_cnt * (si + 1u)) / sc;
        if (beg >= end) continue;

        const auto& ft = p.fine_tiles[static_cast<size_t>(tid)];
        const auto& lm = p.meta[static_cast<size_t>(ft.level)];
        const int32_t x_start = ft.tx * v04::kTileInterior;
        const int32_t y_start = ft.ty * v04::kTileInterior;

        // Single contiguous DataCopy into UB: [3, 1096]
        const float* tile_ub = swizzled_pyr.data() + static_cast<size_t>(tid) * static_cast<size_t>(v04::kTileTotalElems);

        for (uint32_t idx = beg; idx < end; ++idx) {
            const uint32_t packed = postman.bin_entries[idx];
            const int32_t s = static_cast<int32_t>(v04::entry_pixel(packed));
            const uint32_t which = v04::entry_which(packed);

            const float cx = postman.csr_u[idx] * static_cast<float>(lm.w) - 0.5f;
            const float cy = postman.csr_v[idx] * static_cast<float>(lm.h) - 0.5f;
            const int32_t ix0 = floor_f32(cx);
            const int32_t iy0 = floor_f32(cy);
            const float fx = cx - static_cast<float>(ix0);
            const float fy = cy - static_cast<float>(iy0);

            const int32_t x0 = v04::map_index(ix0, lm.w, p.boundary);
            const int32_t x1 = v04::map_index(ix0 + 1, lm.w, p.boundary);
            const int32_t y0 = v04::map_index(iy0, lm.h, p.boundary);
            const int32_t y1 = v04::map_index(iy0 + 1, lm.h, p.boundary);

            int32_t lx0 = 0, lx1 = 0, ly0 = 0, ly1 = 0;
            v04::tile_local_coords(x0, x1, y0, y1, x_start, y_start, &lx0, &lx1, &ly0, &ly1);

            const float w00 = (1.0f - fx) * (1.0f - fy);
            const float w10 = fx * (1.0f - fy);
            const float w01 = (1.0f - fx) * fy;
            const float w11 = fx * fy;

            const size_t o00 = static_cast<size_t>(ly0 * v04::kTileHalo + lx0);
            const size_t o10 = static_cast<size_t>(ly0 * v04::kTileHalo + lx1);
            const size_t o01 = static_cast<size_t>(ly1 * v04::kTileHalo + lx0);
            const size_t o11 = static_cast<size_t>(ly1 * v04::kTileHalo + lx1);

            for (int32_t c = 0; c < 3; ++c) {
                const float* ch = tile_ub + static_cast<size_t>(c) * static_cast<size_t>(v04::kTileChanStride);
                const float val = w00 * ch[o00] + w10 * ch[o10] + w01 * ch[o01] + w11 * ch[o11];
                slot_fwd[(static_cast<size_t>(which) * 3u + static_cast<size_t>(c)) * static_cast<size_t>(n) + static_cast<size_t>(s)] = val;
            }
        }
    }

    // Stage 2: Mode B (UB-resident coarse levels) + Combine
    for (int32_t s = 0; s < n; ++s) {
        if (tri_id[static_cast<size_t>(s)] <= 0) continue;
        const auto sm = v04::sample_meta(lod[static_cast<size_t>(s)], p.levels);
        const float u = uv[static_cast<size_t>(s)];
        const float v = uv[static_cast<size_t>(n + s)];

        auto sample_coarse = [&](int32_t lv, float b[3]) {
            const auto& lm = p.meta[static_cast<size_t>(lv)];
            const float cx = u * static_cast<float>(lm.w) - 0.5f;
            const float cy = v * static_cast<float>(lm.h) - 0.5f;
            const int32_t ix0 = floor_f32(cx);
            const int32_t iy0 = floor_f32(cy);
            const float fx = cx - static_cast<float>(ix0);
            const float fy = cy - static_cast<float>(iy0);
            const int32_t x0 = v04::map_index(ix0, lm.w, p.boundary);
            const int32_t x1 = v04::map_index(ix0 + 1, lm.w, p.boundary);
            const int32_t y0 = v04::map_index(iy0, lm.h, p.boundary);
            const int32_t y1 = v04::map_index(iy0 + 1, lm.h, p.boundary);
            const float w00 = (1.0f - fx) * (1.0f - fy);
            const float w10 = fx * (1.0f - fy);
            const float w01 = (1.0f - fx) * fy;
            const float w11 = fx * fy;
            for (int32_t c = 0; c < 3; ++c) {
                const int32_t cb = lm.coarse_offset + c * lm.plane;
                const float t00 = coarse_ub[static_cast<size_t>(cb + y0 * lm.w + x0)];
                const float t10 = coarse_ub[static_cast<size_t>(cb + y0 * lm.w + x1)];
                const float t01 = coarse_ub[static_cast<size_t>(cb + y1 * lm.w + x0)];
                const float t11 = coarse_ub[static_cast<size_t>(cb + y1 * lm.w + x1)];
                b[c] = w00 * t00 + w10 * t10 + w01 * t01 + w11 * t11;
            }
        };

        float b0[3] = {0.0f, 0.0f, 0.0f};
        if (p.meta[static_cast<size_t>(sm.l0)].is_coarse) {
            sample_coarse(sm.l0, b0);
        } else {
            for (int32_t c = 0; c < 3; ++c) {
                b0[c] = slot_fwd[static_cast<size_t>(c) * static_cast<size_t>(n) + static_cast<size_t>(s)];
            }
        }

        if (sm.t > 0.0f && sm.l1 != sm.l0) {
            float b1[3] = {0.0f, 0.0f, 0.0f};
            if (p.meta[static_cast<size_t>(sm.l1)].is_coarse) {
                sample_coarse(sm.l1, b1);
            } else {
                for (int32_t c = 0; c < 3; ++c) {
                    b1[c] = slot_fwd[(3u + static_cast<size_t>(c)) * static_cast<size_t>(n) + static_cast<size_t>(s)];
                }
            }
            const float omt = 1.0f - sm.t;
            for (int32_t c = 0; c < 3; ++c) {
                out[static_cast<size_t>(c * n + s)] = omt * b0[c] + sm.t * b1[c];
            }
        } else {
            for (int32_t c = 0; c < 3; ++c) {
                out[static_cast<size_t>(c * n + s)] = b0[c];
            }
        }
    }
    return out;
}

struct BackwardRes {
    std::vector<float> d_levels;
    std::vector<float> d_uv;
    std::vector<float> d_lod;
};

static BackwardRes trilinear_v04_backward_cpu(
    const std::vector<float>& swizzled_pyr,
    const std::vector<float>& coarse_ub,
    const PostmanOutput& postman,
    const v04::Plan& p,
    const std::vector<float>& uv,
    const std::vector<float>& lod,
    const std::vector<int32_t>& tri_id,
    const std::vector<float>& grad_out,
    bool with_lod) {
    const int32_t n = static_cast<int32_t>(lod.size());
    BackwardRes res;
    res.d_levels.assign(static_cast<size_t>(p.pyramid_elements), 0.0f);
    res.d_uv.assign(static_cast<size_t>(2 * n), 0.0f);
    res.d_lod.assign(static_cast<size_t>(n), 0.0f);
    if (n == 0) return res;

    std::vector<float> slot_duv(static_cast<size_t>(2) * 2u * n, 0.0f);  // [which, 2, N]
    std::vector<float> slot_dotb(static_cast<size_t>(2) * n, 0.0f);      // [which, N]
    std::vector<float> d_interior(static_cast<size_t>(p.total_fine_tasks) * 3u * v04::kTileInterior * v04::kTileInterior, 0.0f);
    std::vector<float> halo_grad(static_cast<size_t>(p.halo_grad_elements), 0.0f);

    // Stage 1: Mode A Backward (reuses Shared Postman CSR + payload + split-tile tasks)
    for (int32_t task_id = 0; task_id < p.total_fine_tasks; ++task_id) {
        const auto& tm = p.fine_tasks[static_cast<size_t>(task_id)];
        const int32_t tid = tm.tile_id;
        const uint32_t full_beg = postman.tile_off[static_cast<size_t>(tid)];
        const uint32_t full_end = postman.tile_off[static_cast<size_t>(tid + 1)];
        const uint32_t total_cnt = (full_end > full_beg) ? (full_end - full_beg) : 0u;
        const uint32_t sc = static_cast<uint32_t>(tm.split_count);
        const uint32_t si = static_cast<uint32_t>(tm.split_idx);
        const uint32_t beg = full_beg + (total_cnt * si) / sc;
        const uint32_t end = full_beg + (total_cnt * (si + 1u)) / sc;
        if (beg >= end) continue;

        const auto& ft = p.fine_tiles[static_cast<size_t>(tid)];
        const auto& lm = p.meta[static_cast<size_t>(ft.level)];
        const int32_t x_start = ft.tx * v04::kTileInterior;
        const int32_t y_start = ft.ty * v04::kTileInterior;
        const float* tile_ub = swizzled_pyr.data() + static_cast<size_t>(tid) * static_cast<size_t>(v04::kTileTotalElems);

        // 13 KB local_grad [3, 33, 33] in UB
        std::vector<float> local_grad(static_cast<size_t>(3 * v04::kTileHaloElems), 0.0f);

        for (uint32_t idx = beg; idx < end; ++idx) {
            const uint32_t packed = postman.bin_entries[idx];
            const int32_t s = static_cast<int32_t>(v04::entry_pixel(packed));
            const uint32_t which = v04::entry_which(packed);

            const auto sm = v04::sample_meta(postman.csr_lod[idx], p.levels);
            const float lw = (which == 0) ? (1.0f - sm.t) : sm.t;
            const bool lod_active = with_lod && (sm.active != 0);

            const float cx = postman.csr_u[idx] * static_cast<float>(lm.w) - 0.5f;
            const float cy = postman.csr_v[idx] * static_cast<float>(lm.h) - 0.5f;
            const int32_t ix0 = floor_f32(cx);
            const int32_t iy0 = floor_f32(cy);
            const float fx = cx - static_cast<float>(ix0);
            const float fy = cy - static_cast<float>(iy0);

            const int32_t x0 = v04::map_index(ix0, lm.w, p.boundary);
            const int32_t x1 = v04::map_index(ix0 + 1, lm.w, p.boundary);
            const int32_t y0 = v04::map_index(iy0, lm.h, p.boundary);
            const int32_t y1 = v04::map_index(iy0 + 1, lm.h, p.boundary);

            int32_t lx0 = 0, lx1 = 0, ly0 = 0, ly1 = 0;
            v04::tile_local_coords(x0, x1, y0, y1, x_start, y_start, &lx0, &lx1, &ly0, &ly1);

            const float w00 = (1.0f - fx) * (1.0f - fy);
            const float w10 = fx * (1.0f - fy);
            const float w01 = (1.0f - fx) * fy;
            const float w11 = fx * fy;

            const size_t o00 = static_cast<size_t>(ly0 * v04::kTileHalo + lx0);
            const size_t o10 = static_cast<size_t>(ly0 * v04::kTileHalo + lx1);
            const size_t o01 = static_cast<size_t>(ly1 * v04::kTileHalo + lx0);
            const size_t o11 = static_cast<size_t>(ly1 * v04::kTileHalo + lx1);

            float du = 0.0f;
            float dv = 0.0f;
            float dotb = 0.0f;

            for (int32_t c = 0; c < 3; ++c) {
                const float* ch = tile_ub + static_cast<size_t>(c) * static_cast<size_t>(v04::kTileChanStride);
                const float t00 = ch[o00];
                const float t10 = ch[o10];
                const float t01 = ch[o01];
                const float t11 = ch[o11];
                const float go = grad_out[static_cast<size_t>(c * n + s)];

                if (lod_active) {
                    const float val = w00 * t00 + w10 * t10 + w01 * t01 + w11 * t11;
                    dotb += go * val;
                }
                if (lw != 0.0f) {
                    const float g = go * lw;
                    du += g * static_cast<float>(lm.w) * ((1.0f - fy) * (t10 - t00) + fy * (t11 - t01));
                    dv += g * static_cast<float>(lm.h) * ((1.0f - fx) * (t01 - t00) + fx * (t11 - t10));

                    float* lg = local_grad.data() + static_cast<size_t>(c) * static_cast<size_t>(v04::kTileHaloElems);
                    lg[o00] += g * w00;
                    lg[o10] += g * w10;
                    lg[o01] += g * w01;
                    lg[o11] += g * w11;
                }
            }

            slot_duv[(static_cast<size_t>(which) * 2u + 0u) * static_cast<size_t>(n) + static_cast<size_t>(s)] = du;
            slot_duv[(static_cast<size_t>(which) * 2u + 1u) * static_cast<size_t>(n) + static_cast<size_t>(s)] = dv;
            if (lod_active) {
                slot_dotb[static_cast<size_t>(which) * static_cast<size_t>(n) + static_cast<size_t>(s)] = dotb;
            }
        }

        // Write interior [3, 32, 32] and 1-texel halo [3, 72] into split slot
        const size_t int_base = static_cast<size_t>(tm.slot_id) * 3u * v04::kTileInterior * v04::kTileInterior;
        const size_t halo_base = static_cast<size_t>(tm.slot_id) * static_cast<size_t>(v04::kHaloStripTotalElems);
        for (int32_t c = 0; c < 3; ++c) {
            const float* lg = local_grad.data() + static_cast<size_t>(c) * static_cast<size_t>(v04::kTileHaloElems);
            for (int32_t ly = 0; ly < ft.th; ++ly) {
                for (int32_t lx = 0; lx < ft.tw; ++lx) {
                    d_interior[int_base + static_cast<size_t>(c * v04::kTileInterior * v04::kTileInterior + ly * v04::kTileInterior + lx)] =
                        lg[static_cast<size_t>(ly * v04::kTileHalo + lx)];
                }
                // Right halo column (lx == ft.tw)
                halo_grad[halo_base + static_cast<size_t>(c * v04::kHaloStripPerChan + ly)] =
                    lg[static_cast<size_t>(ly * v04::kTileHalo + ft.tw)];
            }
            // Bottom halo row (ly == ft.th)
            for (int32_t lx = 0; lx < ft.tw; ++lx) {
                halo_grad[halo_base + static_cast<size_t>(c * v04::kHaloStripPerChan + 32 + lx)] =
                    lg[static_cast<size_t>(ft.th * v04::kTileHalo + lx)];
            }
            // Corner halo (lx == ft.tw, ly == ft.th)
            halo_grad[halo_base + static_cast<size_t>(c * v04::kHaloStripPerChan + 64)] =
                lg[static_cast<size_t>(ft.th * v04::kTileHalo + ft.tw)];
        }
    }

    // Stage 2: Deterministic Split-Tile Reduce + Halo Fold + Unpack to planar d_levels (zero GM atomics)
    for (int32_t tid = 0; tid < p.total_fine_tiles; ++tid) {
        const auto& ft = p.fine_tiles[static_cast<size_t>(tid)];
        const auto& lm = p.meta[static_cast<size_t>(ft.level)];
        const int32_t x_start = ft.tx * v04::kTileInterior;
        const int32_t y_start = ft.ty * v04::kTileInterior;

        for (int32_t c = 0; c < 3; ++c) {
            std::vector<float> out_tile(static_cast<size_t>(ft.th * ft.tw), 0.0f);
            for (int32_t sp = 0; sp < ft.split_count; ++sp) {
                const size_t int_base = static_cast<size_t>(ft.first_slot + sp) * 3u * v04::kTileInterior * v04::kTileInterior;
                for (int32_t ly = 0; ly < ft.th; ++ly) {
                    for (int32_t lx = 0; lx < ft.tw; ++lx) {
                        out_tile[static_cast<size_t>(ly * ft.tw + lx)] +=
                            d_interior[int_base + static_cast<size_t>(c * v04::kTileInterior * v04::kTileInterior + ly * v04::kTileInterior + lx)];
                    }
                }
            }
            if (ft.left_tile >= 0) {
                const auto& lft = p.fine_tiles[static_cast<size_t>(ft.left_tile)];
                for (int32_t sp = 0; sp < lft.split_count; ++sp) {
                    const size_t lb = static_cast<size_t>(lft.first_slot + sp) * static_cast<size_t>(v04::kHaloStripTotalElems) +
                                      static_cast<size_t>(c * v04::kHaloStripPerChan);
                    for (int32_t ly = 0; ly < ft.th; ++ly) {
                        out_tile[static_cast<size_t>(ly * ft.tw + 0)] += halo_grad[lb + static_cast<size_t>(ly)];
                    }
                }
            }
            if (ft.top_tile >= 0) {
                const auto& tft = p.fine_tiles[static_cast<size_t>(ft.top_tile)];
                for (int32_t sp = 0; sp < tft.split_count; ++sp) {
                    const size_t tb = static_cast<size_t>(tft.first_slot + sp) * static_cast<size_t>(v04::kHaloStripTotalElems) +
                                      static_cast<size_t>(c * v04::kHaloStripPerChan + 32);
                    for (int32_t lx = 0; lx < ft.tw; ++lx) {
                        out_tile[static_cast<size_t>(0 * ft.tw + lx)] += halo_grad[tb + static_cast<size_t>(lx)];
                    }
                }
            }
            if (ft.topleft_tile >= 0) {
                const auto& cft = p.fine_tiles[static_cast<size_t>(ft.topleft_tile)];
                for (int32_t sp = 0; sp < cft.split_count; ++sp) {
                    const size_t cb = static_cast<size_t>(cft.first_slot + sp) * static_cast<size_t>(v04::kHaloStripTotalElems) +
                                      static_cast<size_t>(c * v04::kHaloStripPerChan + 64);
                    out_tile[0] += halo_grad[cb];
                }
            }

            const size_t dst_c = static_cast<size_t>(lm.planar_offset + c * lm.plane);
            for (int32_t ly = 0; ly < ft.th; ++ly) {
                for (int32_t lx = 0; lx < ft.tw; ++lx) {
                    res.d_levels[dst_c + static_cast<size_t>((y_start + ly) * lm.w + (x_start + lx))] =
                        out_tile[static_cast<size_t>(ly * ft.tw + lx)];
                }
            }
        }
    }

    // Stage 3: Mode B (32-core parallel UB-resident coarse levels + deterministic reduction) + Combine
    constexpr int32_t kCores = 32;
    std::vector<float> partial_coarse(static_cast<size_t>(kCores) * static_cast<size_t>(p.coarse_elements), 0.0f);
    const int32_t p_per_core = (n + kCores - 1) / kCores;

    for (int32_t cid = 0; cid < kCores; ++cid) {
        const int32_t s_beg = cid * p_per_core;
        const int32_t s_end = std::min(s_beg + p_per_core, n);
        float* pc = partial_coarse.data() + static_cast<size_t>(cid) * static_cast<size_t>(p.coarse_elements);

        for (int32_t s = s_beg; s < s_end; ++s) {
            if (tri_id[static_cast<size_t>(s)] <= 0) continue;
            const auto sm = v04::sample_meta(lod[static_cast<size_t>(s)], p.levels);
            const bool lod_active = with_lod && (sm.active != 0);
            const bool need_l1 = (sm.t > 0.0f) || lod_active;
            const float u = uv[static_cast<size_t>(s)];
            const float v = uv[static_cast<size_t>(n + s)];

            for (int32_t which = 0; which < 2; ++which) {
                if (which == 1 && !need_l1) continue;
                const int32_t lv = (which == 0) ? sm.l0 : sm.l1;
                const auto& lm = p.meta[static_cast<size_t>(lv)];
                if (!lm.is_coarse) continue;

                const float lw = (which == 0) ? (1.0f - sm.t) : sm.t;
                const float cx = u * static_cast<float>(lm.w) - 0.5f;
                const float cy = v * static_cast<float>(lm.h) - 0.5f;
                const int32_t ix0 = floor_f32(cx);
                const int32_t iy0 = floor_f32(cy);
                const float fx = cx - static_cast<float>(ix0);
                const float fy = cy - static_cast<float>(iy0);

                const int32_t x0 = v04::map_index(ix0, lm.w, p.boundary);
                const int32_t x1 = v04::map_index(ix0 + 1, lm.w, p.boundary);
                const int32_t y0 = v04::map_index(iy0, lm.h, p.boundary);
                const int32_t y1 = v04::map_index(iy0 + 1, lm.h, p.boundary);

                const float w00 = (1.0f - fx) * (1.0f - fy);
                const float w10 = fx * (1.0f - fy);
                const float w01 = (1.0f - fx) * fy;
                const float w11 = fx * fy;

                float du = 0.0f;
                float dv = 0.0f;
                float dotb = 0.0f;

                for (int32_t c = 0; c < 3; ++c) {
                    const int32_t cb = lm.coarse_offset + c * lm.plane;
                    const float t00 = coarse_ub[static_cast<size_t>(cb + y0 * lm.w + x0)];
                    const float t10 = coarse_ub[static_cast<size_t>(cb + y0 * lm.w + x1)];
                    const float t01 = coarse_ub[static_cast<size_t>(cb + y1 * lm.w + x0)];
                    const float t11 = coarse_ub[static_cast<size_t>(cb + y1 * lm.w + x1)];
                    const float go = grad_out[static_cast<size_t>(c * n + s)];

                    if (lod_active) {
                        const float val = w00 * t00 + w10 * t10 + w01 * t01 + w11 * t11;
                        dotb += go * val;
                    }
                    if (lw != 0.0f) {
                        const float g = go * lw;
                        du += g * static_cast<float>(lm.w) * ((1.0f - fy) * (t10 - t00) + fy * (t11 - t01));
                        dv += g * static_cast<float>(lm.h) * ((1.0f - fx) * (t01 - t00) + fx * (t11 - t10));

                        pc[cb + y0 * lm.w + x0] += g * w00;
                        pc[cb + y0 * lm.w + x1] += g * w10;
                        pc[cb + y1 * lm.w + x0] += g * w01;
                        pc[cb + y1 * lm.w + x1] += g * w11;
                    }
                }

                slot_duv[(static_cast<size_t>(which) * 2u + 0u) * static_cast<size_t>(n) + static_cast<size_t>(s)] = du;
                slot_duv[(static_cast<size_t>(which) * 2u + 1u) * static_cast<size_t>(n) + static_cast<size_t>(s)] = dv;
                if (lod_active) {
                    slot_dotb[static_cast<size_t>(which) * static_cast<size_t>(n) + static_cast<size_t>(s)] = dotb;
                }
            }
        }
    }

    // Deterministic reduction of partial_coarse[0..31] into planar d_levels
    for (int32_t l = p.coarse_start_level; l < p.levels; ++l) {
        const auto& lm = p.meta[static_cast<size_t>(l)];
        for (int32_t i = 0; i < lm.elements; ++i) {
            float acc = 0.0f;
            for (int32_t cid = 0; cid < kCores; ++cid) {
                acc += partial_coarse[static_cast<size_t>(cid) * static_cast<size_t>(p.coarse_elements) +
                                      static_cast<size_t>(lm.coarse_offset + i)];
            }
            res.d_levels[static_cast<size_t>(lm.planar_offset + i)] = acc;
        }
    }

    // Final combine of d_uv and d_lod across slots 0 and 1
    for (int32_t s = 0; s < n; ++s) {
        if (tri_id[static_cast<size_t>(s)] <= 0) continue;
        res.d_uv[static_cast<size_t>(s)] =
            slot_duv[0u * static_cast<size_t>(n) + static_cast<size_t>(s)] +
            slot_duv[2u * static_cast<size_t>(n) + static_cast<size_t>(s)];
        res.d_uv[static_cast<size_t>(n + s)] =
            slot_duv[1u * static_cast<size_t>(n) + static_cast<size_t>(s)] +
            slot_duv[3u * static_cast<size_t>(n) + static_cast<size_t>(s)];
        if (with_lod) {
            const auto sm = v04::sample_meta(lod[static_cast<size_t>(s)], p.levels);
            if (sm.active != 0) {
                res.d_lod[static_cast<size_t>(s)] =
                    slot_dotb[1u * static_cast<size_t>(n) + static_cast<size_t>(s)] -
                    slot_dotb[0u * static_cast<size_t>(n) + static_cast<size_t>(s)];
            }
        }
    }
    return res;
}

// ---------------------------------------------------------------------------
// Independent naive FP64 oracle for tile-boundary verification
// ---------------------------------------------------------------------------
static void trilinear_fp64_oracle(
    const std::vector<float>& planar_pyr,
    const v04::Plan& p,
    const std::vector<float>& uv,
    const std::vector<float>& lod,
    const std::vector<int32_t>& tri_id,
    const std::vector<float>& grad_out,
    bool with_lod,
    std::vector<double>* out_f64,
    std::vector<double>* d_levels_f64,
    std::vector<double>* d_uv_f64,
    std::vector<double>* d_lod_f64) {
    const int32_t n = static_cast<int32_t>(lod.size());
    out_f64->assign(static_cast<size_t>(3 * n), 0.0);
    d_levels_f64->assign(static_cast<size_t>(p.pyramid_elements), 0.0);
    d_uv_f64->assign(static_cast<size_t>(2 * n), 0.0);
    d_lod_f64->assign(static_cast<size_t>(n), 0.0);

    for (int32_t s = 0; s < n; ++s) {
        if (tri_id[static_cast<size_t>(s)] <= 0) continue;
        const double l_val = static_cast<double>(lod[static_cast<size_t>(s)]);
        const double last = static_cast<double>(p.levels - 1);
        const double eff = std::min(std::max(l_val, 0.0), last);
        const int32_t l0 = std::min(static_cast<int32_t>(std::floor(eff)), p.levels - 1);
        const int32_t l1 = std::min(l0 + 1, p.levels - 1);
        const double t = eff - static_cast<double>(l0);
        const bool lod_active = with_lod && (l_val >= 0.0) && (l_val < last);

        const double u = static_cast<double>(uv[static_cast<size_t>(s)]);
        const double v = static_cast<double>(uv[static_cast<size_t>(n + s)]);

        double b[2][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
        double du = 0.0, dv = 0.0;

        for (int32_t which = 0; which < 2; ++which) {
            if (which == 1 && !(t > 0.0 || lod_active)) continue;
            const int32_t lv = (which == 0) ? l0 : l1;
            const auto& lm = p.meta[static_cast<size_t>(lv)];
            // Use the exact FP32 floor cell so half-texel boundary points (e.g. 31.5/W)
            // evaluate the same bilinear cell as FP32 without artificial floor flips.
            const float cxf = static_cast<float>(u) * static_cast<float>(lm.w) - 0.5f;
            const float cyf = static_cast<float>(v) * static_cast<float>(lm.h) - 0.5f;
            const int32_t ix0 = floor_f32(cxf);
            const int32_t iy0 = floor_f32(cyf);
            const double fx = static_cast<double>(cxf - static_cast<float>(ix0));
            const double fy = static_cast<double>(cyf - static_cast<float>(iy0));

            const int32_t x0 = v04::map_index(ix0, lm.w, p.boundary);
            const int32_t x1 = v04::map_index(ix0 + 1, lm.w, p.boundary);
            const int32_t y0 = v04::map_index(iy0, lm.h, p.boundary);
            const int32_t y1 = v04::map_index(iy0 + 1, lm.h, p.boundary);

            const double w00 = (1.0 - fx) * (1.0 - fy);
            const double w10 = fx * (1.0 - fy);
            const double w01 = (1.0 - fx) * fy;
            const double w11 = fx * fy;
            const double lw = (which == 0) ? (1.0 - t) : t;

            for (int32_t c = 0; c < 3; ++c) {
                const int32_t cb = lm.planar_offset + c * lm.plane;
                const double t00 = static_cast<double>(planar_pyr[static_cast<size_t>(cb + y0 * lm.w + x0)]);
                const double t10 = static_cast<double>(planar_pyr[static_cast<size_t>(cb + y0 * lm.w + x1)]);
                const double t01 = static_cast<double>(planar_pyr[static_cast<size_t>(cb + y1 * lm.w + x0)]);
                const double t11 = static_cast<double>(planar_pyr[static_cast<size_t>(cb + y1 * lm.w + x1)]);
                b[which][c] = w00 * t00 + w10 * t10 + w01 * t01 + w11 * t11;

                const double go = static_cast<double>(grad_out[static_cast<size_t>(c * n + s)]);
                if (lw != 0.0) {
                    const double g = go * lw;
                    du += g * static_cast<double>(lm.w) * ((1.0 - fy) * (t10 - t00) + fy * (t11 - t01));
                    dv += g * static_cast<double>(lm.h) * ((1.0 - fx) * (t01 - t00) + fx * (t11 - t10));
                    (*d_levels_f64)[static_cast<size_t>(cb + y0 * lm.w + x0)] += g * w00;
                    (*d_levels_f64)[static_cast<size_t>(cb + y0 * lm.w + x1)] += g * w10;
                    (*d_levels_f64)[static_cast<size_t>(cb + y1 * lm.w + x0)] += g * w01;
                    (*d_levels_f64)[static_cast<size_t>(cb + y1 * lm.w + x1)] += g * w11;
                }
            }
        }
        for (int32_t c = 0; c < 3; ++c) {
            (*out_f64)[static_cast<size_t>(c * n + s)] = (1.0 - t) * b[0][c] + t * b[1][c];
        }
        (*d_uv_f64)[static_cast<size_t>(s)] = du;
        (*d_uv_f64)[static_cast<size_t>(n + s)] = dv;
        if (lod_active) {
            double dl = 0.0;
            for (int32_t c = 0; c < 3; ++c) {
                dl += static_cast<double>(grad_out[static_cast<size_t>(c * n + s)]) * (b[1][c] - b[0][c]);
            }
            (*d_lod_f64)[static_cast<size_t>(s)] = dl;
        }
    }
}

// ---------------------------------------------------------------------------
// Test Suites
// ---------------------------------------------------------------------------
static void test_planner_and_ub_budgets() {
    // 512x512 x 8 views = 2,097,152 pixels (v0.4.0 primary multi-view target)
    const auto r512 = v04::plan(512, 512, 8ull * 512ull * 512ull, v04::kWrap);
    check(r512.ok(), "512x512x8 plan ok");
    const auto& p = r512.plan;
    check(p.levels == 10, "512x512 has 10 mip levels");
    // Levels 3..9 (64x64 down to 1x1) = 65,568 B <= 80 KB; level 2 (128x128) = 196,608 B -> > 80 KB
    check(p.coarse_start_level == 3, "512x512 coarse_start_level == 3 under 80 KB budget");
    // Fine tiles: 16*16 (256) + 8*8 (64) + 4*4 (16) = 336
    // Split tasks: 256*1 + 64*1 + 16*2 = 352
    check(p.total_fine_tiles == 336, "512x512 total_fine_tiles == 336");
    check(p.total_fine_tasks == 352, "512x512 total_fine_tasks == 352 (128x128 split=2)");
    check(p.tiles_stride == 336, "336 already aligned to multiple of 8");
    check(p.scatter_passes == 1, "512x512 scatter fits in 1 pass");
    check(p.coarse_elements == 16392, "coarse_elements == 16392 (65,568 B)");
    check(p.max_fine_entries == 2ull * 2097152ull, "max_fine_entries == 2 * N");
    check(p.temporal_plan.valid && p.temporal_plan.plan_version == 1, "temporal plan descriptor valid");

    // 1024x1024 and 2048x2048 planning checks
    const auto r1024 = v04::plan(1024, 1024, 1024ull * 1024ull, v04::kClamp);
    check(r1024.ok() && r1024.plan.total_fine_tiles == 1360 && r1024.plan.scatter_passes == 2,
          "1024x1024 uses 1360 fine tiles / 2 scatter passes");

    const auto r2048 = v04::plan(2048, 2048, 1024ull, v04::kWrap);
    check(r2048.ok() && r2048.plan.total_fine_tiles == 5456 && r2048.plan.scatter_passes == 6,
          "2048x2048 uses 5456 fine tiles / 6 scatter passes");

    // Verify packed entry round-trip
    const uint32_t e0 = v04::pack_entry(1234567u, 0u);
    const uint32_t e1 = v04::pack_entry(2097151u, 1u);
    check(v04::entry_pixel(e0) == 1234567u && v04::entry_which(e0) == 0u, "pack_entry slot 0");
    check(v04::entry_pixel(e1) == 2097151u && v04::entry_which(e1) == 1u, "pack_entry slot 1");

    // Fail-closed invalid & overflow checks
    check(!v04::plan(0, 512, 16).ok(), "reject h=0");
    check(!v04::plan(512, 512, 16, 99).ok(), "reject invalid boundary");
    v04::Limits tight;
    tight.max_binned_tiles = 100;
    check(!v04::plan(512, 512, 16, v04::kWrap, tight).ok(), "reject exceeding max_binned_tiles");
    check(!v04::plan(512, 512, (1ull << 30)).ok(), "reject exceeding interleaved CSR sample count");

    // Verify neighbor metadata on 65x67 WRAP vs CLAMP (explicit 16 KB coarse budget so level 0 stays fine)
    v04::Limits npot_lim;
    npot_lim.coarse_budget_bytes = 16384ull;
    const auto r_npot = v04::plan(65, 67, 16, v04::kWrap, npot_lim);
    check(r_npot.ok() && r_npot.plan.coarse_start_level >= 1 && !r_npot.plan.fine_tiles.empty(), "65x67 plan ok");
    const auto& ft0 = r_npot.plan.fine_tiles[0];  // level 0, tx=0, ty=0, ntx=3, nty=3
    check(ft0.tw == 32 && ft0.th == 32 && ft0.left_tile == 2 && ft0.top_tile == 6 && ft0.topleft_tile == 8,
          "WRAP (0,0) neighbors wrap around 3x3 fine grid");

    const auto r_npot_c = v04::plan(65, 67, 16, v04::kClamp, npot_lim);
    check(r_npot_c.ok() && !r_npot_c.plan.fine_tiles.empty(), "65x67 clamp plan ok");
    const auto& ft0_c = r_npot_c.plan.fine_tiles[0];
    check(ft0_c.left_tile == -1 && ft0_c.top_tile == -1 && ft0_c.topleft_tile == -1,
          "CLAMP (0,0) has no left/top neighbors");
}

static void test_all_13_reference_vectors() {
    const char* vec_env = std::getenv("ASCEND_DIFFRAST_VECTORS_DIR");
    const std::string vec_dir = vec_env ? vec_env : "../../research/reference/mipmap/vectors";
    const std::string manifest_txt = read_file(vec_dir + "/vectors_manifest.json");
    if (manifest_txt.empty()) {
        std::printf("SKIP reference vectors: %s/vectors_manifest.json not found "
                    "(set ASCEND_DIFFRAST_VECTORS_DIR)\n", vec_dir.c_str());
        return;
    }

    JsonParser mp{manifest_txt};
    const JsonVal manifest = mp.parse();
    const auto& items = manifest.obj.at("vectors").arr;
    check(items.size() == 13, "13 vectors in manifest");

    const uint64_t budgets[3] = {v04::kDefaultCoarseBudgetBytes, 0ull, 128ull};
    const char* budget_names[3] = {"default_80KB_modeB", "forced_0B_100pct_modeA", "mixed_128B_modeAB"};

    for (int bi = 0; bi < 3; ++bi) {
        v04::Limits lim;
        lim.coarse_budget_bytes = budgets[bi];

        double worst_fwd = 0.0;
        double worst_bwd_abs = 0.0;
        double worst_bwd_rel = 0.0;

        for (const auto& item : items) {
            const std::string name = item.obj.at("name").str;
            const std::string file = item.obj.at("file").str;
            const std::string txt = read_file(vec_dir + "/" + file);
            check(!txt.empty(), "vector file readable: " + file);
            if (txt.empty()) continue;

            JsonParser vp{txt};
            const JsonVal vec = vp.parse();
            const auto& shape = vec.obj.at("texture").obj.at("shape").arr;
            const int32_t H = static_cast<int32_t>(shape[1].num);
            const int32_t W = static_cast<int32_t>(shape[2].num);
            const int32_t boundary = (vec.obj.at("boundary").str == "wrap") ? v04::kWrap : v04::kClamp;
            const std::string mode = vec.obj.at("mode").str;

            std::vector<double> tex_d, uv_d, lod_d, cov_d;
            flatten_nums(vec.obj.at("texture").obj.at("data"), tex_d);
            flatten_nums(vec.obj.at("uv"), uv_d);
            flatten_nums(vec.obj.at("lod"), lod_d);
            flatten_nums(vec.obj.at("coverage"), cov_d);

            std::vector<float> tex_f(tex_d.size()), uv_f(uv_d.size()), lod_f(lod_d.size());
            std::vector<int32_t> cov_i(cov_d.size());
            for (size_t i = 0; i < tex_d.size(); ++i) tex_f[i] = static_cast<float>(tex_d[i]);
            for (size_t i = 0; i < uv_d.size(); ++i) uv_f[i] = static_cast<float>(uv_d[i]);
            for (size_t i = 0; i < lod_d.size(); ++i) lod_f[i] = static_cast<float>(lod_d[i]);
            for (size_t i = 0; i < cov_d.size(); ++i) cov_i[i] = static_cast<int32_t>(cov_d[i]);

            const auto pres = v04::plan(H, W, lod_f.size(), boundary, lim);
            check(pres.ok(), "v04 plan ok for vector " + name);
            const auto& p = pres.plan;

            const auto pyr = build_packed_pyramid_fp32(tex_f, p);
            const auto swz = pack_swizzled_fine_levels_cpu(pyr, p);
            const auto coarse = extract_coarse_resident_cpu(pyr, p);
            const auto postman = shared_postman_build_cpu(p, uv_f, lod_f, cov_i);

            const auto& exp = vec.obj.at("expected").obj;
            const auto out = trilinear_v04_forward_cpu(swz, coarse, postman, p, uv_f, lod_f, cov_i);
            std::vector<double> exp_out;
            flatten_nums(exp.at("out"), exp_out);
            check(out.size() == exp_out.size(), name + " out size");
            for (size_t i = 0; i < out.size(); ++i) {
                const double err = std::fabs(static_cast<double>(out[i]) - exp_out[i]);
                worst_fwd = std::max(worst_fwd, err);
                check(err <= 1e-5, name + " forward L_inf <= 1e-5 (" + budget_names[bi] + ")");
            }

            if (mode != "inference") {
                std::vector<double> grad_d;
                flatten_nums(vec.obj.at("grad_out"), grad_d);
                std::vector<float> grad_f(grad_d.size());
                for (size_t i = 0; i < grad_d.size(); ++i) grad_f[i] = static_cast<float>(grad_d[i]);

                const bool with_lod = (mode == "backward_lod");
                const auto bwd = trilinear_v04_backward_cpu(swz, coarse, postman, p, uv_f, lod_f, cov_i, grad_f, with_lod);
                const auto d_base = pullback_packed_pyramid_fp32(bwd.d_levels, p);

                auto check_grad_vec = [&](const std::vector<float>& got, const std::vector<double>& want, const std::string& label) {
                    check(got.size() == want.size(), label + " size");
                    for (size_t i = 0; i < got.size(); ++i) {
                        const double ae = std::fabs(static_cast<double>(got[i]) - want[i]);
                        const double aw = std::fabs(want[i]);
                        worst_bwd_abs = std::max(worst_bwd_abs, ae);
                        if (aw > 1e-6) {
                            const double re = ae / aw;
                            worst_bwd_rel = std::max(worst_bwd_rel, re);
                            check(re <= 1e-4, label + " rtol <= 1e-4 (" + budget_names[bi] + ")");
                        } else {
                            check(ae <= 1e-6, label + " atol <= 1e-6 (" + budget_names[bi] + ")");
                        }
                    }
                };

                const auto& exp_d_levels = exp.at("d_levels").arr;
                for (int32_t l = 0; l < p.levels; ++l) {
                    std::vector<double> edl;
                    flatten_nums(exp_d_levels[static_cast<size_t>(l)], edl);
                    const auto& lm = p.meta[static_cast<size_t>(l)];
                    std::vector<float> got_l(bwd.d_levels.begin() + lm.planar_offset,
                                             bwd.d_levels.begin() + lm.planar_offset + lm.elements);
                    check_grad_vec(got_l, edl, name + " d_levels[" + std::to_string(l) + "]");
                }

                std::vector<double> exp_dbase, exp_duv, exp_dlod;
                flatten_nums(exp.at("d_base"), exp_dbase);
                flatten_nums(exp.at("d_uv"), exp_duv);
                check_grad_vec(d_base, exp_dbase, name + " d_base");
                check_grad_vec(bwd.d_uv, exp_duv, name + " d_uv");

                if (with_lod) {
                    flatten_nums(exp.at("d_lod"), exp_dlod);
                    check_grad_vec(bwd.d_lod, exp_dlod, name + " d_lod");
                }
            }
        }

        std::printf("V04_VECTORS_13_OK [%s]: worst_fwd=%.3e worst_bwd_abs=%.3e worst_bwd_rel=%.3e\n",
                    budget_names[bi], worst_fwd, worst_bwd_abs, worst_bwd_rel);
    }
}

static uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

static void test_tile_boundaries_and_adjoint() {
    const std::vector<std::pair<int32_t, int32_t>> sizes = {
        {1, 1}, {1, 35}, {35, 1}, {33, 33}, {64, 64}, {65, 67}, {96, 95}, {128, 128},
    };
    const uint64_t budgets[2] = {v04::kDefaultCoarseBudgetBytes, 0ull};
    uint32_t state = 0x56340004u;
    double worst_fwd = 0.0;
    double worst_bwd_abs = 0.0;
    double worst_bwd_rel = 0.0;
    int total_cases = 0;

    for (const auto& sz : sizes) {
        const int32_t H = sz.first;
        const int32_t W = sz.second;
        for (int32_t boundary : {v04::kWrap, v04::kClamp}) {
            for (uint64_t budget : budgets) {
                // Craft samples hitting tile boundaries (31 -> 32, 63 -> 64), WRAP seams (W-1 -> 0),
                // negative CLAMP (-0.25/W), >1 CLAMP, LOD == 0, LOD across coarse_start_level, and random points.
                std::vector<float> u_pts = {
                    31.5f / W, 31.99f / W, 32.0f / W, 32.25f / W,
                    (static_cast<float>(W) - 0.25f) / W, -0.25f / W, 0.0f, 1.0f,
                    63.75f / W, 64.0f / W, 0.5f / W, 1.25f,
                };
                std::vector<float> v_pts = {
                    31.5f / H, 32.0f / H, 31.75f / H, 32.1f / H,
                    (static_cast<float>(H) - 0.25f) / H, -0.25f / H, 0.0f, 1.0f,
                    63.75f / H, 64.0f / H, 0.5f / H, 1.25f,
                };
                const int32_t N = 64;
                v04::Limits lim;
                lim.coarse_budget_bytes = budget;
                const auto pres = v04::plan(H, W, static_cast<uint64_t>(N), boundary, lim);
                check(pres.ok(), "tile boundary plan ok");
                const auto& p = pres.plan;

                std::vector<float> base(static_cast<size_t>(3 * H * W));
                for (float& x : base) {
                    x = static_cast<float>(static_cast<int32_t>(lcg(state) % 2001) - 1000) / 1000.0f;
                }

                std::vector<float> uv(static_cast<size_t>(2 * N));
                std::vector<float> lod(static_cast<size_t>(N));
                std::vector<int32_t> cov(static_cast<size_t>(N));
                std::vector<float> grad_out(static_cast<size_t>(3 * N));
                for (int32_t s = 0; s < N; ++s) {
                    if (s < static_cast<int32_t>(u_pts.size())) {
                        uv[static_cast<size_t>(s)] = u_pts[static_cast<size_t>(s)];
                        uv[static_cast<size_t>(N + s)] = v_pts[static_cast<size_t>(s)];
                        lod[static_cast<size_t>(s)] = (s % 3 == 0) ? 0.0f : ((s % 3 == 1) ? 0.37f : 1.6f);
                    } else {
                        uv[static_cast<size_t>(s)] = static_cast<float>(static_cast<int32_t>(lcg(state) % 2400) - 200) / 1000.0f;
                        uv[static_cast<size_t>(N + s)] = static_cast<float>(static_cast<int32_t>(lcg(state) % 2400) - 200) / 1000.0f;
                        lod[static_cast<size_t>(s)] = static_cast<float>(static_cast<int32_t>(lcg(state) % 600) - 100) / 100.0f;
                    }
                    cov[static_cast<size_t>(s)] = (s == N - 1) ? 0 : 1;
                }
                // Cross coarse_start_level boundary explicitly when coarse levels exist
                if (p.coarse_start_level > 0 && p.coarse_start_level < p.levels) {
                    lod[1] = static_cast<float>(p.coarse_start_level) - 0.35f;
                }
                for (float& g : grad_out) {
                    g = static_cast<float>(static_cast<int32_t>(lcg(state) % 2001) - 1000) / 1000.0f;
                }

                const auto pyr = build_packed_pyramid_fp32(base, p);
                const auto swz = pack_swizzled_fine_levels_cpu(pyr, p);
                const auto coarse = extract_coarse_resident_cpu(pyr, p);
                const auto postman = shared_postman_build_cpu(p, uv, lod, cov);

                const auto out = trilinear_v04_forward_cpu(swz, coarse, postman, p, uv, lod, cov);
                const auto bwd = trilinear_v04_backward_cpu(swz, coarse, postman, p, uv, lod, cov, grad_out, true);
                const auto d_base = pullback_packed_pyramid_fp32(bwd.d_levels, p);

                std::vector<double> exp_out, exp_dlvl, exp_duv, exp_dlod;
                trilinear_fp64_oracle(pyr, p, uv, lod, cov, grad_out, true, &exp_out, &exp_dlvl, &exp_duv, &exp_dlod);

                for (size_t i = 0; i < out.size(); ++i) {
                    const double err = std::fabs(static_cast<double>(out[i]) - exp_out[i]);
                    worst_fwd = std::max(worst_fwd, err);
                    check(err <= 1e-5, "boundary oracle fwd <= 1e-5");
                }
                auto check_bwd = [&](const std::vector<float>& got, const std::vector<double>& want, const char* what) {
                    for (size_t i = 0; i < got.size(); ++i) {
                        const double ae = std::fabs(static_cast<double>(got[i]) - want[i]);
                        const double aw = std::fabs(want[i]);
                        worst_bwd_abs = std::max(worst_bwd_abs, ae);
                        if (aw > 1e-6) {
                            worst_bwd_rel = std::max(worst_bwd_rel, ae / aw);
                        }
                        check(ae <= 1e-6 + 1e-4 * aw, std::string(what) + " allclose(rtol=1e-4, atol=1e-6)");
                    }
                };
                check_bwd(bwd.d_levels, exp_dlvl, "boundary d_levels");
                check_bwd(bwd.d_uv, exp_duv, "boundary d_uv");
                check_bwd(bwd.d_lod, exp_dlod, "boundary d_lod");

                // Uncovered pixel invariance
                for (int32_t c = 0; c < 3; ++c) {
                    check(out[static_cast<size_t>(c * N + (N - 1))] == 0.0f, "uncovered out == 0");
                }
                check(bwd.d_uv[static_cast<size_t>(N - 1)] == 0.0f &&
                      bwd.d_uv[static_cast<size_t>(2 * N - 1)] == 0.0f &&
                      bwd.d_lod[static_cast<size_t>(N - 1)] == 0.0f,
                      "uncovered grads == 0");

                // Linear adjoint identity <g, T(base)> = <T^T(g), base>
                double lhs = 0.0, rhs = 0.0;
                for (size_t i = 0; i < out.size(); ++i) lhs += static_cast<double>(grad_out[i]) * static_cast<double>(out[i]);
                for (size_t i = 0; i < base.size(); ++i) rhs += static_cast<double>(d_base[i]) * static_cast<double>(base[i]);
                const double scale = std::max(1.0, std::max(std::fabs(lhs), std::fabs(rhs)));
                check(std::fabs(lhs - rhs) <= 2e-5 * scale, "v04 adjoint identity");
                ++total_cases;
            }
        }
    }
    std::printf("V04_TILE_BOUNDARIES_OK (%d configs): worst_fwd=%.3e worst_bwd_abs=%.3e worst_bwd_rel=%.3e\n",
                total_cases, worst_fwd, worst_bwd_abs, worst_bwd_rel);
}

static void test_temporal_plan_reuse() {
    const int32_t H = 65, W = 67, N = 128;
    const auto pres = v04::plan(H, W, static_cast<uint64_t>(N), v04::kWrap);
    check(pres.ok(), "temporal reuse plan ok");
    const auto& p = pres.plan;

    uint32_t state = 0x12345678u;
    std::vector<float> base_a(static_cast<size_t>(3 * H * W));
    std::vector<float> base_b(static_cast<size_t>(3 * H * W));
    for (float& x : base_a) x = static_cast<float>(static_cast<int32_t>(lcg(state) % 2001) - 1000) / 1000.0f;
    for (float& x : base_b) x = static_cast<float>(static_cast<int32_t>(lcg(state) % 2001) - 1000) / 1000.0f;

    std::vector<float> uv(static_cast<size_t>(2 * N)), lod(static_cast<size_t>(N)), grad_out(static_cast<size_t>(3 * N));
    std::vector<int32_t> cov(static_cast<size_t>(N), 1);
    for (int32_t s = 0; s < N; ++s) {
        uv[static_cast<size_t>(s)] = static_cast<float>(s) / static_cast<float>(N);
        uv[static_cast<size_t>(N + s)] = static_cast<float>((s * 7) % N) / static_cast<float>(N);
        lod[static_cast<size_t>(s)] = static_cast<float>(s % 4) * 0.6f;
    }
    for (float& g : grad_out) g = static_cast<float>(static_cast<int32_t>(lcg(state) % 2001) - 1000) / 1000.0f;

    // Step 1: Build Postman plan once for fixed geometry (uv, lod, cov)
    const auto cached_postman = shared_postman_build_cpu(p, uv, lod, cov);

    // Step 2: Update texture to base_b and REUSE cached_postman vs fresh postman
    const auto pyr_b = build_packed_pyramid_fp32(base_b, p);
    const auto swz_b = pack_swizzled_fine_levels_cpu(pyr_b, p);
    const auto coarse_b = extract_coarse_resident_cpu(pyr_b, p);

    const auto out_reused = trilinear_v04_forward_cpu(swz_b, coarse_b, cached_postman, p, uv, lod, cov);
    const auto bwd_reused = trilinear_v04_backward_cpu(swz_b, coarse_b, cached_postman, p, uv, lod, cov, grad_out, true);

    const auto fresh_postman = shared_postman_build_cpu(p, uv, lod, cov);
    const auto out_fresh = trilinear_v04_forward_cpu(swz_b, coarse_b, fresh_postman, p, uv, lod, cov);
    const auto bwd_fresh = trilinear_v04_backward_cpu(swz_b, coarse_b, fresh_postman, p, uv, lod, cov, grad_out, true);

    check(out_reused == out_fresh, "temporal reuse forward bit-identical");
    check(bwd_reused.d_levels == bwd_fresh.d_levels, "temporal reuse d_levels bit-identical");
    check(bwd_reused.d_uv == bwd_fresh.d_uv, "temporal reuse d_uv bit-identical");
    check(bwd_reused.d_lod == bwd_fresh.d_lod, "temporal reuse d_lod bit-identical");
    std::printf("V04_TEMPORAL_REUSE_OK\n");
}

int main() {
    test_planner_and_ub_budgets();
    test_all_13_reference_vectors();
    test_tile_boundaries_and_adjoint();
    test_temporal_plan_reuse();
    if (failures != 0) {
        std::fprintf(stderr, "TRILINEAR_V04_PLAN_TESTS_FAILED: %d\n", failures);
        return 1;
    }
    std::printf("TRILINEAR_V04_PLAN_TESTS_OK\n");
    return 0;
}
