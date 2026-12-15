// Host-only deterministic tests for V03-NATIVE-03 trilinear sampling.
//
// This test does not link CANN and does not run on an NPU. It verifies:
//   1. Packed pyramid planning (512B alignment, tile metadata, limits/overflow).
//   2. LOD / uv_da edge cases (rho^2 == 0, lod < 0, lod == 0, lod >= L-1, 1x1).
//   3. Exact FP32 simulation of the forward and 5-pass lock-free 32x32
//      texel-tile backward against ALL 13 portable reference vectors in
//      research/reference/mipmap/vectors/.
//   4. Adjoint identity <g, J v> = <J^T g, v> across POT, NPOT, 1xN, Nx1, 1x1,
//      WRAP=0, CLAMP=1, partial/empty coverage and incomplete tiles.

#include <cstdio>
#include <cstdlib>
#include "../mipmap_plan.h"
#include "../trilinear_plan.h"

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
namespace tri = ascend_diffrast::trilinear;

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
        ++pos;  // '"'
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
        // number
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

// ---------------------------------------------------------------------------
// Host FP32 simulation matching the Ascend C kernels identically
// ---------------------------------------------------------------------------
static int32_t floor_f32(float x) {
    int32_t i = static_cast<int32_t>(x);
    if (static_cast<float>(i) > x) --i;
    return i;
}

static std::vector<float> build_packed_pyramid_fp32(const std::vector<float>& base, const tri::Plan& p) {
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
                        acc += pyr[static_cast<size_t>(lm_in.offset + (c * lm_in.h + y) * lm_in.w + first + static_cast<int32_t>(k))] * w;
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
                    pyr[static_cast<size_t>(lm_out.offset + (c * lm_out.h + j) * lm_out.w + x)] = acc;
                }
            }
        }
    }
    return pyr;
}

static std::vector<float> pullback_packed_pyramid_fp32(const std::vector<float>& d_levels, const tri::Plan& p) {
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
                        acc += work[static_cast<size_t>(lm_out.offset + (c * lm_out.h + j) * lm_out.w + x)] * w;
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
                    work[static_cast<size_t>(lm_in.offset + (c * lm_in.h + y) * lm_in.w + i)] += acc;
                }
            }
        }
    }
    return std::vector<float>(work.begin(), work.begin() + p.meta[0].elements);
}

static std::vector<float> trilinear_forward_fp32(
    const std::vector<float>& pyr,
    const tri::Plan& p,
    const std::vector<float>& uv,
    const std::vector<float>& lod,
    const std::vector<int32_t>& tri_id,
    int32_t boundary) {
    const int32_t n = static_cast<int32_t>(lod.size());
    std::vector<float> out(static_cast<size_t>(3) * n, 0.0f);
    for (int32_t s = 0; s < n; ++s) {
        if (tri_id[static_cast<size_t>(s)] <= 0) continue;
        const auto m = tri::sample_meta(lod[static_cast<size_t>(s)], p.levels);
        const float u = uv[static_cast<size_t>(s)];
        const float v = uv[static_cast<size_t>(n + s)];
        auto sample_lvl = [&](int32_t lv, float b[3]) {
            const auto& lm = p.meta[static_cast<size_t>(lv)];
            const float cx = u * static_cast<float>(lm.w) - 0.5f;
            const float cy = v * static_cast<float>(lm.h) - 0.5f;
            const int32_t ix0 = floor_f32(cx);
            const int32_t iy0 = floor_f32(cy);
            const float fx = cx - static_cast<float>(ix0);
            const float fy = cy - static_cast<float>(iy0);
            const int32_t x0 = tri::map_index(ix0, lm.w, boundary);
            const int32_t x1 = tri::map_index(ix0 + 1, lm.w, boundary);
            const int32_t y0 = tri::map_index(iy0, lm.h, boundary);
            const int32_t y1 = tri::map_index(iy0 + 1, lm.h, boundary);
            const float w00 = (1.0f - fx) * (1.0f - fy);
            const float w10 = fx * (1.0f - fy);
            const float w01 = (1.0f - fx) * fy;
            const float w11 = fx * fy;
            for (int32_t c = 0; c < 3; ++c) {
                const int32_t cb = lm.offset + c * lm.plane;
                const float t00 = pyr[static_cast<size_t>(cb + y0 * lm.w + x0)];
                const float t10 = pyr[static_cast<size_t>(cb + y0 * lm.w + x1)];
                const float t01 = pyr[static_cast<size_t>(cb + y1 * lm.w + x0)];
                const float t11 = pyr[static_cast<size_t>(cb + y1 * lm.w + x1)];
                b[c] = w00 * t00 + w10 * t10 + w01 * t01 + w11 * t11;
            }
        };
        float b0[3] = {0.0f, 0.0f, 0.0f};
        sample_lvl(m.l0, b0);
        if (m.t > 0.0f && m.l1 != m.l0) {
            float b1[3] = {0.0f, 0.0f, 0.0f};
            sample_lvl(m.l1, b1);
            const float omt = 1.0f - m.t;
            for (int32_t c = 0; c < 3; ++c) {
                out[static_cast<size_t>(c * n + s)] = omt * b0[c] + m.t * b1[c];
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

// Simulates the 5-pass lock-free 32x32 texel-tile binning + uv/lod kernels.
static BackwardRes trilinear_backward_fp32(
    const std::vector<float>& pyr,
    const tri::Plan& p,
    const std::vector<float>& uv,
    const std::vector<float>& lod,
    const std::vector<int32_t>& tri_id,
    const std::vector<float>& grad_out,
    int32_t boundary,
    bool with_lod) {
    const int32_t n = static_cast<int32_t>(lod.size());
    BackwardRes res;
    res.d_levels.assign(static_cast<size_t>(p.pyramid_elements), 0.0f);
    res.d_uv.assign(static_cast<size_t>(2 * n), 0.0f);
    res.d_lod.assign(static_cast<size_t>(n), 0.0f);
    if (n == 0) return res;

    // 1. uv + lod kernel
    for (int32_t s = 0; s < n; ++s) {
        if (tri_id[static_cast<size_t>(s)] <= 0) continue;
        const auto m = tri::sample_meta(lod[static_cast<size_t>(s)], p.levels);
        const bool lod_active = with_lod && (m.active != 0);
        const bool need_l1 = (m.t > 0.0f) || lod_active;
        const float u = uv[static_cast<size_t>(s)];
        const float v = uv[static_cast<size_t>(n + s)];
        float b0[3] = {0.0f, 0.0f, 0.0f};
        float b1[3] = {0.0f, 0.0f, 0.0f};
        float du = 0.0f, dv = 0.0f;
        for (int32_t which = 0; which < 2; ++which) {
            if (which == 1 && !need_l1) continue;
            const int32_t lv = (which == 0) ? m.l0 : m.l1;
            const auto& lm = p.meta[static_cast<size_t>(lv)];
            const float cx = u * static_cast<float>(lm.w) - 0.5f;
            const float cy = v * static_cast<float>(lm.h) - 0.5f;
            const int32_t ix0 = floor_f32(cx);
            const int32_t iy0 = floor_f32(cy);
            const float fx = cx - static_cast<float>(ix0);
            const float fy = cy - static_cast<float>(iy0);
            const int32_t x0 = tri::map_index(ix0, lm.w, boundary);
            const int32_t x1 = tri::map_index(ix0 + 1, lm.w, boundary);
            const int32_t y0 = tri::map_index(iy0, lm.h, boundary);
            const int32_t y1 = tri::map_index(iy0 + 1, lm.h, boundary);
            const float w00 = (1.0f - fx) * (1.0f - fy);
            const float w10 = fx * (1.0f - fy);
            const float w01 = (1.0f - fx) * fy;
            const float w11 = fx * fy;
            const float lw = (which == 0) ? (1.0f - m.t) : m.t;
            for (int32_t c = 0; c < 3; ++c) {
                const int32_t cb = lm.offset + c * lm.plane;
                const float t00 = pyr[static_cast<size_t>(cb + y0 * lm.w + x0)];
                const float t10 = pyr[static_cast<size_t>(cb + y0 * lm.w + x1)];
                const float t01 = pyr[static_cast<size_t>(cb + y1 * lm.w + x0)];
                const float t11 = pyr[static_cast<size_t>(cb + y1 * lm.w + x1)];
                const float val = w00 * t00 + w10 * t10 + w01 * t01 + w11 * t11;
                if (which == 0) b0[c] = val; else b1[c] = val;
                if (lw != 0.0f) {
                    const float g = grad_out[static_cast<size_t>(c * n + s)] * lw;
                    du += g * static_cast<float>(lm.w) * ((1.0f - fy) * (t10 - t00) + fy * (t11 - t01));
                    dv += g * static_cast<float>(lm.h) * ((1.0f - fx) * (t01 - t00) + fx * (t11 - t10));
                }
            }
        }
        res.d_uv[static_cast<size_t>(s)] = du;
        res.d_uv[static_cast<size_t>(n + s)] = dv;
        if (lod_active) {
            float dl = 0.0f;
            for (int32_t c = 0; c < 3; ++c) {
                dl += grad_out[static_cast<size_t>(c * n + s)] * (b1[c] - b0[c]);
            }
            res.d_lod[static_cast<size_t>(s)] = dl;
        }
    }

    // 2. 32x32 texel-tile binning (exact simulation of bin_count + prefix_sum + scatter + texel_tiled)
    std::vector<uint32_t> counts(static_cast<size_t>(p.total_tiles), 0u);
    std::vector<int32_t> p_tiles(static_cast<size_t>(n) * 8, -1);
    for (int32_t s = 0; s < n; ++s) {
        if (tri_id[static_cast<size_t>(s)] <= 0) continue;
        const auto m = tri::sample_meta(lod[static_cast<size_t>(s)], p.levels);
        int32_t uniq[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        int32_t ucnt = 0;
        for (int32_t which = 0; which < 2; ++which) {
            if (which == 1 && (m.t <= 0.0f || m.l1 == m.l0)) continue;
            const int32_t lv = (which == 0) ? m.l0 : m.l1;
            const auto& lm = p.meta[static_cast<size_t>(lv)];
            const float cx = uv[static_cast<size_t>(s)] * static_cast<float>(lm.w) - 0.5f;
            const float cy = uv[static_cast<size_t>(n + s)] * static_cast<float>(lm.h) - 0.5f;
            const int32_t ix0 = floor_f32(cx);
            const int32_t iy0 = floor_f32(cy);
            const int32_t tx0 = tri::map_index(ix0, lm.w, boundary) / tri::kTexelTile;
            const int32_t tx1 = tri::map_index(ix0 + 1, lm.w, boundary) / tri::kTexelTile;
            const int32_t ty0 = tri::map_index(iy0, lm.h, boundary) / tri::kTexelTile;
            const int32_t ty1 = tri::map_index(iy0 + 1, lm.h, boundary) / tri::kTexelTile;
            const int32_t cands[4] = {
                lm.tile_base + ty0 * lm.ntx + tx0,
                lm.tile_base + ty0 * lm.ntx + tx1,
                lm.tile_base + ty1 * lm.ntx + tx0,
                lm.tile_base + ty1 * lm.ntx + tx1,
            };
            for (int32_t q = 0; q < 4; ++q) {
                bool dup = false;
                for (int32_t j = 0; j < ucnt; ++j) {
                    if (uniq[j] == cands[q]) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    uniq[ucnt++] = cands[q];
                    counts[static_cast<size_t>(cands[q])] += 1u;
                }
            }
        }
        for (int32_t q = 0; q < 8; ++q) {
            p_tiles[static_cast<size_t>(s * 8 + q)] = uniq[q];
        }
    }

    std::vector<uint32_t> tile_off(static_cast<size_t>(p.total_tiles + 1), 0u);
    for (int32_t t = 0; t < p.total_tiles; ++t) {
        tile_off[static_cast<size_t>(t + 1)] = tile_off[static_cast<size_t>(t)] + counts[static_cast<size_t>(t)];
    }
    check(tile_off.back() <= p.max_bin_entries, "bin entries within max_bin_entries");
    std::vector<int32_t> bin_pixels(tile_off.back(), 0);
    std::vector<uint32_t> cursor = tile_off;
    for (int32_t s = 0; s < n; ++s) {
        for (int32_t q = 0; q < 8; ++q) {
            const int32_t tid = p_tiles[static_cast<size_t>(s * 8 + q)];
            if (tid < 0) break;
            bin_pixels[cursor[static_cast<size_t>(tid)]++] = s;
        }
    }

    // 3. Per-tile UB accumulation
    for (int32_t tid = 0; tid < p.total_tiles; ++tid) {
        const int32_t level = p.tile_meta[static_cast<size_t>(tid * 4 + 0)];
        const int32_t tx = p.tile_meta[static_cast<size_t>(tid * 4 + 1)];
        const int32_t ty = p.tile_meta[static_cast<size_t>(tid * 4 + 2)];
        const auto& lm = p.meta[static_cast<size_t>(level)];
        const int32_t xStart = tx * tri::kTexelTile;
        const int32_t yStart = ty * tri::kTexelTile;
        const int32_t tw = std::min(tri::kTexelTile, lm.w - xStart);
        const int32_t th = std::min(tri::kTexelTile, lm.h - yStart);
        std::vector<float> local_tile(3 * 1024, 0.0f);

        for (uint32_t b = tile_off[static_cast<size_t>(tid)]; b < tile_off[static_cast<size_t>(tid + 1)]; ++b) {
            const int32_t s = bin_pixels[b];
            const auto m = tri::sample_meta(lod[static_cast<size_t>(s)], p.levels);
            float lw = 0.0f;
            if (m.l0 == level) lw += (1.0f - m.t);
            if (m.t > 0.0f && m.l1 != m.l0 && m.l1 == level) lw += m.t;
            if (lw == 0.0f) continue;

            const float cx = uv[static_cast<size_t>(s)] * static_cast<float>(lm.w) - 0.5f;
            const float cy = uv[static_cast<size_t>(n + s)] * static_cast<float>(lm.h) - 0.5f;
            const int32_t ix0 = floor_f32(cx);
            const int32_t iy0 = floor_f32(cy);
            const float fx = cx - static_cast<float>(ix0);
            const float fy = cy - static_cast<float>(iy0);
            const int32_t x0 = tri::map_index(ix0, lm.w, boundary);
            const int32_t x1 = tri::map_index(ix0 + 1, lm.w, boundary);
            const int32_t y0 = tri::map_index(iy0, lm.h, boundary);
            const int32_t y1 = tri::map_index(iy0 + 1, lm.h, boundary);
            const float ws[4] = {(1.0f - fx) * (1.0f - fy), fx * (1.0f - fy), (1.0f - fx) * fy, fx * fy};
            const int32_t xs[4] = {x0, x1, x0, x1};
            const int32_t ys[4] = {y0, y0, y1, y1};

            for (int32_t c = 0; c < 3; ++c) {
                const float g = grad_out[static_cast<size_t>(c * n + s)] * lw;
                for (int32_t q = 0; q < 4; ++q) {
                    const int32_t lx = xs[q] - xStart;
                    const int32_t ly = ys[q] - yStart;
                    if (lx >= 0 && lx < tw && ly >= 0 && ly < th) {
                        local_tile[static_cast<size_t>(c * 1024 + ly * tri::kTexelTile + lx)] += g * ws[q];
                    }
                }
            }
        }
        for (int32_t c = 0; c < 3; ++c) {
            for (int32_t r = 0; r < th; ++r) {
                for (int32_t lx = 0; lx < tw; ++lx) {
                    res.d_levels[static_cast<size_t>(lm.offset + c * lm.plane + (yStart + r) * lm.w + xStart + lx)] =
                        local_tile[static_cast<size_t>(c * 1024 + r * tri::kTexelTile + lx)];
                }
            }
        }
    }
    return res;
}

// ---------------------------------------------------------------------------
// Test cases
// ---------------------------------------------------------------------------
static void test_planner_and_limits() {
    const int32_t sizes[][2] = {
        {1, 1}, {1, 17}, {17, 1}, {2, 2}, {3, 5}, {7, 9}, {8, 8},
        {63, 65}, {255, 257}, {511, 513}, {1023, 1025},
    };
    for (const auto& sz : sizes) {
        const auto res = tri::plan(sz[0], sz[1], 4096);
        check(res.ok(), "trilinear plan ok");
        const auto& p = res.plan;
        check(p.meta.front().h == sz[0] && p.meta.front().w == sz[1], "base size matches");
        check(p.meta.back().h == 1 && p.meta.back().w == 1, "top level is 1x1");
        check(p.tiles_stride % 8 == 0 && p.tiles_stride >= p.total_tiles, "tiles_stride 32B aligned");
        check(p.max_bin_entries == 8u * 4096u, "max_bin_entries == 8*N");
        for (size_t l = 0; l < p.meta.size(); ++l) {
            const auto& m = p.meta[l];
            check((static_cast<uint64_t>(m.offset) * sizeof(float)) % tri::kAlignmentBytes == 0,
                  "each level offset is 512B aligned");
            if (l + 1 < p.meta.size()) {
                check(m.offset + m.elements <= p.meta[l + 1].offset, "levels do not overlap");
            }
        }
    }

    check(!tri::plan(0, 4, 16).ok(), "zero height rejected");
    check(!tri::plan(4, 0, 16).ok(), "zero width rejected");
    check(!tri::plan(-3, 4, 16).ok(), "negative dim rejected");
    check(!tri::plan(4096, 4096, 16).ok(), "exceeding max_binned_tiles (8192) rejected");
    tri::Limits tight;
    tight.max_dim = 8;
    check(!tri::plan(9, 8, 16, tight).ok(), "max_dim limit enforced");
    tight = tri::Limits{};
    tight.max_workspace_bytes = 1024;
    check(!tri::plan(255, 257, 4096, tight).ok(), "max_workspace_bytes limit enforced");
    check(!tri::plan(8, 8, static_cast<uint64_t>(std::numeric_limits<int32_t>::max())).ok(),
          "sample count overflow rejected");
}

static void test_lod_and_uv_da_edges() {
    // rho^2 == 0 -> finite 0.0f (0 NaN/Inf)
    const float lod_zero_rho = tri::lod_from_uv_da(0.0f, 0.0f, 0.0f, 0.0f, 64, 64);
    check(std::isfinite(lod_zero_rho) && lod_zero_rho == 0.0f, "rho2 == 0 gives finite 0");

    // 0 < rho^2 < 1 -> negative LOD -> inactive d_lod
    const float lod_neg = tri::lod_from_uv_da(0.25f / 64.0f, 0.0f, 0.0f, 0.25f / 64.0f, 64, 64);
    check(lod_neg < 0.0f, "sub-texel footprint produces negative LOD");
    const auto m_neg = tri::sample_meta(lod_neg, 7);
    check(m_neg.l0 == 0 && m_neg.l1 == 1 && m_neg.t == 0.0f && m_neg.active == 0,
          "negative LOD saturates to level 0 with inactive d_lod");

    // lod == 0 -> right derivative active and requires level 1
    const float lod_exact_zero = tri::lod_from_uv_da(1.0f / 64.0f, 0.0f, 0.0f, 0.0f, 64, 64);
    check(std::fabs(lod_exact_zero) < 1e-7f, "unit footprint gives LOD 0");
    const auto m_zero = tri::sample_meta(0.0f, 7);
    check(m_zero.l0 == 0 && m_zero.l1 == 1 && m_zero.t == 0.0f && m_zero.active == 1,
          "exact lod == 0 activates right derivative using level 1");

    // lod >= L - 1 -> saturates to top level with inactive d_lod
    const auto m_top = tri::sample_meta(10.0f, 7);
    check(m_top.l0 == 6 && m_top.l1 == 6 && m_top.t == 0.0f && m_top.active == 0,
          "saturated LOD clamps to L-1 with inactive d_lod");

    // 1x1 texture (L = 1) -> inactive d_lod even at lod = 0
    const auto m_1x1 = tri::sample_meta(0.0f, 1);
    check(m_1x1.l0 == 0 && m_1x1.l1 == 0 && m_1x1.t == 0.0f && m_1x1.active == 0,
          "1x1 texture has inactive d_lod");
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
        const int32_t boundary = (vec.obj.at("boundary").str == "wrap") ? tri::kWrap : tri::kClamp;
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

        const auto pres = tri::plan(H, W, lod_f.size());
        check(pres.ok(), "plan ok for vector " + name);
        const auto& p = pres.plan;

        const auto pyr = build_packed_pyramid_fp32(tex_f, p);
        const auto& exp = vec.obj.at("expected").obj;

        // Check packed pyramid levels against expected.levels
        const auto& exp_levels = exp.at("levels").arr;
        check(static_cast<int32_t>(exp_levels.size()) == p.levels, "level count matches " + name);
        for (int32_t l = 0; l < p.levels; ++l) {
            std::vector<double> el;
            flatten_nums(exp_levels[static_cast<size_t>(l)], el);
            const auto& lm = p.meta[static_cast<size_t>(l)];
            for (int32_t i = 0; i < lm.elements; ++i) {
                const double err = std::fabs(static_cast<double>(pyr[static_cast<size_t>(lm.offset + i)]) - el[static_cast<size_t>(i)]);
                worst_fwd = std::max(worst_fwd, err);
                check(err <= 1e-5, name + " level match");
            }
        }

        // Check trilinear forward against expected.out
        const auto out = trilinear_forward_fp32(pyr, p, uv_f, lod_f, cov_i, boundary);
        std::vector<double> exp_out;
        flatten_nums(exp.at("out"), exp_out);
        check(out.size() == exp_out.size(), name + " out size");
        for (size_t i = 0; i < out.size(); ++i) {
            const double err = std::fabs(static_cast<double>(out[i]) - exp_out[i]);
            worst_fwd = std::max(worst_fwd, err);
            check(err <= 1e-5, name + " forward L_inf <= 1e-5");
        }

        if (mode != "inference") {
            std::vector<double> grad_d;
            flatten_nums(vec.obj.at("grad_out"), grad_d);
            std::vector<float> grad_f(grad_d.size());
            for (size_t i = 0; i < grad_d.size(); ++i) grad_f[i] = static_cast<float>(grad_d[i]);

            const bool with_lod = (mode == "backward_lod");
            const auto bwd = trilinear_backward_fp32(pyr, p, uv_f, lod_f, cov_i, grad_f, boundary, with_lod);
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
                        check(re <= 1e-4, label + " rtol <= 1e-4");
                    } else {
                        check(ae <= 1e-6, label + " atol <= 1e-6");
                    }
                }
            };

            const auto& exp_d_levels = exp.at("d_levels").arr;
            for (int32_t l = 0; l < p.levels; ++l) {
                std::vector<double> edl;
                flatten_nums(exp_d_levels[static_cast<size_t>(l)], edl);
                const auto& lm = p.meta[static_cast<size_t>(l)];
                std::vector<float> got_l(bwd.d_levels.begin() + lm.offset,
                                         bwd.d_levels.begin() + lm.offset + lm.elements);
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

    std::printf("VECTORS_13_OK: worst_fwd=%.3e worst_bwd_abs=%.3e worst_bwd_rel=%.3e\n",
                worst_fwd, worst_bwd_abs, worst_bwd_rel);
}

static uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

static void test_adjoint_and_edge_cases() {
    const std::vector<std::pair<int32_t, int32_t>> sizes = {
        {1, 1}, {1, 17}, {17, 1}, {2, 2}, {3, 5}, {7, 9}, {8, 8}, {63, 65}, {255, 257},
    };
    uint32_t state = 0x56300003u;
    for (const auto& sz : sizes) {
        for (int32_t boundary : {tri::kWrap, tri::kClamp}) {
            const int32_t N = 37;
            const auto pres = tri::plan(sz.first, sz.second, N);
            check(pres.ok(), "adjoint plan ok");
            const auto& p = pres.plan;

            std::vector<float> base(static_cast<size_t>(3) * sz.first * sz.second);
            for (float& x : base) x = static_cast<float>(static_cast<int32_t>(lcg(state) % 2001) - 1000) / 1000.0f;

            std::vector<float> uv(static_cast<size_t>(2 * N));
            std::vector<float> lod(static_cast<size_t>(N));
            std::vector<int32_t> cov(static_cast<size_t>(N));
            std::vector<float> grad_out(static_cast<size_t>(3 * N));
            for (int32_t s = 0; s < N; ++s) {
                uv[static_cast<size_t>(s)] = static_cast<float>(static_cast<int32_t>(lcg(state) % 2400) - 200) / 1000.0f;
                uv[static_cast<size_t>(N + s)] = static_cast<float>(static_cast<int32_t>(lcg(state) % 2400) - 200) / 1000.0f;
                lod[static_cast<size_t>(s)] = static_cast<float>(static_cast<int32_t>(lcg(state) % 600) - 100) / 100.0f;
                cov[static_cast<size_t>(s)] = (s % 5 == 0) ? 0 : 1;
            }
            // Pin exact boundary LOD cases on sample 1 and 2
            lod[1] = 0.0f;
            lod[2] = static_cast<float>(p.levels) + 2.0f;
            for (float& g : grad_out) g = static_cast<float>(static_cast<int32_t>(lcg(state) % 2001) - 1000) / 1000.0f;

            const auto pyr = build_packed_pyramid_fp32(base, p);
            const auto out = trilinear_forward_fp32(pyr, p, uv, lod, cov, boundary);
            const auto bwd = trilinear_backward_fp32(pyr, p, uv, lod, cov, grad_out, boundary, true);
            const auto d_base = pullback_packed_pyramid_fp32(bwd.d_levels, p);

            // Check uncovered pixels produce exact 0
            for (int32_t s = 0; s < N; ++s) {
                if (cov[static_cast<size_t>(s)] <= 0) {
                    for (int32_t c = 0; c < 3; ++c) {
                        check(out[static_cast<size_t>(c * N + s)] == 0.0f, "uncovered out == 0");
                    }
                    check(bwd.d_uv[static_cast<size_t>(s)] == 0.0f &&
                              bwd.d_uv[static_cast<size_t>(N + s)] == 0.0f &&
                              bwd.d_lod[static_cast<size_t>(s)] == 0.0f,
                          "uncovered grads == 0");
                }
            }

            // Linear adjoint <g, T(base)> = <T^T(g), base> (holding uv, lod fixed)
            double lhs = 0.0, rhs = 0.0;
            for (size_t i = 0; i < out.size(); ++i) lhs += static_cast<double>(grad_out[i]) * static_cast<double>(out[i]);
            for (size_t i = 0; i < base.size(); ++i) rhs += static_cast<double>(d_base[i]) * static_cast<double>(base[i]);
            const double scale = std::max(1.0, std::max(std::fabs(lhs), std::fabs(rhs)));
            check(std::fabs(lhs - rhs) <= 2e-5 * scale, "trilinear + pyramid adjoint identity");
        }
    }
}

int main() {
    test_planner_and_limits();
    test_lod_and_uv_da_edges();
    test_all_13_reference_vectors();
    test_adjoint_and_edge_cases();
    if (failures != 0) {
        std::fprintf(stderr, "TRILINEAR_PLAN_TESTS_FAILED: %d\n", failures);
        return 1;
    }
    std::printf("TRILINEAR_PLAN_TESTS_OK\n");
    return 0;
}
