// Offline CPU parity test for Pass 1-4 (Lock-free Binning + Binned SIMD Rasterizer).
// Verifies 0 triangle ID mismatches and max_abs_err <= 1e-6 against brute-force rasterizer.

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

constexpr int32_t NUM_CORES = 32;
constexpr int32_t COARSE_TILE = 32;
constexpr int32_t STRIP_TILES = 256;

struct TriParam {
    float ax, ay, bx, by, cx, cy;
    float invArea;
    float qa, qb, qc;
    float za, zb, zc;
    float top0, top1, top2;
    bool valid;
};

static inline bool is_top_edge(float ax, float ay, float bx, float by) {
    float dx = bx - ax, dy = by - ay;
    return (dy > 0.0f) || ((dy == 0.0f) && (dx < 0.0f));
}

static std::vector<TriParam> build_tri_params(
    const std::vector<float>& pos, const std::vector<int32_t>& tri, int32_t H, int32_t W
) {
    const int32_t T = static_cast<int32_t>(tri.size() / 3);
    std::vector<TriParam> out(T);
    const float half_w = 0.5f * static_cast<float>(W);
    const float half_h = 0.5f * static_cast<float>(H);

    for (int32_t t = 0; t < T; ++t) {
        int32_t i0 = tri[t * 3 + 0], i1 = tri[t * 3 + 1], i2 = tri[t * 3 + 2];
        float w0 = pos[i0 * 4 + 3], w1 = pos[i1 * 4 + 3], w2 = pos[i2 * 4 + 3];
        if (w0 <= 1e-7f || w1 <= 1e-7f || w2 <= 1e-7f) {
            out[t].valid = false;
            continue;
        }
        float iw0 = 1.0f / w0, iw1 = 1.0f / w1, iw2 = 1.0f / w2;
        float ax = (pos[i0 * 4 + 0] * iw0 + 1.0f) * half_w;
        float ay = (pos[i0 * 4 + 1] * iw0 + 1.0f) * half_h;
        float bx = (pos[i1 * 4 + 0] * iw1 + 1.0f) * half_w;
        float by = (pos[i1 * 4 + 1] * iw1 + 1.0f) * half_h;
        float cx = (pos[i2 * 4 + 0] * iw2 + 1.0f) * half_w;
        float cy = (pos[i2 * 4 + 1] * iw2 + 1.0f) * half_h;

        float area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if (area <= 1e-12f) {
            out[t].valid = false;
            continue;
        }
        TriParam tp{};
        tp.ax = ax; tp.ay = ay;
        tp.bx = bx; tp.by = by;
        tp.cx = cx; tp.cy = cy;
        tp.invArea = 1.0f / area;
        tp.qa = iw0; tp.qb = iw1; tp.qc = iw2;
        tp.za = pos[i0 * 4 + 2] * iw0;
        tp.zb = pos[i1 * 4 + 2] * iw1;
        tp.zc = pos[i2 * 4 + 2] * iw2;
        tp.top0 = is_top_edge(bx, by, cx, cy) ? 1.0f : 0.0f;
        tp.top1 = is_top_edge(cx, cy, ax, ay) ? 1.0f : 0.0f;
        tp.top2 = is_top_edge(ax, ay, bx, by) ? 1.0f : 0.0f;
        tp.valid = true;
        out[t] = tp;
    }
    return out;
}

static inline void eval_tri_pixel(
    const TriParam& tp, int32_t tri_id, float gx, float gy,
    float& bestU, float& bestV, float& bestZ, float& bestId
) {
    if (!tp.valid) return;
    float e0 = (tp.cx - tp.bx) * (gy - tp.by) - (tp.cy - tp.by) * (gx - tp.bx);
    if (tp.top0 > 0.5f ? (e0 < 0.0f) : (e0 <= 0.0f)) return;
    float e1 = (tp.ax - tp.cx) * (gy - tp.cy) - (tp.ay - tp.cy) * (gx - tp.cx);
    if (tp.top1 > 0.5f ? (e1 < 0.0f) : (e1 <= 0.0f)) return;
    float e2 = (tp.bx - tp.ax) * (gy - tp.ay) - (tp.by - tp.ay) * (gx - tp.ax);
    if (tp.top2 > 0.5f ? (e2 < 0.0f) : (e2 <= 0.0f)) return;

    float b0 = e0 * tp.invArea;
    float b1 = e1 * tp.invArea;
    float b2 = e2 * tp.invArea;
    float zz = b0 * tp.za + b1 * tp.zb + b2 * tp.zc;
    if (zz < -1.0f - 1e-7f || zz > 1.0f + 1e-7f || zz >= bestZ) return;

    float w0 = b0 * tp.qa;
    float w1 = b1 * tp.qb;
    float w2 = b2 * tp.qc;
    float wsum = w0 + w1 + w2;
    if (std::abs(wsum) <= 1e-14f) wsum = 1.0f;

    bestU = w0 / wsum;
    bestV = w1 / wsum;
    bestZ = zz;
    bestId = static_cast<float>(tri_id + 1);
}

static void rasterize_bruteforce_ref(
    const std::vector<TriParam>& tris, int32_t H, int32_t W, std::vector<float>& outSoA
) {
    const size_t n = static_cast<size_t>(H) * W;
    outSoA.assign(4 * n, 0.0f);
    std::fill(outSoA.begin() + 2 * n, outSoA.begin() + 3 * n, 2.0f);

    for (size_t t = 0; t < tris.size(); ++t) {
        const auto& tp = tris[t];
        if (!tp.valid) continue;
        float min_x = std::min({tp.ax, tp.bx, tp.cx}), max_x = std::max({tp.ax, tp.bx, tp.cx});
        float min_y = std::min({tp.ay, tp.by, tp.cy}), max_y = std::max({tp.ay, tp.by, tp.cy});
        int32_t x0 = std::max(0, static_cast<int32_t>(std::floor(min_x)));
        int32_t x1 = std::min(W - 1, static_cast<int32_t>(std::floor(max_x)));
        int32_t y0 = std::max(0, static_cast<int32_t>(std::floor(min_y)));
        int32_t y1 = std::min(H - 1, static_cast<int32_t>(std::floor(max_y)));

        for (int32_t y = y0; y <= y1; ++y) {
            float gy = static_cast<float>(y) + 0.5f;
            for (int32_t x = x0; x <= x1; ++x) {
                size_t pix = static_cast<size_t>(y) * W + x;
                eval_tri_pixel(tp, static_cast<int32_t>(t), static_cast<float>(x) + 0.5f, gy,
                               outSoA[0 * n + pix], outSoA[1 * n + pix],
                               outSoA[2 * n + pix], outSoA[3 * n + pix]);
            }
        }
    }
    for (size_t pix = 0; pix < n; ++pix) {
        if (outSoA[3 * n + pix] <= 0.5f) outSoA[2 * n + pix] = 0.0f;
    }
}

static void rasterize_binned_cpu(
    const std::vector<float>& pos, const std::vector<int32_t>& tri,
    const std::vector<TriParam>& tris, int32_t H, int32_t W, std::vector<float>& outSoA
) {
    const int32_t T = static_cast<int32_t>(tri.size() / 3);
    const int32_t ntx = (W + COARSE_TILE - 1) / COARSE_TILE;
    const int32_t nty = (H + COARSE_TILE - 1) / COARSE_TILE;
    const int32_t num_tiles = ntx * nty;
    const int32_t tiles_stride = ((num_tiles + 7) / 8) * 8;

    const float half_w = 0.5f * static_cast<float>(W);
    const float half_h = 0.5f * static_cast<float>(H);
    const float inv_tile = 1.0f / static_cast<float>(COARSE_TILE);
    const int32_t t_per_core = (((T + NUM_CORES - 1) / NUM_CORES + 3) / 4) * 4;
    const int32_t boxes_tris_aligned = ((T + 3) / 4) * 4;

    std::vector<uint16_t> boxes(static_cast<size_t>(boxes_tris_aligned) * 4, 0xFFFF);
    std::vector<uint32_t> counts_gm(static_cast<size_t>(NUM_CORES) * tiles_stride, 0);
    std::vector<uint32_t> write_off_gm(static_cast<size_t>(NUM_CORES) * tiles_stride, 0);
    std::vector<uint32_t> tile_offsets(static_cast<size_t>(num_tiles) + 1, 0);

    // Pass 1
    for (int32_t cid = 0; cid < NUM_CORES; ++cid) {
        int32_t t_start = cid * t_per_core;
        int32_t t_end = std::min(t_start + t_per_core, T);
        std::vector<uint32_t> local_cnt(tiles_stride, 0);
        for (int32_t t = t_start; t < t_end; ++t) {
            int32_t i0 = tri[t * 3 + 0], i1 = tri[t * 3 + 1], i2 = tri[t * 3 + 2];
            float w0 = pos[i0 * 4 + 3], w1 = pos[i1 * 4 + 3], w2 = pos[i2 * 4 + 3];
            if (w0 <= 1e-7f || w1 <= 1e-7f || w2 <= 1e-7f) { boxes[t * 4 + 0] = 0xFFFF; continue; }
            float iw0 = 1.0f / w0, iw1 = 1.0f / w1, iw2 = 1.0f / w2;
            float sx0 = (pos[i0 * 4 + 0] * iw0 + 1.0f) * half_w, sy0 = (pos[i0 * 4 + 1] * iw0 + 1.0f) * half_h;
            float sx1 = (pos[i1 * 4 + 0] * iw1 + 1.0f) * half_w, sy1 = (pos[i1 * 4 + 1] * iw1 + 1.0f) * half_h;
            float sx2 = (pos[i2 * 4 + 0] * iw2 + 1.0f) * half_w, sy2 = (pos[i2 * 4 + 1] * iw2 + 1.0f) * half_h;
            float min_x = std::min({sx0, sx1, sx2}), max_x = std::max({sx0, sx1, sx2});
            float min_y = std::min({sy0, sy1, sy2}), max_y = std::max({sy0, sy1, sy2});
            if (max_x < 0.0f || min_x >= static_cast<float>(W) ||
                max_y < 0.0f || min_y >= static_cast<float>(H)) { boxes[t * 4 + 0] = 0xFFFF; continue; }
            int32_t x0 = std::clamp(static_cast<int32_t>(std::floor(min_x * inv_tile)), 0, ntx - 1);
            int32_t x1 = std::clamp(static_cast<int32_t>(std::floor(max_x * inv_tile)), 0, ntx - 1);
            int32_t y0 = std::clamp(static_cast<int32_t>(std::floor(min_y * inv_tile)), 0, nty - 1);
            int32_t y1 = std::clamp(static_cast<int32_t>(std::floor(max_y * inv_tile)), 0, nty - 1);
            boxes[t * 4 + 0] = static_cast<uint16_t>(x0);
            boxes[t * 4 + 1] = static_cast<uint16_t>(x1);
            boxes[t * 4 + 2] = static_cast<uint16_t>(y0);
            boxes[t * 4 + 3] = static_cast<uint16_t>(y1);
            for (int32_t ty = y0; ty <= y1; ++ty)
                for (int32_t tx = x0; tx <= x1; ++tx)
                    local_cnt[ty * ntx + tx] += 1u;
        }
        std::copy(local_cnt.begin(), local_cnt.end(), counts_gm.begin() + static_cast<size_t>(cid) * tiles_stride);
    }

    // Pass 2
    uint32_t running = 0;
    for (int32_t t0 = 0; t0 < num_tiles; t0 += STRIP_TILES) {
        int32_t n = std::min(STRIP_TILES, num_tiles - t0);
        for (int32_t k = 0; k < n; ++k) {
            int32_t tid = t0 + k;
            tile_offsets[tid] = running;
            for (int32_t c = 0; c < NUM_CORES; ++c) {
                size_t idx = static_cast<size_t>(c) * tiles_stride + tid;
                write_off_gm[idx] = running;
                running += counts_gm[idx];
            }
        }
    }
    tile_offsets[num_tiles] = running;
    std::vector<int32_t> bin_tris(running, 0);

    // Pass 3
    for (int32_t cid = 0; cid < NUM_CORES; ++cid) {
        int32_t t_start = cid * t_per_core;
        int32_t t_end = std::min(t_start + t_per_core, T);
        std::vector<uint32_t> cursor(
            write_off_gm.begin() + static_cast<size_t>(cid) * tiles_stride,
            write_off_gm.begin() + static_cast<size_t>(cid + 1) * tiles_stride
        );
        for (int32_t t = t_start; t < t_end; ++t) {
            uint16_t x0 = boxes[t * 4 + 0];
            if (x0 == 0xFFFF) continue;
            uint16_t x1 = boxes[t * 4 + 1], y0 = boxes[t * 4 + 2], y1 = boxes[t * 4 + 3];
            for (int32_t ty = y0; ty <= y1; ++ty)
                for (int32_t tx = x0; tx <= x1; ++tx) {
                    int32_t tid = ty * ntx + tx;
                    bin_tris[cursor[tid]++] = t;
                }
        }
    }

    // Pass 4: Binned tile rasterization
    const size_t nPix = static_cast<size_t>(H) * W;
    outSoA.assign(4 * nPix, 0.0f);
    for (int32_t tid = 0; tid < num_tiles; ++tid) {
        uint32_t beg = tile_offsets[tid], end = tile_offsets[tid + 1];
        if (beg >= end) continue;
        int32_t ty = tid / ntx, tx = tid % ntx;
        int32_t xStart = tx * COARSE_TILE, yStart = ty * COARSE_TILE;
        int32_t tw = std::min(COARSE_TILE, W - xStart);
        int32_t th = std::min(COARSE_TILE, H - yStart);

        for (int32_t r = 0; r < th; ++r) {
            float gy = static_cast<float>(yStart + r) + 0.5f;
            for (int32_t c = 0; c < tw; ++c) {
                float gx = static_cast<float>(xStart + c) + 0.5f;
                size_t pix = static_cast<size_t>(yStart + r) * W + (xStart + c);
                float bestU = 0.0f, bestV = 0.0f, bestZ = 2.0f, bestId = 0.0f;
                for (uint32_t bi = beg; bi < end; ++bi) {
                    int32_t t = bin_tris[bi];
                    eval_tri_pixel(tris[t], t, gx, gy, bestU, bestV, bestZ, bestId);
                }
                outSoA[0 * nPix + pix] = bestU;
                outSoA[1 * nPix + pix] = bestV;
                outSoA[2 * nPix + pix] = (bestId > 0.5f) ? bestZ : 0.0f;
                outSoA[3 * nPix + pix] = bestId;
            }
        }
    }
}

static void generate_scene(int32_t T, uint32_t seed, std::vector<float>& pos, std::vector<int32_t>& tri) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> center_d(-1.1f, 1.1f), delta_d(-0.12f, 0.12f), z_d(-0.9f, 0.9f), w_d(0.5f, 2.0f);
    pos.resize(static_cast<size_t>(T) * 3 * 4);
    tri.resize(static_cast<size_t>(T) * 3);
    for (int32_t t = 0; t < T; ++t) {
        float cx = center_d(rng), cy = center_d(rng), cz = z_d(rng);
        for (int32_t k = 0; k < 3; ++k) {
            int32_t v = t * 3 + k;
            tri[v] = v;
            float w = (t % 97 == 0 && k == 0) ? -0.5f : w_d(rng);
            pos[v * 4 + 0] = (cx + delta_d(rng)) * w;
            pos[v * 4 + 1] = (cy + delta_d(rng)) * w;
            pos[v * 4 + 2] = cz * w;
            pos[v * 4 + 3] = w;
        }
    }
}

static void verify_parity(const char* name, int32_t T, int32_t H, int32_t W, uint32_t seed) {
    std::vector<float> pos;
    std::vector<int32_t> tri;
    generate_scene(T, seed, pos, tri);
    auto tris = build_tri_params(pos, tri, H, W);

    std::vector<float> refSoA, binSoA;
    auto t0 = std::chrono::steady_clock::now();
    rasterize_bruteforce_ref(tris, H, W, refSoA);
    auto t1 = std::chrono::steady_clock::now();
    rasterize_binned_cpu(pos, tri, tris, H, W, binSoA);
    auto t2 = std::chrono::steady_clock::now();

    const size_t n = static_cast<size_t>(H) * W;
    int32_t id_mismatch = 0;
    double max_err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (refSoA[3 * n + i] != binSoA[3 * n + i]) {
            ++id_mismatch;
        }
        for (int c = 0; c < 3; ++c) {
            double err = std::abs(static_cast<double>(refSoA[c * n + i]) - static_cast<double>(binSoA[c * n + i]));
            if (err > max_err) max_err = err;
        }
    }
    assert(id_mismatch == 0);
    assert(max_err <= 1e-6);

    double ref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double bin_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::printf("[PASS] %-22s | T=%5d | %4dx%-4d | id_mismatch=%d | max_err=%.2e | ref=%.1fms binned=%.1fms\n",
                name, T, W, H, id_mismatch, max_err, ref_ms, bin_ms);
}

int main() {
    verify_parity("empty_scene",      0,     512,  512,  1);
    verify_parity("tiny_13",          13,    512,  512,  2);
    verify_parity("unaligned_137",    137,   512,  512,  7);
    verify_parity("tris_1k_512",      1000,  512,  512,  11);
    verify_parity("tris_10k_512",     10000, 512,  512,  42);
    verify_parity("tris_10k_1024",    10000, 1024, 1024, 99);
    std::printf("ALL BINNED RASTERIZE PARITY TESTS PASSED.\n");
    return 0;
}
