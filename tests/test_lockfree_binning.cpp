// Offline CPU simulation and parity/overflow test for Lock-free Two-Level Tile Binning (v0.2.0).
// Matches the exact 3-pass algorithm and 32B-aligned memory layout of binning_lockfree_kernel.cpp.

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
constexpr uint32_t CANARY_MAGIC = 0xDEADBEEFu;

struct BinningResult {
    std::vector<uint32_t> tile_offsets;
    std::vector<int32_t> bin_tris;
    uint32_t total_entries = 0;
    uint32_t overflow_flag = 0;
    bool canary_intact = true;
};

BinningResult run_lockfree_binning_cpu(
    const std::vector<float>& pos, const std::vector<int32_t>& tri,
    int32_t H, int32_t W, uint32_t max_bin_entries
) {
    const int32_t T = static_cast<int32_t>(tri.size() / 3);
    const int32_t ntx = (W + COARSE_TILE - 1) / COARSE_TILE;
    const int32_t nty = (H + COARSE_TILE - 1) / COARSE_TILE;
    const int32_t num_tiles = ntx * nty;
    const int32_t tiles_stride = ((num_tiles + 7) / 8) * 8;

    const float half_w = 0.5f * static_cast<float>(W);
    const float half_h = 0.5f * static_cast<float>(H);
    const float inv_tile = 1.0f / static_cast<float>(COARSE_TILE);

    // Align per-core triangle slice to 4 triangles (16 uint16 = 32 bytes)
    // so DataCopy(box_g[tb * 4], ...) is always 32B-aligned and race-free across cores.
    const int32_t t_per_core = (((T + NUM_CORES - 1) / NUM_CORES + 3) / 4) * 4;
    const int32_t boxes_tris_aligned = ((T + 3) / 4) * 4;

    std::vector<uint16_t> boxes(static_cast<size_t>(boxes_tris_aligned) * 4, 0xFFFF);
    std::vector<uint32_t> counts_gm(static_cast<size_t>(NUM_CORES) * tiles_stride, 0);
    std::vector<uint32_t> write_off_gm(static_cast<size_t>(NUM_CORES) * tiles_stride, 0);

    BinningResult res;
    res.tile_offsets.assign(static_cast<size_t>(num_tiles) + 1, 0);

    constexpr size_t CANARY_LEN = 16;
    std::vector<int32_t> out_with_canary(
        static_cast<size_t>(max_bin_entries) + CANARY_LEN,
        static_cast<int32_t>(CANARY_MAGIC)
    );

    // PASS 1: Per-core histogram + TileBox precompute
    for (int32_t cid = 0; cid < NUM_CORES; ++cid) {
        const int32_t t_start = cid * t_per_core;
        const int32_t t_end = std::min(t_start + t_per_core, T);
        std::vector<uint32_t> local_cnt(tiles_stride, 0);

        for (int32_t t = t_start; t < t_end; ++t) {
            const int32_t i0 = tri[t * 3 + 0], i1 = tri[t * 3 + 1], i2 = tri[t * 3 + 2];
            const float w0 = pos[i0 * 4 + 3], w1 = pos[i1 * 4 + 3], w2 = pos[i2 * 4 + 3];
            if (w0 <= 1e-7f || w1 <= 1e-7f || w2 <= 1e-7f) {
                boxes[t * 4 + 0] = 0xFFFF;
                continue;
            }

            const float iw0 = 1.0f / w0, iw1 = 1.0f / w1, iw2 = 1.0f / w2;
            const float sx0 = (pos[i0 * 4 + 0] * iw0 + 1.0f) * half_w;
            const float sy0 = (pos[i0 * 4 + 1] * iw0 + 1.0f) * half_h;
            const float sx1 = (pos[i1 * 4 + 0] * iw1 + 1.0f) * half_w;
            const float sy1 = (pos[i1 * 4 + 1] * iw1 + 1.0f) * half_h;
            const float sx2 = (pos[i2 * 4 + 0] * iw2 + 1.0f) * half_w;
            const float sy2 = (pos[i2 * 4 + 1] * iw2 + 1.0f) * half_h;

            const float min_x = std::min({sx0, sx1, sx2}), max_x = std::max({sx0, sx1, sx2});
            const float min_y = std::min({sy0, sy1, sy2}), max_y = std::max({sy0, sy1, sy2});
            if (max_x < 0.0f || min_x >= static_cast<float>(W) ||
                max_y < 0.0f || min_y >= static_cast<float>(H)) {
                boxes[t * 4 + 0] = 0xFFFF;
                continue;
            }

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
        std::copy(local_cnt.begin(), local_cnt.end(),
                  counts_gm.begin() + static_cast<size_t>(cid) * tiles_stride);
    }

    // PASS 2: Columnar prefix sum in strips of STRIP_TILES
    uint32_t running = 0, overflow = 0;
    for (int32_t t0 = 0; t0 < num_tiles; t0 += STRIP_TILES) {
        const int32_t n = std::min(STRIP_TILES, num_tiles - t0);
        for (int32_t k = 0; k < n; ++k) {
            const int32_t tid = t0 + k;
            res.tile_offsets[tid] = running;
            for (int32_t c = 0; c < NUM_CORES; ++c) {
                const size_t idx = static_cast<size_t>(c) * tiles_stride + tid;
                const uint32_t val = counts_gm[idx];
                write_off_gm[idx] = running;
                if (running + val > max_bin_entries) {
                    overflow = 1;
                    running = max_bin_entries;
                } else {
                    running += val;
                }
            }
        }
    }
    res.tile_offsets[num_tiles] = running;
    res.total_entries = running;
    res.overflow_flag = overflow;

    // PASS 3: Lock-free scatter (reverse core order to verify zero inter-core dependency)
    for (int32_t cid = NUM_CORES - 1; cid >= 0; --cid) {
        const int32_t t_start = cid * t_per_core;
        const int32_t t_end = std::min(t_start + t_per_core, T);
        std::vector<uint32_t> cursor(
            write_off_gm.begin() + static_cast<size_t>(cid) * tiles_stride,
            write_off_gm.begin() + static_cast<size_t>(cid + 1) * tiles_stride
        );
        for (int32_t t = t_start; t < t_end; ++t) {
            const uint16_t x0 = boxes[t * 4 + 0];
            if (x0 == 0xFFFF) continue;
            const uint16_t x1 = boxes[t * 4 + 1], y0 = boxes[t * 4 + 2], y1 = boxes[t * 4 + 3];
            for (int32_t ty = y0; ty <= y1; ++ty) {
                for (int32_t tx = x0; tx <= x1; ++tx) {
                    const int32_t tid = ty * ntx + tx;
                    const uint32_t dst = cursor[tid];
                    if (dst < max_bin_entries) {
                        out_with_canary[dst] = t;
                        cursor[tid] = dst + 1u;
                    }
                }
            }
        }
    }

    for (size_t i = 0; i < CANARY_LEN; ++i) {
        if (out_with_canary[max_bin_entries + i] != static_cast<int32_t>(CANARY_MAGIC))
            res.canary_intact = false;
    }

    res.bin_tris.assign(out_with_canary.begin(), out_with_canary.begin() + res.total_entries);
    return res;
}

std::vector<std::vector<int32_t>> run_bruteforce_binning_ref(
    const std::vector<float>& pos, const std::vector<int32_t>& tri, int32_t H, int32_t W
) {
    const int32_t T = static_cast<int32_t>(tri.size() / 3);
    const int32_t ntx = (W + COARSE_TILE - 1) / COARSE_TILE;
    const int32_t nty = (H + COARSE_TILE - 1) / COARSE_TILE;
    std::vector<std::vector<int32_t>> ref(static_cast<size_t>(ntx) * nty);
    const float half_w = 0.5f * static_cast<float>(W), half_h = 0.5f * static_cast<float>(H);
    const float inv_tile = 1.0f / static_cast<float>(COARSE_TILE);

    for (int32_t t = 0; t < T; ++t) {
        const int32_t i0 = tri[t * 3 + 0], i1 = tri[t * 3 + 1], i2 = tri[t * 3 + 2];
        const float w0 = pos[i0 * 4 + 3], w1 = pos[i1 * 4 + 3], w2 = pos[i2 * 4 + 3];
        if (w0 <= 1e-7f || w1 <= 1e-7f || w2 <= 1e-7f) continue;

        const float sx0 = (pos[i0 * 4 + 0] / w0 + 1.0f) * half_w, sy0 = (pos[i0 * 4 + 1] / w0 + 1.0f) * half_h;
        const float sx1 = (pos[i1 * 4 + 0] / w1 + 1.0f) * half_w, sy1 = (pos[i1 * 4 + 1] / w1 + 1.0f) * half_h;
        const float sx2 = (pos[i2 * 4 + 0] / w2 + 1.0f) * half_w, sy2 = (pos[i2 * 4 + 1] / w2 + 1.0f) * half_h;

        const float min_x = std::min({sx0, sx1, sx2}), max_x = std::max({sx0, sx1, sx2});
        const float min_y = std::min({sy0, sy1, sy2}), max_y = std::max({sy0, sy1, sy2});
        if (max_x < 0.0f || min_x >= static_cast<float>(W) ||
            max_y < 0.0f || min_y >= static_cast<float>(H)) continue;

        int32_t x0 = std::clamp(static_cast<int32_t>(std::floor(min_x * inv_tile)), 0, ntx - 1);
        int32_t x1 = std::clamp(static_cast<int32_t>(std::floor(max_x * inv_tile)), 0, ntx - 1);
        int32_t y0 = std::clamp(static_cast<int32_t>(std::floor(min_y * inv_tile)), 0, nty - 1);
        int32_t y1 = std::clamp(static_cast<int32_t>(std::floor(max_y * inv_tile)), 0, nty - 1);

        for (int32_t ty = y0; ty <= y1; ++ty)
            for (int32_t tx = x0; tx <= x1; ++tx)
                ref[ty * ntx + tx].push_back(t);
    }
    return ref;
}

void generate_scene(int32_t T, uint32_t seed, std::vector<float>& pos, std::vector<int32_t>& tri, bool include_large = false) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> center_d(-1.15f, 1.15f), delta_d(-0.08f, 0.08f), z_d(-0.9f, 0.9f), w_d(0.5f, 2.0f);
    std::uniform_real_distribution<float> large_d(-0.95f, 0.95f);
    pos.resize(static_cast<size_t>(T) * 3 * 4);
    tri.resize(static_cast<size_t>(T) * 3);
    for (int32_t t = 0; t < T; ++t) {
        float cx = center_d(rng), cy = center_d(rng), cz = z_d(rng);
        const bool is_large = include_large && (t % 250 == 0);
        for (int32_t k = 0; k < 3; ++k) {
            int32_t v = t * 3 + k;
            tri[v] = v;
            float w = (t % 97 == 0 && k == 0) ? -0.5f : w_d(rng);
            float x_ndc = is_large ? large_d(rng) : (cx + delta_d(rng));
            float y_ndc = is_large ? large_d(rng) : (cy + delta_d(rng));
            pos[v * 4 + 0] = x_ndc * w;
            pos[v * 4 + 1] = y_ndc * w;
            pos[v * 4 + 2] = cz * w;
            pos[v * 4 + 3] = w;
        }
    }
}

void verify_exact_parity(const char* name, int32_t T, int32_t H, int32_t W, uint32_t seed, bool include_large = false) {
    std::vector<float> pos;
    std::vector<int32_t> tri;
    generate_scene(T, seed, pos, tri, include_large);
    auto t0 = std::chrono::steady_clock::now();
    auto res = run_lockfree_binning_cpu(pos, tri, H, W, 8'000'000u);
    auto t1 = std::chrono::steady_clock::now();
    auto ref = run_bruteforce_binning_ref(pos, tri, H, W);

    assert(res.overflow_flag == 0 && res.canary_intact && res.tile_offsets.size() == ref.size() + 1);
    for (size_t tid = 0; tid < ref.size(); ++tid) {
        uint32_t beg = res.tile_offsets[tid], end = res.tile_offsets[tid + 1];
        assert(end - beg == ref[tid].size());
        for (size_t k = 0; k < ref[tid].size(); ++k) {
            int32_t got = res.bin_tris[beg + k];
            assert(got == ref[tid][k]);
            if (k > 0) assert(got > res.bin_tris[beg + k - 1]);
        }
    }
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("[PASS] %-24s | T=%6d | %4dx%-4d | entries=%7u | cpu_sim=%.2f ms\n",
                name, T, W, H, res.total_entries, ms);
}

void verify_overflow_guard() {
    std::vector<float> pos;
    std::vector<int32_t> tri;
    generate_scene(5000, 1337, pos, tri);
    const uint32_t tiny_cap = 512;
    auto res = run_lockfree_binning_cpu(pos, tri, 512, 512, tiny_cap);
    assert(res.overflow_flag == 1 && res.total_entries == tiny_cap && res.canary_intact && res.bin_tris.size() == tiny_cap);
    std::printf("[PASS] %-24s | cap=%u | overflow_flag=%u | canary=OK\n", "overflow_guard", tiny_cap, res.overflow_flag);
}

int main() {
    verify_exact_parity("empty_geometry",     0,      512, 512, 1);
    verify_exact_parity("tiny_below_32cores", 13,     512, 512, 2);
    verify_exact_parity("unaligned_tri_137",  137,    512, 512, 7, true);
    verify_exact_parity("non_aligned_res",    5000,   377, 523, 3);
    verify_exact_parity("scale_10k_512",      10000,  512, 512, 42);
    verify_exact_parity("scale_100k_512",     100000, 512, 512, 99);
    verify_exact_parity("scale_100k_1024",    100000, 1024, 1024, 123);
    verify_exact_parity("scale_50k_2048_strip", 50000, 2048, 2048, 2026, true);
    verify_overflow_guard();
    std::printf("ALL LOCK-FREE BINNING TESTS PASSED.\n");
    return 0;
}
