// Offline CPU verification for Zero-Atomic Texel-Space Tile Binning (texture_bwd v0.2.0-b).
// Simulates 32 AIV cores binning active pixels into 32x32 texel tiles, accumulating
// dL/dtex locally in private 12 KB UB tiles without any atomics, and verifies exact parity
// against the dense FP64 oracle for WRAP, CLAMP, 512x512, and multi-view (B=4).

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

constexpr int32_t NUM_CORES = 32;
constexpr int32_t TEXEL_TILE = 32;
constexpr int32_t STRIP_TILES = 256;

enum class BoundaryMode : int { WRAP = 0, CLAMP = 1 };

inline int32_t wrap_idx(int32_t i, int32_t n) {
    int32_t r = i % n;
    return (r < 0) ? (r + n) : r;
}

inline int32_t clamp_idx(int32_t i, int32_t n) {
    return (i < 0) ? 0 : (i >= n ? (n - 1) : i);
}

inline int32_t map_idx(int32_t i, int32_t n, BoundaryMode mode) {
    return (mode == BoundaryMode::WRAP) ? wrap_idx(i, n) : clamp_idx(i, n);
}

static void texture_bwd_dense_fp64(
    const std::vector<double>& tex, int32_t Th, int32_t Tw,
    const std::vector<double>& uv, const std::vector<int32_t>& tri_id,
    const std::vector<double>& d_out, int32_t N, BoundaryMode mode,
    std::vector<double>& d_tex, std::vector<double>& d_uv) {
    d_tex.assign(static_cast<size_t>(3) * Th * Tw, 0.0);
    d_uv.assign(static_cast<size_t>(2) * N, 0.0);
    const int32_t plane_tex = Th * Tw;

    for (int32_t p = 0; p < N; ++p) {
        if (tri_id[p] <= 0) continue;
        double cx = uv[0 * N + p] * Tw - 0.5;
        double cy = uv[1 * N + p] * Th - 0.5;
        int32_t ix0 = static_cast<int32_t>(std::floor(cx));
        int32_t iy0 = static_cast<int32_t>(std::floor(cy));
        double fx = cx - ix0, fy = cy - iy0;

        int32_t x0 = map_idx(ix0, Tw, mode), x1 = map_idx(ix0 + 1, Tw, mode);
        int32_t y0 = map_idx(iy0, Th, mode), y1 = map_idx(iy0 + 1, Th, mode);

        double w00 = (1.0 - fx) * (1.0 - fy), w10 = fx * (1.0 - fy);
        double w01 = (1.0 - fx) * fy, w11 = fx * fy;

        double du = 0.0, dv = 0.0;
        for (int32_t c = 0; c < 3; ++c) {
            int32_t c_off = c * plane_tex;
            double g = d_out[c * N + p];
            d_tex[c_off + y0 * Tw + x0] += g * w00;
            d_tex[c_off + y0 * Tw + x1] += g * w10;
            d_tex[c_off + y1 * Tw + x0] += g * w01;
            d_tex[c_off + y1 * Tw + x1] += g * w11;

            double t00 = tex[c_off + y0 * Tw + x0], t10 = tex[c_off + y0 * Tw + x1];
            double t01 = tex[c_off + y1 * Tw + x0], t11 = tex[c_off + y1 * Tw + x1];
            du += g * ((1.0 - fy) * (t10 - t00) + fy * (t11 - t01)) * Tw;
            dv += g * ((1.0 - fx) * (t01 - t00) + fx * (t11 - t10)) * Th;
        }
        d_uv[0 * N + p] = du;
        d_uv[1 * N + p] = dv;
    }
}

static void texture_bwd_texel_binned_cpu(
    int32_t Th, int32_t Tw,
    const std::vector<double>& uv, const std::vector<int32_t>& tri_id,
    const std::vector<double>& d_out, int32_t N, BoundaryMode mode,
    std::vector<double>& d_tex) {
    const int32_t ntx = (Tw + TEXEL_TILE - 1) / TEXEL_TILE;
    const int32_t nty = (Th + TEXEL_TILE - 1) / TEXEL_TILE;
    const int32_t num_tiles = ntx * nty;
    const int32_t tiles_stride = ((num_tiles + 7) / 8) * 8;
    const int32_t p_per_core = (((N + NUM_CORES - 1) / NUM_CORES + 3) / 4) * 4;
    const int32_t plane_tex = Th * Tw;

    // For each active pixel, store up to 4 unique texel tiles it touches:
    // Note: in WRAP mode across seam, x0=Tw-1 and x1=0 can be in different tiles (max 4 tiles).
    struct PixelTileMask {
        int32_t tile_ids[4];
        int32_t count;
    };
    std::vector<PixelTileMask> p_masks(N);
    std::vector<uint32_t> counts_gm(static_cast<size_t>(NUM_CORES) * tiles_stride, 0);
    std::vector<uint32_t> write_off_gm(static_cast<size_t>(NUM_CORES) * tiles_stride, 0);
    std::vector<uint32_t> tile_offsets(static_cast<size_t>(num_tiles) + 1, 0);

    // PASS 1: Count active pixels per 32x32 texel tile (0 atomics)
    for (int32_t cid = 0; cid < NUM_CORES; ++cid) {
        int32_t p_start = cid * p_per_core;
        int32_t p_end = std::min(p_start + p_per_core, N);
        std::vector<uint32_t> local_cnt(tiles_stride, 0);

        for (int32_t p = p_start; p < p_end; ++p) {
            if (tri_id[p] <= 0) {
                p_masks[p].count = 0;
                continue;
            }
            double cx = uv[0 * N + p] * Tw - 0.5;
            double cy = uv[1 * N + p] * Th - 0.5;
            int32_t ix0 = static_cast<int32_t>(std::floor(cx));
            int32_t iy0 = static_cast<int32_t>(std::floor(cy));

            int32_t tx0 = map_idx(ix0, Tw, mode) / TEXEL_TILE;
            int32_t tx1 = map_idx(ix0 + 1, Tw, mode) / TEXEL_TILE;
            int32_t ty0 = map_idx(iy0, Th, mode) / TEXEL_TILE;
            int32_t ty1 = map_idx(iy0 + 1, Th, mode) / TEXEL_TILE;

            int32_t cands[4] = {ty0 * ntx + tx0, ty0 * ntx + tx1, ty1 * ntx + tx0, ty1 * ntx + tx1};
            int32_t uniq_cnt = 0;
            for (int i = 0; i < 4; ++i) {
                bool dup = false;
                for (int j = 0; j < uniq_cnt; ++j) {
                    if (p_masks[p].tile_ids[j] == cands[i]) { dup = true; break; }
                }
                if (!dup) {
                    p_masks[p].tile_ids[uniq_cnt++] = cands[i];
                    local_cnt[cands[i]] += 1u;
                }
            }
            p_masks[p].count = uniq_cnt;
        }
        std::copy(local_cnt.begin(), local_cnt.end(), counts_gm.begin() + static_cast<size_t>(cid) * tiles_stride);
    }

    // PASS 2: Columnar prefix sum (identical to bin_prefix_sum_kernel)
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
    std::vector<int32_t> bin_pixels(running, 0);

    // PASS 3: Lock-free scatter of pixel IDs into texel tiles
    for (int32_t cid = 0; cid < NUM_CORES; ++cid) {
        int32_t p_start = cid * p_per_core;
        int32_t p_end = std::min(p_start + p_per_core, N);
        std::vector<uint32_t> cursor(
            write_off_gm.begin() + static_cast<size_t>(cid) * tiles_stride,
            write_off_gm.begin() + static_cast<size_t>(cid + 1) * tiles_stride
        );
        for (int32_t p = p_start; p < p_end; ++p) {
            for (int i = 0; i < p_masks[p].count; ++i) {
                int32_t tid = p_masks[p].tile_ids[i];
                bin_pixels[cursor[tid]++] = p;
            }
        }
    }

    // PASS 4: Each core owns disjoint 32x32 texel tiles -> 12 KB UB local accumulation, 0 atomics
    d_tex.assign(static_cast<size_t>(3) * plane_tex, 0.0);
    for (int32_t tid = 0; tid < num_tiles; ++tid) {
        int32_t ty = tid / ntx, tx = tid % ntx;
        int32_t xStart = tx * TEXEL_TILE, yStart = ty * TEXEL_TILE;
        int32_t tw = std::min(TEXEL_TILE, Tw - xStart);
        int32_t th = std::min(TEXEL_TILE, Th - yStart);

        // Private 12 KB UB tile: [3, 32, 32]
        std::vector<double> local_tile(3 * TEXEL_TILE * TEXEL_TILE, 0.0);

        uint32_t beg = tile_offsets[tid], end = tile_offsets[tid + 1];
        for (uint32_t bi = beg; bi < end; ++bi) {
            int32_t p = bin_pixels[bi];
            double cx = uv[0 * N + p] * Tw - 0.5;
            double cy = uv[1 * N + p] * Th - 0.5;
            int32_t ix0 = static_cast<int32_t>(std::floor(cx));
            int32_t iy0 = static_cast<int32_t>(std::floor(cy));
            double fx = cx - ix0, fy = cy - iy0;

            int32_t x0 = map_idx(ix0, Tw, mode), x1 = map_idx(ix0 + 1, Tw, mode);
            int32_t y0 = map_idx(iy0, Th, mode), y1 = map_idx(iy0 + 1, Th, mode);

            double w00 = (1.0 - fx) * (1.0 - fy), w10 = fx * (1.0 - fy);
            double w01 = (1.0 - fx) * fy, w11 = fx * fy;

            int32_t xs[4] = {x0, x1, x0, x1};
            int32_t ys[4] = {y0, y0, y1, y1};
            double ws[4] = {w00, w10, w01, w11};

            for (int k = 0; k < 4; ++k) {
                int32_t lx = xs[k] - xStart;
                int32_t ly = ys[k] - yStart;
                if (lx >= 0 && lx < tw && ly >= 0 && ly < th) {
                    for (int32_t c = 0; c < 3; ++c) {
                        local_tile[(c * TEXEL_TILE + ly) * TEXEL_TILE + lx] += d_out[c * N + p] * ws[k];
                    }
                }
            }
        }

        // Clean 32B-aligned row DataCopy out to global d_tex
        for (int32_t c = 0; c < 3; ++c) {
            for (int32_t r = 0; r < th; ++r) {
                for (int32_t col = 0; col < tw; ++col) {
                    d_tex[c * plane_tex + (yStart + r) * Tw + (xStart + col)] =
                        local_tile[(c * TEXEL_TILE + r) * TEXEL_TILE + col];
                }
            }
        }
    }
}

static void verify_case(const char* name, int32_t Th, int32_t Tw, int32_t B, int32_t H, int32_t W, BoundaryMode mode, uint32_t seed) {
    int32_t N = B * H * W;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> val_d(0.05, 0.95), uv_d(-0.25, 1.25), grad_d(-1.0, 1.0);

    std::vector<double> tex(static_cast<size_t>(3) * Th * Tw);
    std::vector<double> uv(static_cast<size_t>(2) * N);
    std::vector<double> d_out(static_cast<size_t>(3) * N);
    std::vector<int32_t> tri_id(N);

    for (auto& x : tex) x = val_d(rng);
    for (auto& x : d_out) x = grad_d(rng);
    for (int32_t p = 0; p < N; ++p) {
        tri_id[p] = (p % 6 == 0) ? 0 : 1;
        uv[0 * N + p] = uv_d(rng);
        uv[1 * N + p] = uv_d(rng);
    }

    std::vector<double> d_tex_ref, d_uv_ref, d_tex_bin;
    texture_bwd_dense_fp64(tex, Th, Tw, uv, tri_id, d_out, N, mode, d_tex_ref, d_uv_ref);
    texture_bwd_texel_binned_cpu(Th, Tw, uv, tri_id, d_out, N, mode, d_tex_bin);

    double max_err = 0.0;
    for (size_t i = 0; i < d_tex_ref.size(); ++i) {
        max_err = std::max(max_err, std::abs(d_tex_ref[i] - d_tex_bin[i]));
    }
    assert(max_err < 1e-11);
    std::printf("[PASS] %-22s | tex=%3dx%-3d B=%d %3dx%-3d | dtex_max_err=%.2e\n",
                name, Tw, Th, B, W, H, max_err);
}

int main() {
    verify_case("wrap_128_tex128",      128, 128, 1, 128, 128, BoundaryMode::WRAP,  1);
    verify_case("clamp_128_tex128",     128, 128, 1, 128, 128, BoundaryMode::CLAMP, 2);
    verify_case("wrap_512_tex512",      512, 512, 1, 512, 512, BoundaryMode::WRAP,  3);
    verify_case("multiview_B4_256",     512, 512, 4, 256, 256, BoundaryMode::WRAP,  4);
    verify_case("non_aligned_tex_77",    77,  91, 2, 100, 100, BoundaryMode::CLAMP, 5);
    std::printf("ALL ZERO-ATOMIC TEXEL BINNING TESTS PASSED.\n");
    return 0;
}
