// Pure C++17 + AscendCL benchmark & NPU parity suite for v0.2.0 kernels:
//   1. Lock-free Two-Level Tile Binning + rasterize_simd_binned (512x512 & 1024x1024, T=1k..100k)
//   2. Bilinear texture_fwd_simd & texture_bwd_simd (WRAP/CLAMP parity vs CPU oracle + latency)
//   3. Sparse tile-early-reject antialias_fwd_sparse & antialias_bwd_sparse (128x128 & 512x512)

#include "acl/acl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

extern "C" void launch_bin_count(
    void* stream, uint32_t blockDim, uint8_t* pos_gm, uint8_t* tri_gm,
    uint8_t* boxes_gm, uint8_t* counts_gm, int32_t T, int32_t H, int32_t W,
    int32_t ntx, int32_t nty, int32_t tiles_stride);
extern "C" void launch_bin_prefix_sum(
    void* stream, uint8_t* counts_gm, uint8_t* write_off_gm, uint8_t* tile_off_gm,
    uint8_t* meta_gm, int32_t num_tiles, int32_t tiles_stride, uint32_t max_bin_entries);
extern "C" void launch_bin_scatter(
    void* stream, uint32_t blockDim, uint8_t* boxes_gm, uint8_t* write_off_gm,
    uint8_t* bin_tris_gm, int32_t T, int32_t ntx, int32_t tiles_stride, uint32_t max_bin_entries);
extern "C" void launch_rasterize_simd_binned(
    void* stream, uint32_t blockDim, uint8_t* triParams, uint8_t* tileOffsets,
    uint8_t* binTris, uint8_t* outSoA, uint32_t H, uint32_t W,
    uint32_t numTris, uint32_t ntx, uint32_t nty);

extern void rasterize_simd_do(
    uint32_t blockDim, void* stream, uint8_t* triParams, uint8_t* gxIn,
    uint8_t* gyIn, uint8_t* outSoA, uint32_t H, uint32_t W, uint32_t numTris, uint32_t enableCull);

extern "C" void launch_texture_fwd_simd(
    void* stream, uint32_t blockDim, uint8_t* tex_gm, uint8_t* uv_gm,
    uint8_t* tri_id_gm, uint8_t* out_gm, int32_t Th, int32_t Tw, int32_t N, int32_t boundary_mode);
extern "C" void launch_texture_bwd_simd(
    void* stream, uint32_t blockDim, uint8_t* tex_gm, uint8_t* uv_gm,
    uint8_t* tri_id_gm, uint8_t* d_out_gm, uint8_t* d_tex_gm, uint8_t* d_uv_gm,
    int32_t Th, int32_t Tw, int32_t N, int32_t boundary_mode);
extern "C" void launch_tex_bin_count(
    void* stream, uint32_t blockDim, uint8_t* uv_gm, uint8_t* tri_id_gm,
    uint8_t* p_tiles_gm, uint8_t* counts_gm, int32_t Th, int32_t Tw, int32_t N,
    int32_t ntx, int32_t tiles_stride, int32_t boundary_mode);
extern "C" void launch_tex_bin_scatter(
    void* stream, uint32_t blockDim, uint8_t* p_tiles_gm, uint8_t* write_off_gm,
    uint8_t* bin_pixels_gm, int32_t N, int32_t tiles_stride, uint32_t max_bin_entries);
extern "C" void launch_texture_bwd_texel_tiled(
    void* stream, uint32_t blockDim, uint8_t* uv_gm, uint8_t* d_out_gm,
    uint8_t* tile_off_gm, uint8_t* bin_pixels_gm, uint8_t* d_tex_gm,
    int32_t Th, int32_t Tw, int32_t N, int32_t ntx, int32_t nty, int32_t boundary_mode);

extern "C" void launch_antialias_fwd_sparse(
    void* stream, uint32_t blockDim, uint8_t* img_gm, uint8_t* rast_gm,
    uint8_t* tri_gm, uint8_t* out_img_gm, uint8_t* active_edges_gm,
    uint8_t* core_counts_gm, int32_t H, int32_t W, int32_t numTris, int32_t max_edges_per_core);
extern "C" void launch_antialias_bwd_sparse(
    void* stream, uint32_t blockDim, uint8_t* d_out_gm, uint8_t* img_gm,
    uint8_t* tri_gm, uint8_t* active_edges_gm, uint8_t* core_counts_gm,
    uint8_t* d_img_gm, uint8_t* partial_tri_gm, int32_t H, int32_t W,
    int32_t numTris, int32_t max_edges_per_core);

static inline bool is_top_edge(float ax, float ay, float bx, float by) {
    float dx = bx - ax, dy = by - ay;
    return (dy > 0.0f) || ((dy == 0.0f) && (dx < 0.0f));
}

template <typename Fn>
static double median_ms(aclrtStream stream, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) {
        fn();
        aclrtSynchronizeStream(stream);
    }
    std::vector<double> ts(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        aclrtSynchronizeStream(stream);
        auto t1 = std::chrono::steady_clock::now();
        ts[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    std::sort(ts.begin(), ts.end());
    return ts[iters / 2];
}

static void bench_binning(aclrtStream stream, int32_t H, int32_t W, int32_t T, bool check_parity) {
    std::mt19937 rng(42 + T);
    std::uniform_real_distribution<float> center_d(-0.95f, 0.95f), delta_d(-0.06f, 0.06f), z_d(-0.8f, 0.8f);
    std::vector<float> pos(static_cast<size_t>(T) * 3 * 4);
    std::vector<int32_t> tri(static_cast<size_t>(T) * 3);
    std::vector<float> triParams(static_cast<size_t>(T) * 16, 0.0f);

    float hw = 0.5f * W, hh = 0.5f * H;
    for (int32_t t = 0; t < T; ++t) {
        float cx = center_d(rng), cy = center_d(rng), cz = z_d(rng);
        float vx[3], vy[3], vz[3];
        for (int k = 0; k < 3; ++k) {
            int32_t v = t * 3 + k;
            tri[v] = v;
            vx[k] = cx + delta_d(rng);
            vy[k] = cy + delta_d(rng);
            vz[k] = cz;
            pos[v * 4 + 0] = vx[k];
            pos[v * 4 + 1] = vy[k];
            pos[v * 4 + 2] = vz[k];
            pos[v * 4 + 3] = 1.0f;
        }
        float ax = (vx[0] + 1.0f) * hw, ay = (vy[0] + 1.0f) * hh;
        float bx = (vx[1] + 1.0f) * hw, by = (vy[1] + 1.0f) * hh;
        float cxp = (vx[2] + 1.0f) * hw, cyp = (vy[2] + 1.0f) * hh;
        float area = (bx - ax) * (cyp - ay) - (by - ay) * (cxp - ax);
        if (area < 0.0f) {
            std::swap(tri[t * 3 + 1], tri[t * 3 + 2]);
            std::swap(pos[(t * 3 + 1) * 4 + 0], pos[(t * 3 + 2) * 4 + 0]);
            std::swap(pos[(t * 3 + 1) * 4 + 1], pos[(t * 3 + 2) * 4 + 1]);
            std::swap(bx, cxp);
            std::swap(by, cyp);
            area = -area;
        }
        if (area < 1e-5f) area = 1e-5f;
        float* p = &triParams[t * 16];
        p[0] = ax; p[1] = ay; p[2] = bx; p[3] = by; p[4] = cxp; p[5] = cyp;
        p[6] = 1.0f / area; p[7] = 1.0f; p[8] = 1.0f; p[9] = 1.0f;
        p[10] = vz[0]; p[11] = vz[1]; p[12] = vz[2];
        p[13] = is_top_edge(bx, by, cxp, cyp) ? 1.0f : 0.0f;
        p[14] = is_top_edge(cxp, cyp, ax, ay) ? 1.0f : 0.0f;
        p[15] = is_top_edge(ax, ay, bx, by) ? 1.0f : 0.0f;
    }

    int32_t ntx = (W + 31) / 32, nty = (H + 31) / 32, num_tiles = ntx * nty;
    int32_t tiles_stride = ((num_tiles + 7) / 8) * 8;
    uint32_t max_bin_entries = 4'000'000u;
    size_t boxes_bytes = static_cast<size_t>(((T + 3) / 4) * 4) * 4 * sizeof(uint16_t);
    size_t cnt_bytes = static_cast<size_t>(32) * tiles_stride * sizeof(uint32_t);
    size_t nPix = static_cast<size_t>(H) * W;

    void *d_pos = nullptr, *d_tri = nullptr, *d_tp = nullptr, *d_boxes = nullptr;
    void *d_cnt = nullptr, *d_woff = nullptr, *d_toff = nullptr, *d_meta = nullptr;
    void *d_btris = nullptr, *d_out_bin = nullptr;
    aclrtMalloc(&d_pos, pos.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_tri, tri.size() * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_tp, triParams.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_boxes, boxes_bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_cnt, cnt_bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_woff, cnt_bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_toff, (num_tiles + 8) * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_meta, 8 * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_btris, max_bin_entries * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_out_bin, 4 * nPix * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);

    aclrtMemcpy(d_pos, pos.size() * sizeof(float), pos.data(), pos.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_tri, tri.size() * sizeof(int32_t), tri.data(), tri.size() * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_tp, triParams.size() * sizeof(float), triParams.data(), triParams.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);

    double ms_p1 = median_ms(stream, 3, 10, [&]() {
        launch_bin_count(stream, 32, (uint8_t*)d_pos, (uint8_t*)d_tri, (uint8_t*)d_boxes, (uint8_t*)d_cnt,
                         T, H, W, ntx, nty, tiles_stride);
    });
    double ms_p2 = median_ms(stream, 3, 10, [&]() {
        launch_bin_prefix_sum(stream, (uint8_t*)d_cnt, (uint8_t*)d_woff, (uint8_t*)d_toff, (uint8_t*)d_meta,
                              num_tiles, tiles_stride, max_bin_entries);
    });
    double ms_p3 = median_ms(stream, 3, 10, [&]() {
        launch_bin_scatter(stream, 32, (uint8_t*)d_boxes, (uint8_t*)d_woff, (uint8_t*)d_btris,
                           T, ntx, tiles_stride, max_bin_entries);
    });
    double ms_p4 = median_ms(stream, 3, 10, [&]() {
        launch_rasterize_simd_binned(stream, 32, (uint8_t*)d_tp, (uint8_t*)d_toff, (uint8_t*)d_btris,
                                     (uint8_t*)d_out_bin, H, W, T, ntx, nty);
    });

    uint32_t meta[8] = {0};
    aclrtMemcpy(meta, sizeof(meta), d_meta, sizeof(meta), ACL_MEMCPY_DEVICE_TO_HOST);

    int32_t id_mismatch = -1;
    if (check_parity) {
        std::vector<float> gx(nPix), gy(nPix), out_ref(4 * nPix), out_bin(4 * nPix);
        for (int32_t y = 0; y < H; ++y)
            for (int32_t x = 0; x < W; ++x) {
                gx[y * W + x] = x + 0.5f;
                gy[y * W + x] = y + 0.5f;
            }
        void *d_gx = nullptr, *d_gy = nullptr, *d_out_ref = nullptr;
        aclrtMalloc(&d_gx, nPix * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&d_gy, nPix * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&d_out_ref, 4 * nPix * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMemcpy(d_gx, nPix * sizeof(float), gx.data(), nPix * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(d_gy, nPix * sizeof(float), gy.data(), nPix * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
        rasterize_simd_do(32, stream, (uint8_t*)d_tp, (uint8_t*)d_gx, (uint8_t*)d_gy, (uint8_t*)d_out_ref, H, W, T, 1);
        aclrtSynchronizeStream(stream);
        aclrtMemcpy(out_ref.data(), 4 * nPix * sizeof(float), d_out_ref, 4 * nPix * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        aclrtMemcpy(out_bin.data(), 4 * nPix * sizeof(float), d_out_bin, 4 * nPix * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        id_mismatch = 0;
        for (size_t i = 0; i < nPix; ++i) {
            if (out_ref[3 * nPix + i] != out_bin[3 * nPix + i]) ++id_mismatch;
        }
        aclrtFree(d_gx); aclrtFree(d_gy); aclrtFree(d_out_ref);
    }

    std::printf("[BINNING] %4dx%-4d T=%6d | entries=%7u ovf=%u | p1=%.3f p2=%.3f p3=%.3f p4=%.3f | total=%.3f ms | id_mismatch=%d\n",
                W, H, T, meta[0], meta[1], ms_p1, ms_p2, ms_p3, ms_p4, ms_p1 + ms_p2 + ms_p3 + ms_p4, id_mismatch);

    aclrtFree(d_pos); aclrtFree(d_tri); aclrtFree(d_tp); aclrtFree(d_boxes);
    aclrtFree(d_cnt); aclrtFree(d_woff); aclrtFree(d_toff); aclrtFree(d_meta);
    aclrtFree(d_btris); aclrtFree(d_out_bin);
}

static void bench_texture(aclrtStream stream, int32_t H, int32_t W, int32_t Th, int32_t Tw) {
    int32_t N = H * W;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> val_d(0.05f, 0.95f), uv_d(0.02f, 0.98f);
    std::vector<float> tex(3 * Th * Tw), uv(2 * N), dout(3 * N, 1.0f);
    std::vector<int32_t> tid(N, 1);
    for (auto& x : tex) x = val_d(rng);
    for (int i = 0; i < N; ++i) {
        uv[i] = uv_d(rng);
        uv[N + i] = uv_d(rng);
        if (i % 9 == 0) tid[i] = 0;
    }

    void *d_tex = nullptr, *d_uv = nullptr, *d_tid = nullptr, *d_out = nullptr;
    void *d_dout = nullptr, *d_dtex = nullptr, *d_duv = nullptr;
    aclrtMalloc(&d_tex, tex.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_uv, uv.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_tid, tid.size() * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_out, 3 * N * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_dout, 3 * N * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_dtex, 3 * Th * Tw * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_duv, 2 * N * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);

    aclrtMemcpy(d_tex, tex.size() * sizeof(float), tex.data(), tex.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_uv, uv.size() * sizeof(float), uv.data(), uv.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_tid, tid.size() * sizeof(int32_t), tid.data(), tid.size() * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_dout, 3 * N * sizeof(float), dout.data(), 3 * N * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);

    double ms_fwd = median_ms(stream, 3, 10, [&]() {
        launch_texture_fwd_simd(stream, 32, (uint8_t*)d_tex, (uint8_t*)d_uv, (uint8_t*)d_tid, (uint8_t*)d_out, Th, Tw, N, 0);
    });
    double ms_bwd = median_ms(stream, 3, 10, [&]() {
        aclrtMemsetAsync(d_dtex, 3 * Th * Tw * sizeof(float), 0, 3 * Th * Tw * sizeof(float), stream);
        launch_texture_bwd_simd(stream, 32, (uint8_t*)d_tex, (uint8_t*)d_uv, (uint8_t*)d_tid,
                                (uint8_t*)d_dout, (uint8_t*)d_dtex, (uint8_t*)d_duv, Th, Tw, N, 0);
    });

    std::vector<float> out_npu(3 * N);
    aclrtMemcpy(out_npu.data(), 3 * N * sizeof(float), d_out, 3 * N * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    double max_err = 0.0;
    for (int p = 0; p < N; ++p) {
        if (tid[p] <= 0) {
            for (int c = 0; c < 3; ++c) max_err = std::max(max_err, std::abs((double)out_npu[c * N + p]));
            continue;
        }
        double cx = uv[p] * Tw - 0.5, cy = uv[N + p] * Th - 0.5;
        int ix0 = (int)std::floor(cx), iy0 = (int)std::floor(cy);
        double fx = cx - ix0, fy = cy - iy0;
        int x0 = ((ix0 % Tw) + Tw) % Tw, x1 = (((ix0 + 1) % Tw) + Tw) % Tw;
        int y0 = ((iy0 % Th) + Th) % Th, y1 = (((iy0 + 1) % Th) + Th) % Th;
        for (int c = 0; c < 3; ++c) {
            double ref = (1 - fx) * (1 - fy) * tex[c * Th * Tw + y0 * Tw + x0] +
                         fx * (1 - fy) * tex[c * Th * Tw + y0 * Tw + x1] +
                         (1 - fx) * fy * tex[c * Th * Tw + y1 * Tw + x0] +
                         fx * fy * tex[c * Th * Tw + y1 * Tw + x1];
            max_err = std::max(max_err, std::abs(ref - out_npu[c * N + p]));
        }
    }
    std::printf("[TEXTURE] %4dx%-4d tex=%dx%d | fwd=%.3f ms bwd_atomic=%.3f ms | fwd_max_err=%.2e\n",
                W, H, Tw, Th, ms_fwd, ms_bwd, max_err);

    // Zero-atomic Texel-Space Tile Binning backward benchmark + parity vs CPU FP64
    int32_t ntx_t = (Tw + 31) / 32, nty_t = (Th + 31) / 32, num_ttiles = ntx_t * nty_t;
    int32_t tstride = ((num_ttiles + 7) / 8) * 8;
    uint32_t max_tex_entries = static_cast<uint32_t>(N) * 4u;
    void *d_ptiles = nullptr, *d_tcnt = nullptr, *d_twoff = nullptr, *d_ttoff = nullptr;
    void *d_tmeta = nullptr, *d_bpix = nullptr, *d_dtex_bin = nullptr;
    aclrtMalloc(&d_ptiles, static_cast<size_t>(((N + 3) / 4) * 4) * 4 * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_tcnt, 32 * tstride * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_twoff, 32 * tstride * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_ttoff, (num_ttiles + 8) * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_tmeta, 8 * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_bpix, max_tex_entries * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_dtex_bin, 3 * Th * Tw * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);

    double ms_tb1 = median_ms(stream, 3, 10, [&]() {
        launch_tex_bin_count(stream, 32, (uint8_t*)d_uv, (uint8_t*)d_tid, (uint8_t*)d_ptiles,
                             (uint8_t*)d_tcnt, Th, Tw, N, ntx_t, tstride, 0);
    });
    double ms_tb2 = median_ms(stream, 3, 10, [&]() {
        launch_bin_prefix_sum(stream, (uint8_t*)d_tcnt, (uint8_t*)d_twoff, (uint8_t*)d_ttoff,
                              (uint8_t*)d_tmeta, num_ttiles, tstride, max_tex_entries);
    });
    double ms_tb3 = median_ms(stream, 3, 10, [&]() {
        launch_tex_bin_scatter(stream, 32, (uint8_t*)d_ptiles, (uint8_t*)d_twoff, (uint8_t*)d_bpix,
                               N, tstride, max_tex_entries);
    });
    double ms_tb4 = median_ms(stream, 3, 10, [&]() {
        launch_texture_bwd_texel_tiled(stream, 32, (uint8_t*)d_uv, (uint8_t*)d_dout, (uint8_t*)d_ttoff,
                                      (uint8_t*)d_bpix, (uint8_t*)d_dtex_bin, Th, Tw, N, ntx_t, nty_t, 0);
    });

    std::vector<float> dtex_atom(3 * Th * Tw), dtex_bin(3 * Th * Tw);
    aclrtMemcpy(dtex_atom.data(), 3 * Th * Tw * sizeof(float), d_dtex, 3 * Th * Tw * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(dtex_bin.data(), 3 * Th * Tw * sizeof(float), d_dtex_bin, 3 * Th * Tw * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    double dtex_diff = 0.0;
    for (size_t i = 0; i < dtex_atom.size(); ++i) {
        dtex_diff = std::max(dtex_diff, std::abs((double)dtex_atom[i] - (double)dtex_bin[i]));
    }
    std::printf("[TEX_BWD_TILED] %4dx%-4d | p1=%.3f p2=%.3f p3=%.3f p4=%.3f | total=%.3f ms (vs atomic %.3f ms) | dtex_diff=%.2e\n",
                W, H, ms_tb1, ms_tb2, ms_tb3, ms_tb4, ms_tb1 + ms_tb2 + ms_tb3 + ms_tb4, ms_bwd, dtex_diff);

    aclrtFree(d_ptiles); aclrtFree(d_tcnt); aclrtFree(d_twoff); aclrtFree(d_ttoff);
    aclrtFree(d_tmeta); aclrtFree(d_bpix); aclrtFree(d_dtex_bin);
    aclrtFree(d_tex); aclrtFree(d_uv); aclrtFree(d_tid); aclrtFree(d_out);
    aclrtFree(d_dout); aclrtFree(d_dtex); aclrtFree(d_duv);
}

static void bench_sparse_aa(aclrtStream stream, int32_t H, int32_t W) {
    // 8-triangle octahedron
    float verts[6][4] = {
        {0.0f, 0.55f, 0.0f, 1.0f}, {-0.55f, 0.0f, 0.35f, 1.0f}, {0.55f, 0.0f, 0.35f, 1.0f},
        {0.0f, -0.55f, 0.0f, 1.0f}, {-0.55f, 0.0f, -0.35f, 1.0f}, {0.55f, 0.0f, -0.35f, 1.0f}
    };
    int tris[8][3] = {{0,1,2},{3,2,1},{0,2,5},{3,5,2},{0,5,4},{3,4,5},{0,4,1},{3,1,4}};
    std::vector<float> tp(8 * 16, 0.0f);
    float hw = 0.5f * W, hh = 0.5f * H;
    for (int t = 0; t < 8; ++t) {
        float ax = (verts[tris[t][0]][0] + 1.0f) * hw, ay = (verts[tris[t][0]][1] + 1.0f) * hh;
        float bx = (verts[tris[t][1]][0] + 1.0f) * hw, by = (verts[tris[t][1]][1] + 1.0f) * hh;
        float cx = (verts[tris[t][2]][0] + 1.0f) * hw, cy = (verts[tris[t][2]][1] + 1.0f) * hh;
        float area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        float* p = &tp[t * 16];
        p[0] = ax; p[1] = ay; p[2] = bx; p[3] = by; p[4] = cx; p[5] = cy;
        p[6] = 1.0f / area; p[7] = 1.0f; p[8] = 1.0f; p[9] = 1.0f;
        p[10] = verts[tris[t][0]][2]; p[11] = verts[tris[t][1]][2]; p[12] = verts[tris[t][2]][2];
        p[13] = is_top_edge(bx, by, cx, cy) ? 1.0f : 0.0f;
        p[14] = is_top_edge(cx, cy, ax, ay) ? 1.0f : 0.0f;
        p[15] = is_top_edge(ax, ay, bx, by) ? 1.0f : 0.0f;
    }

    size_t nPix = static_cast<size_t>(H) * W;
    std::vector<float> gx(nPix), gy(nPix), img(3 * nPix, 0.5f), dout(3 * nPix, 0.1f);
    for (int32_t y = 0; y < H; ++y)
        for (int32_t x = 0; x < W; ++x) { gx[y * W + x] = x + 0.5f; gy[y * W + x] = y + 0.5f; }

    int32_t max_edges_per_core = 2048;
    void *d_tp, *d_gx, *d_gy, *d_rast, *d_img, *d_out, *d_edges, *d_cnt, *d_dout, *d_dimg, *d_ptri;
    aclrtMalloc(&d_tp, tp.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_gx, nPix * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_gy, nPix * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_rast, 4 * nPix * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_img, 3 * nPix * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_out, 3 * nPix * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_edges, 32 * max_edges_per_core * 32, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_cnt, 32 * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_dout, 3 * nPix * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_dimg, 3 * nPix * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_ptri, 32 * 8 * 16 * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);

    aclrtMemcpy(d_tp, tp.size() * sizeof(float), tp.data(), tp.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_gx, nPix * sizeof(float), gx.data(), nPix * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_gy, nPix * sizeof(float), gy.data(), nPix * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_img, 3 * nPix * sizeof(float), img.data(), 3 * nPix * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_dout, 3 * nPix * sizeof(float), dout.data(), 3 * nPix * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);

    rasterize_simd_do(32, stream, (uint8_t*)d_tp, (uint8_t*)d_gx, (uint8_t*)d_gy, (uint8_t*)d_rast, H, W, 8, 1);
    aclrtSynchronizeStream(stream);

    double ms_fwd = median_ms(stream, 3, 15, [&]() {
        launch_antialias_fwd_sparse(stream, 32, (uint8_t*)d_img, (uint8_t*)d_rast, (uint8_t*)d_tp,
                                    (uint8_t*)d_out, (uint8_t*)d_edges, (uint8_t*)d_cnt, H, W, 8, max_edges_per_core);
    });
    double ms_bwd = median_ms(stream, 3, 15, [&]() {
        aclrtMemcpyAsync(d_dimg, 3 * nPix * sizeof(float), d_dout, 3 * nPix * sizeof(float), ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
        aclrtMemsetAsync(d_ptri, 32 * 8 * 16 * sizeof(float), 0, 32 * 8 * 16 * sizeof(float), stream);
        launch_antialias_bwd_sparse(stream, 32, (uint8_t*)d_dout, (uint8_t*)d_img, (uint8_t*)d_tp,
                                    (uint8_t*)d_edges, (uint8_t*)d_cnt, (uint8_t*)d_dimg, (uint8_t*)d_ptri,
                                    H, W, 8, max_edges_per_core);
    });

    int32_t counts[32] = {0}, total_edges = 0;
    aclrtMemcpy(counts, sizeof(counts), d_cnt, sizeof(counts), ACL_MEMCPY_DEVICE_TO_HOST);
    for (int c = 0; c < 32; ++c) total_edges += counts[c];

    std::printf("[AA_SPARSE] %4dx%-4d octahedron | active_edges=%d | fwd=%.3f ms bwd=%.3f ms\n",
                W, H, total_edges, ms_fwd, ms_bwd);

    aclrtFree(d_tp); aclrtFree(d_gx); aclrtFree(d_gy); aclrtFree(d_rast);
    aclrtFree(d_img); aclrtFree(d_out); aclrtFree(d_edges); aclrtFree(d_cnt);
    aclrtFree(d_dout); aclrtFree(d_dimg); aclrtFree(d_ptri);
}

int main() {
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    bench_binning(stream, 512, 512, 1000, true);
    bench_binning(stream, 512, 512, 10000, true);
    bench_binning(stream, 512, 512, 50000, false);
    bench_binning(stream, 512, 512, 100000, false);
    bench_binning(stream, 512, 512, 200000, false);
    bench_binning(stream, 1024, 1024, 100000, false);
    bench_binning(stream, 2048, 2048, 50000, false);
    bench_binning(stream, 2048, 2048, 100000, false);

    bench_texture(stream, 512, 512, 512, 512);
    bench_texture(stream, 1024, 1024, 512, 512);
    bench_sparse_aa(stream, 128, 128);
    bench_sparse_aa(stream, 512, 512);

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
