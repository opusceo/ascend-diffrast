// V03-NATIVE-03: deterministic trilinear backward (zero GM atomics).
//
// Computes all gradients in two disjoint, atomic-free parts:
//   1. trilinear_backward_uv_lod_kernel:
//        per-sample d_uv [2, n] and d_lod [n] (DataCopyPad UB -> GM).
//   2. 32x32 texel-tile binning over the packed pyramid (no GM atomics):
//        - trilinear_bin_count_kernel: per-core histogram over all pyramid tiles
//        - bin_prefix_sum_kernel (reused from binning_lockfree_kernel.cpp)
//        - trilinear_bin_scatter_kernel: lock-free scatter via 4B DataCopyPad
//        - trilinear_bwd_texel_tiled_kernel: 12 KB UB tile accumulation per
//          32x32 texel tile, exact-width DataCopyPad UB -> GM per row.
//
// Each target texel belongs to exactly one tile and one core, so there are
// zero global atomics and all buffer shapes depend only on (H, W, n)
// (NPUGraph compatible).
#include "kernel_operator.h"

constexpr int32_t TRI_BWD_CORES = 32;
constexpr int32_t TRI_BWD_SAMPLE_BATCH = 64;
constexpr int32_t TRI_BWD_TEXEL_TILE = 32;
constexpr int32_t TRI_BWD_TILE_ELEMS = TRI_BWD_TEXEL_TILE * TRI_BWD_TEXEL_TILE;
constexpr int32_t TRI_BWD_MAX_TILES_PER_SAMPLE = 8;

extern "C" void launch_bin_prefix_sum(
    void* stream, uint8_t* counts_gm, uint8_t* write_off_gm, uint8_t* tile_off_gm,
    uint8_t* meta_gm, int32_t num_tiles, int32_t tiles_stride, uint32_t max_bin_entries);

__aicore__ inline int32_t tri_bwd_floor_f32(float x) {
    int32_t i = static_cast<int32_t>(x);
    if (static_cast<float>(i) > x) {
        --i;
    }
    return i;
}

__aicore__ inline int32_t tri_bwd_map_idx(int32_t i, int32_t n, int32_t boundary) {
    if (boundary == 0) {
        const int32_t r = i % n;
        return (r < 0) ? (r + n) : r;
    }
    return (i < 0) ? 0 : (i >= n ? (n - 1) : i);
}

__aicore__ inline int32_t tri_bwd_p_per_core_aligned(int32_t n) {
    const int32_t blocks = static_cast<int32_t>(AscendC::GetBlockNum());
    const int32_t raw = (n + blocks - 1) / blocks;
    return ((raw + 3) / 4) * 4;
}

// Pass A: analytical d_uv [2, n] and d_lod [n] (zero contention, 1 writer/sample)
extern "C" __global__ __aicore__ void trilinear_backward_uv_lod_kernel(
    GM_ADDR pyramid_gm,
    GM_ADDR level_dims_gm,
    GM_ADDR level_offsets_gm,
    GM_ADDR uv_gm,
    GM_ADDR lod_gm,
    GM_ADDR tri_id_gm,
    GM_ADDR grad_out_gm,
    GM_ADDR d_uv_gm,
    GM_ADDR d_lod_gm,
    int32_t levels,
    int32_t n,
    int32_t boundary,
    int32_t with_lod) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= TRI_BWD_CORES || n <= 0 || levels <= 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> du_buf, dv_buf, dl_buf;
    pipe.InitBuffer(du_buf, TRI_BWD_SAMPLE_BATCH * sizeof(float));
    pipe.InitBuffer(dv_buf, TRI_BWD_SAMPLE_BATCH * sizeof(float));
    pipe.InitBuffer(dl_buf, TRI_BWD_SAMPLE_BATCH * sizeof(float));
    AscendC::LocalTensor<float> du_ub = du_buf.Get<float>();
    AscendC::LocalTensor<float> dv_ub = dv_buf.Get<float>();
    AscendC::LocalTensor<float> dl_ub = dl_buf.Get<float>();

    AscendC::GlobalTensor<float> pyr_g, uv_g, lod_g, go_g, duv_g, dl_g;
    AscendC::GlobalTensor<int32_t> tid_g, dims_g, offsets_g;
    pyr_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pyramid_gm));
    uv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uv_gm));
    lod_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lod_gm));
    tid_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tri_id_gm));
    go_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(grad_out_gm));
    duv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_uv_gm));
    dl_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_lod_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    offsets_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_offsets_gm));

    const float last_level = static_cast<float>(levels - 1);
    const int32_t tiles = (n + TRI_BWD_SAMPLE_BATCH - 1) / TRI_BWD_SAMPLE_BATCH;
    AscendC::DataCopyExtParams out_params{1, 0, 0, 0, 0};

    for (int32_t tile = cid; tile < tiles; tile += static_cast<int32_t>(AscendC::GetBlockNum())) {
        const int32_t base = tile * TRI_BWD_SAMPLE_BATCH;
        const int32_t cnt = (base + TRI_BWD_SAMPLE_BATCH <= n) ? TRI_BWD_SAMPLE_BATCH : (n - base);

        for (int32_t k = 0; k < cnt; ++k) {
            const int32_t s = base + k;
            float du = 0.0f;
            float dv = 0.0f;
            float dl = 0.0f;

            if (tid_g.GetValue(s) > 0) {
                const float u = uv_g.GetValue(s);
                const float v = uv_g.GetValue(n + s);
                const float lod = lod_g.GetValue(s);
                const float eff = (lod < 0.0f) ? 0.0f : ((lod > last_level) ? last_level : lod);
                int32_t l0 = tri_bwd_floor_f32(eff);
                if (l0 < 0) l0 = 0;
                if (l0 > levels - 1) l0 = levels - 1;
                const int32_t l1 = (l0 + 1 < levels) ? (l0 + 1) : (levels - 1);
                const float t = eff - static_cast<float>(l0);
                const bool lod_active = (with_lod != 0) && (lod >= 0.0f) && (lod < last_level);
                const bool need_l1 = (t > 0.0f) || lod_active;

                float b0[3] = {0.0f, 0.0f, 0.0f};
                float b1[3] = {0.0f, 0.0f, 0.0f};

                for (int32_t which = 0; which < 2; ++which) {
                    if (which == 1 && !need_l1) {
                        continue;
                    }
                    const int32_t level = (which == 0) ? l0 : l1;
                    const int32_t h = dims_g.GetValue(level * 2);
                    const int32_t w = dims_g.GetValue(level * 2 + 1);
                    const int32_t plane = h * w;
                    const int32_t base_level = offsets_g.GetValue(level);

                    const float cx = u * static_cast<float>(w) - 0.5f;
                    const float cy = v * static_cast<float>(h) - 0.5f;
                    const int32_t ix0 = tri_bwd_floor_f32(cx);
                    const int32_t iy0 = tri_bwd_floor_f32(cy);
                    const float fx = cx - static_cast<float>(ix0);
                    const float fy = cy - static_cast<float>(iy0);

                    const int32_t x0 = tri_bwd_map_idx(ix0, w, boundary);
                    const int32_t x1 = tri_bwd_map_idx(ix0 + 1, w, boundary);
                    const int32_t y0 = tri_bwd_map_idx(iy0, h, boundary);
                    const int32_t y1 = tri_bwd_map_idx(iy0 + 1, h, boundary);

                    const int32_t i00 = y0 * w + x0;
                    const int32_t i10 = y0 * w + x1;
                    const int32_t i01 = y1 * w + x0;
                    const int32_t i11 = y1 * w + x1;
                    const float w00 = (1.0f - fx) * (1.0f - fy);
                    const float w10 = fx * (1.0f - fy);
                    const float w01 = (1.0f - fx) * fy;
                    const float w11 = fx * fy;
                    const float level_w = (which == 0) ? (1.0f - t) : t;

                    for (int32_t c = 0; c < 3; ++c) {
                        const int32_t cb = base_level + c * plane;
                        const float t00 = pyr_g.GetValue(cb + i00);
                        const float t10 = pyr_g.GetValue(cb + i10);
                        const float t01 = pyr_g.GetValue(cb + i01);
                        const float t11 = pyr_g.GetValue(cb + i11);
                        const float val = w00 * t00 + w10 * t10 + w01 * t01 + w11 * t11;
                        if (which == 0) {
                            b0[c] = val;
                        } else {
                            b1[c] = val;
                        }
                        if (level_w != 0.0f) {
                            const float g = go_g.GetValue(c * n + s) * level_w;
                            du += g * static_cast<float>(w) * ((1.0f - fy) * (t10 - t00) + fy * (t11 - t01));
                            dv += g * static_cast<float>(h) * ((1.0f - fx) * (t01 - t00) + fx * (t11 - t10));
                        }
                    }
                }
                if (lod_active) {
                    dl = go_g.GetValue(0 * n + s) * (b1[0] - b0[0]) +
                         go_g.GetValue(1 * n + s) * (b1[1] - b0[1]) +
                         go_g.GetValue(2 * n + s) * (b1[2] - b0[2]);
                }
            }
            du_ub.SetValue(k, du);
            dv_ub.SetValue(k, dv);
            dl_ub.SetValue(k, dl);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        out_params.blockLen = static_cast<uint32_t>(cnt * static_cast<int32_t>(sizeof(float)));
        AscendC::DataCopyPad(duv_g[base], du_ub, out_params);
        AscendC::DataCopyPad(duv_g[n + base], dv_ub, out_params);
        if (with_lod != 0) {
            AscendC::DataCopyPad(dl_g[base], dl_ub, out_params);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// Pass 1 of texel-tile binning: per-core histogram over all 32x32 tiles of the
// packed pyramid + compact p_tiles_gm[n, 8] (int32, -1 = unused).
extern "C" __global__ __aicore__ void trilinear_bin_count_kernel(
    GM_ADDR level_dims_gm,
    GM_ADDR level_ntx_gm,
    GM_ADDR level_tile_base_gm,
    GM_ADDR uv_gm,
    GM_ADDR lod_gm,
    GM_ADDR tri_id_gm,
    GM_ADDR p_tiles_gm,
    GM_ADDR counts_gm,
    int32_t levels,
    int32_t n,
    int32_t tiles_stride,
    int32_t boundary) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= TRI_BWD_CORES || levels <= 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cnt_buf, pt_buf;
    pipe.InitBuffer(cnt_buf, tiles_stride * sizeof(uint32_t));
    pipe.InitBuffer(pt_buf, TRI_BWD_SAMPLE_BATCH * TRI_BWD_MAX_TILES_PER_SAMPLE * sizeof(int32_t));

    AscendC::LocalTensor<uint32_t> local_cnt = cnt_buf.Get<uint32_t>();
    AscendC::LocalTensor<int32_t> pt_ub = pt_buf.Get<int32_t>();

    AscendC::Duplicate<uint32_t>(local_cnt, 0u, tiles_stride);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::GlobalTensor<float> uv_g, lod_g;
    AscendC::GlobalTensor<int32_t> tid_g, dims_g, ntx_g, tbase_g, pt_g;
    AscendC::GlobalTensor<uint32_t> cnt_g;
    uv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uv_gm));
    lod_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lod_gm));
    tid_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tri_id_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    ntx_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_ntx_gm));
    tbase_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_tile_base_gm));
    pt_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p_tiles_gm));
    cnt_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(counts_gm));

    const int32_t p_per_core = tri_bwd_p_per_core_aligned(n);
    const int32_t p_start = cid * p_per_core;
    const int32_t p_end = (p_start + p_per_core < n) ? (p_start + p_per_core) : n;
    const float last_level = static_cast<float>(levels - 1);

    for (int32_t pb = p_start; pb < p_end; pb += TRI_BWD_SAMPLE_BATCH) {
        const int32_t batch_n = (pb + TRI_BWD_SAMPLE_BATCH <= p_end) ? TRI_BWD_SAMPLE_BATCH : (p_end - pb);

        for (int32_t k = 0; k < batch_n; ++k) {
            const int32_t s = pb + k;
            int32_t uniq[TRI_BWD_MAX_TILES_PER_SAMPLE] = {-1, -1, -1, -1, -1, -1, -1, -1};
            int32_t ucnt = 0;

            if (tid_g.GetValue(s) > 0) {
                const float u = uv_g.GetValue(s);
                const float v = uv_g.GetValue(n + s);
                const float lod = lod_g.GetValue(s);
                const float eff = (lod < 0.0f) ? 0.0f : ((lod > last_level) ? last_level : lod);
                int32_t l0 = tri_bwd_floor_f32(eff);
                if (l0 < 0) l0 = 0;
                if (l0 > levels - 1) l0 = levels - 1;
                const int32_t l1 = (l0 + 1 < levels) ? (l0 + 1) : (levels - 1);
                const float t = eff - static_cast<float>(l0);

                for (int32_t which = 0; which < 2; ++which) {
                    if (which == 1 && (t <= 0.0f || l1 == l0)) {
                        continue;
                    }
                    const int32_t level = (which == 0) ? l0 : l1;
                    const int32_t h = dims_g.GetValue(level * 2);
                    const int32_t w = dims_g.GetValue(level * 2 + 1);
                    const int32_t ntx = ntx_g.GetValue(level);
                    const int32_t tbase = tbase_g.GetValue(level);

                    const float cx = u * static_cast<float>(w) - 0.5f;
                    const float cy = v * static_cast<float>(h) - 0.5f;
                    const int32_t ix0 = tri_bwd_floor_f32(cx);
                    const int32_t iy0 = tri_bwd_floor_f32(cy);

                    const int32_t tx0 = tri_bwd_map_idx(ix0, w, boundary) / TRI_BWD_TEXEL_TILE;
                    const int32_t tx1 = tri_bwd_map_idx(ix0 + 1, w, boundary) / TRI_BWD_TEXEL_TILE;
                    const int32_t ty0 = tri_bwd_map_idx(iy0, h, boundary) / TRI_BWD_TEXEL_TILE;
                    const int32_t ty1 = tri_bwd_map_idx(iy0 + 1, h, boundary) / TRI_BWD_TEXEL_TILE;

                    const int32_t cands[4] = {
                        tbase + ty0 * ntx + tx0,
                        tbase + ty0 * ntx + tx1,
                        tbase + ty1 * ntx + tx0,
                        tbase + ty1 * ntx + tx1,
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
                            local_cnt.SetValue(cands[q], local_cnt.GetValue(cands[q]) + 1u);
                        }
                    }
                }
            }
            for (int32_t q = 0; q < TRI_BWD_MAX_TILES_PER_SAMPLE; ++q) {
                pt_ub.SetValue(k * TRI_BWD_MAX_TILES_PER_SAMPLE + q, uniq[q]);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        // 8 int32s per sample = 32 bytes per sample, always 32B aligned.
        AscendC::DataCopy(pt_g[pb * TRI_BWD_MAX_TILES_PER_SAMPLE], pt_ub,
                          batch_n * TRI_BWD_MAX_TILES_PER_SAMPLE);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(cnt_g[cid * tiles_stride], local_cnt, tiles_stride);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// Pass 3: Lock-free scatter of sample IDs into texel-tile CSR via MTE3 DataCopyPad.
extern "C" __global__ __aicore__ void trilinear_bin_scatter_kernel(
    GM_ADDR p_tiles_gm,
    GM_ADDR write_off_gm,
    GM_ADDR bin_pixels_gm,
    int32_t n,
    int32_t tiles_stride,
    uint32_t max_bin_entries) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= TRI_BWD_CORES || n <= 0) {
        return;
    }

    const int32_t p_per_core = tri_bwd_p_per_core_aligned(n);
    const int32_t p_start = cid * p_per_core;
    const int32_t p_end = (p_start + p_per_core < n) ? (p_start + p_per_core) : n;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cur_buf, pt_buf, stage_buf;
    pipe.InitBuffer(cur_buf, tiles_stride * sizeof(uint32_t));
    pipe.InitBuffer(pt_buf, TRI_BWD_SAMPLE_BATCH * TRI_BWD_MAX_TILES_PER_SAMPLE * sizeof(int32_t));
    pipe.InitBuffer(stage_buf, 8 * sizeof(int32_t));

    AscendC::LocalTensor<uint32_t> cursor = cur_buf.Get<uint32_t>();
    AscendC::LocalTensor<int32_t> pt_ub = pt_buf.Get<int32_t>();
    AscendC::LocalTensor<int32_t> stage_ub = stage_buf.Get<int32_t>();

    AscendC::GlobalTensor<int32_t> pt_g, out_g;
    AscendC::GlobalTensor<uint32_t> woff_g;
    pt_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p_tiles_gm));
    woff_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(write_off_gm));
    out_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bin_pixels_gm));

    AscendC::DataCopy(cursor, woff_g[cid * tiles_stride], tiles_stride);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopyExtParams pad_1i32{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};

    for (int32_t pb = p_start; pb < p_end; pb += TRI_BWD_SAMPLE_BATCH) {
        const int32_t batch_n = (pb + TRI_BWD_SAMPLE_BATCH <= p_end) ? TRI_BWD_SAMPLE_BATCH : (p_end - pb);
        AscendC::DataCopy(pt_ub, pt_g[pb * TRI_BWD_MAX_TILES_PER_SAMPLE],
                          batch_n * TRI_BWD_MAX_TILES_PER_SAMPLE);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t k = 0; k < batch_n; ++k) {
            const int32_t px_id = pb + k;
            for (int32_t q = 0; q < TRI_BWD_MAX_TILES_PER_SAMPLE; ++q) {
                const int32_t tid = pt_ub.GetValue(k * TRI_BWD_MAX_TILES_PER_SAMPLE + q);
                if (tid < 0) {
                    break;
                }
                const uint32_t dst = cursor.GetValue(tid);
                if (dst < max_bin_entries) {
                    stage_ub.SetValue(0, px_id);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopyPad(out_g[dst], stage_ub, pad_1i32);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    cursor.SetValue(tid, dst + 1u);
                }
            }
        }
    }
}

// Pass 4: Disjoint 32x32 texel tiles in 12 KB UB across all pyramid levels
// (zero GM atomics, exact-width DataCopyPad UB -> GM per row).
extern "C" __global__ __aicore__ void trilinear_bwd_texel_tiled_kernel(
    GM_ADDR level_dims_gm,
    GM_ADDR level_offsets_gm,
    GM_ADDR tile_meta_gm,
    GM_ADDR uv_gm,
    GM_ADDR lod_gm,
    GM_ADDR grad_out_gm,
    GM_ADDR tile_off_gm,
    GM_ADDR bin_pixels_gm,
    GM_ADDR d_levels_gm,
    int32_t levels,
    int32_t n,
    int32_t total_tiles,
    int32_t boundary) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= TRI_BWD_CORES || levels <= 0 || total_tiles <= 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tile_buf, pix_buf;
    pipe.InitBuffer(tile_buf, 3 * TRI_BWD_TILE_ELEMS * sizeof(float));  // 12 KB
    pipe.InitBuffer(pix_buf, TRI_BWD_SAMPLE_BATCH * sizeof(int32_t));
    AscendC::LocalTensor<float> local_tile = tile_buf.Get<float>();
    AscendC::LocalTensor<int32_t> pix_ub = pix_buf.Get<int32_t>();

    AscendC::GlobalTensor<float> uv_g, lod_g, go_g, dlev_g;
    AscendC::GlobalTensor<int32_t> dims_g, offsets_g, tmeta_g, bpix_g;
    AscendC::GlobalTensor<uint32_t> toff_g;
    uv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uv_gm));
    lod_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lod_gm));
    go_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(grad_out_gm));
    dlev_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_levels_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    offsets_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_offsets_gm));
    tmeta_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tile_meta_gm));
    toff_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tile_off_gm));
    bpix_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bin_pixels_gm));

    const float last_level = static_cast<float>(levels - 1);

    for (int32_t tid = cid; tid < total_tiles; tid += static_cast<int32_t>(AscendC::GetBlockNum())) {
        const int32_t level = tmeta_g.GetValue(tid * 4 + 0);
        const int32_t tx = tmeta_g.GetValue(tid * 4 + 1);
        const int32_t ty = tmeta_g.GetValue(tid * 4 + 2);

        const int32_t H = dims_g.GetValue(level * 2);
        const int32_t W = dims_g.GetValue(level * 2 + 1);
        const int32_t level_offset = offsets_g.GetValue(level);
        const int32_t plane = H * W;

        const int32_t xStart = tx * TRI_BWD_TEXEL_TILE;
        const int32_t yStart = ty * TRI_BWD_TEXEL_TILE;
        const int32_t tw = (xStart + TRI_BWD_TEXEL_TILE <= W) ? TRI_BWD_TEXEL_TILE : (W - xStart);
        const int32_t th = (yStart + TRI_BWD_TEXEL_TILE <= H) ? TRI_BWD_TEXEL_TILE : (H - yStart);

        AscendC::Duplicate<float>(local_tile, 0.0f, 3 * TRI_BWD_TILE_ELEMS);
        AscendC::PipeBarrier<PIPE_ALL>();

        const uint32_t beg = toff_g.GetValue(tid);
        const uint32_t end = toff_g.GetValue(tid + 1);
        const float fW = static_cast<float>(W);
        const float fH = static_cast<float>(H);

        for (uint32_t b = beg; b < end; b += TRI_BWD_SAMPLE_BATCH) {
            const uint32_t b_cnt = (b + TRI_BWD_SAMPLE_BATCH <= end) ? TRI_BWD_SAMPLE_BATCH : (end - b);
            for (uint32_t i = 0; i < b_cnt; ++i) {
                pix_ub.SetValue(static_cast<int32_t>(i), bpix_g.GetValue(static_cast<int32_t>(b + i)));
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            for (uint32_t i = 0; i < b_cnt; ++i) {
                const int32_t p = pix_ub.GetValue(static_cast<int32_t>(i));
                const float lod = lod_g.GetValue(p);
                const float eff = (lod < 0.0f) ? 0.0f : ((lod > last_level) ? last_level : lod);
                int32_t l0 = tri_bwd_floor_f32(eff);
                if (l0 < 0) l0 = 0;
                if (l0 > levels - 1) l0 = levels - 1;
                const int32_t l1 = (l0 + 1 < levels) ? (l0 + 1) : (levels - 1);
                const float t = eff - static_cast<float>(l0);

                float level_weight = 0.0f;
                if (l0 == level) {
                    level_weight += (1.0f - t);
                }
                if (t > 0.0f && l1 != l0 && l1 == level) {
                    level_weight += t;
                }
                if (level_weight == 0.0f) {
                    continue;
                }

                const float cx = uv_g.GetValue(p) * fW - 0.5f;
                const float cy = uv_g.GetValue(n + p) * fH - 0.5f;
                const int32_t ix0 = tri_bwd_floor_f32(cx);
                const int32_t iy0 = tri_bwd_floor_f32(cy);
                const float fx = cx - static_cast<float>(ix0);
                const float fy = cy - static_cast<float>(iy0);

                const int32_t x0 = tri_bwd_map_idx(ix0, W, boundary);
                const int32_t x1 = tri_bwd_map_idx(ix0 + 1, W, boundary);
                const int32_t y0 = tri_bwd_map_idx(iy0, H, boundary);
                const int32_t y1 = tri_bwd_map_idx(iy0 + 1, H, boundary);

                const float ws[4] = {
                    (1.0f - fx) * (1.0f - fy),
                    fx * (1.0f - fy),
                    (1.0f - fx) * fy,
                    fx * fy,
                };
                const int32_t xs[4] = {x0, x1, x0, x1};
                const int32_t ys[4] = {y0, y0, y1, y1};

                const float g0 = go_g.GetValue(0 * n + p) * level_weight;
                const float g1 = go_g.GetValue(1 * n + p) * level_weight;
                const float g2 = go_g.GetValue(2 * n + p) * level_weight;

                for (int32_t q = 0; q < 4; ++q) {
                    const int32_t lx = xs[q] - xStart;
                    const int32_t ly = ys[q] - yStart;
                    if (lx >= 0 && lx < tw && ly >= 0 && ly < th) {
                        const int32_t u_off = ly * TRI_BWD_TEXEL_TILE + lx;
                        local_tile.SetValue(0 * TRI_BWD_TILE_ELEMS + u_off,
                                            local_tile.GetValue(0 * TRI_BWD_TILE_ELEMS + u_off) + g0 * ws[q]);
                        local_tile.SetValue(1 * TRI_BWD_TILE_ELEMS + u_off,
                                            local_tile.GetValue(1 * TRI_BWD_TILE_ELEMS + u_off) + g1 * ws[q]);
                        local_tile.SetValue(2 * TRI_BWD_TILE_ELEMS + u_off,
                                            local_tile.GetValue(2 * TRI_BWD_TILE_ELEMS + u_off) + g2 * ws[q]);
                    }
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::DataCopyExtParams row_params{
            1, static_cast<uint32_t>(tw * static_cast<int32_t>(sizeof(float))), 0, 0, 0};
        for (int32_t c = 0; c < 3; ++c) {
            for (int32_t r = 0; r < th; ++r) {
                const int32_t gm_off = level_offset + c * plane + (yStart + r) * W + xStart;
                const int32_t ub_off = c * TRI_BWD_TILE_ELEMS + r * TRI_BWD_TEXEL_TILE;
                AscendC::DataCopyPad(dlev_g[gm_off], local_tile[ub_off], row_params);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void launch_trilinear_backward_uv_lod(
    void* stream, uint32_t blockDim, uint8_t* pyramid_gm, uint8_t* level_dims_gm,
    uint8_t* level_offsets_gm, uint8_t* uv_gm, uint8_t* lod_gm, uint8_t* tri_id_gm,
    uint8_t* grad_out_gm, uint8_t* d_uv_gm, uint8_t* d_lod_gm,
    int32_t levels, int32_t n, int32_t boundary, int32_t with_lod) {
    trilinear_backward_uv_lod_kernel<<<blockDim, nullptr, stream>>>(
        pyramid_gm, level_dims_gm, level_offsets_gm, uv_gm, lod_gm, tri_id_gm,
        grad_out_gm, d_uv_gm, d_lod_gm, levels, n, boundary, with_lod);
}

extern "C" void launch_trilinear_bin_count(
    void* stream, uint32_t blockDim, uint8_t* level_dims_gm, uint8_t* level_ntx_gm,
    uint8_t* level_tile_base_gm, uint8_t* uv_gm, uint8_t* lod_gm, uint8_t* tri_id_gm,
    uint8_t* p_tiles_gm, uint8_t* counts_gm, int32_t levels, int32_t n,
    int32_t tiles_stride, int32_t boundary) {
    trilinear_bin_count_kernel<<<blockDim, nullptr, stream>>>(
        level_dims_gm, level_ntx_gm, level_tile_base_gm, uv_gm, lod_gm, tri_id_gm,
        p_tiles_gm, counts_gm, levels, n, tiles_stride, boundary);
}

extern "C" void launch_trilinear_bin_scatter(
    void* stream, uint32_t blockDim, uint8_t* p_tiles_gm, uint8_t* write_off_gm,
    uint8_t* bin_pixels_gm, int32_t n, int32_t tiles_stride, uint32_t max_bin_entries) {
    trilinear_bin_scatter_kernel<<<blockDim, nullptr, stream>>>(
        p_tiles_gm, write_off_gm, bin_pixels_gm, n, tiles_stride, max_bin_entries);
}

extern "C" void launch_trilinear_bwd_texel_tiled(
    void* stream, uint32_t blockDim, uint8_t* level_dims_gm, uint8_t* level_offsets_gm,
    uint8_t* tile_meta_gm, uint8_t* uv_gm, uint8_t* lod_gm, uint8_t* grad_out_gm,
    uint8_t* tile_off_gm, uint8_t* bin_pixels_gm, uint8_t* d_levels_gm,
    int32_t levels, int32_t n, int32_t total_tiles, int32_t boundary) {
    trilinear_bwd_texel_tiled_kernel<<<blockDim, nullptr, stream>>>(
        level_dims_gm, level_offsets_gm, tile_meta_gm, uv_gm, lod_gm, grad_out_gm,
        tile_off_gm, bin_pixels_gm, d_levels_gm, levels, n, total_tiles, boundary);
}

// Host-side integration point for trilinear backward (zero GM atomics).
extern "C" void trilinear_backward_do(
    void* stream,
    uint32_t blockDim,
    uint8_t* pyramid_gm,
    uint8_t* level_dims_gm,
    uint8_t* level_offsets_gm,
    uint8_t* level_ntx_gm,
    uint8_t* level_tile_base_gm,
    uint8_t* tile_meta_gm,
    uint8_t* uv_gm,
    uint8_t* lod_gm,
    uint8_t* tri_id_gm,
    uint8_t* grad_out_gm,
    uint8_t* p_tiles_gm,
    uint8_t* counts_gm,
    uint8_t* write_off_gm,
    uint8_t* tile_off_gm,
    uint8_t* meta_gm,
    uint8_t* bin_pixels_gm,
    uint8_t* d_levels_gm,
    uint8_t* d_uv_gm,
    uint8_t* d_lod_gm,
    int32_t levels,
    int32_t n,
    int32_t total_tiles,
    int32_t tiles_stride,
    uint32_t max_bin_entries,
    int32_t boundary,
    int32_t with_lod) {
    launch_trilinear_backward_uv_lod(
        stream, blockDim, pyramid_gm, level_dims_gm, level_offsets_gm,
        uv_gm, lod_gm, tri_id_gm, grad_out_gm, d_uv_gm, d_lod_gm,
        levels, n, boundary, with_lod);
    launch_trilinear_bin_count(
        stream, blockDim, level_dims_gm, level_ntx_gm, level_tile_base_gm,
        uv_gm, lod_gm, tri_id_gm, p_tiles_gm, counts_gm,
        levels, n, tiles_stride, boundary);
    launch_bin_prefix_sum(
        stream, counts_gm, write_off_gm, tile_off_gm, meta_gm,
        total_tiles, tiles_stride, max_bin_entries);
    launch_trilinear_bin_scatter(
        stream, blockDim, p_tiles_gm, write_off_gm, bin_pixels_gm,
        n, tiles_stride, max_bin_entries);
    launch_trilinear_bwd_texel_tiled(
        stream, blockDim, level_dims_gm, level_offsets_gm, tile_meta_gm,
        uv_gm, lod_gm, grad_out_gm, tile_off_gm, bin_pixels_gm, d_levels_gm,
        levels, n, total_tiles, boundary);
}
