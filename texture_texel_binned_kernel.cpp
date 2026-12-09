// Zero-atomic Texel-Space Tile Binning backward kernels for Ascend 910C (v0.2.0-b).
// Eliminates SetAtomicAdd<float>() contention in texture_bwd_simd by binning active
// pixels into 32x32 texel tiles (12 KB in UB per tile for 3x FP32 channels).
// Reuses bin_prefix_sum_kernel for Pass 2.

#include "kernel_operator.h"

constexpr int32_t TB_NUM_CORES = 32;
constexpr int32_t TB_TEXEL_TILE = 32;
constexpr int32_t TB_PIXEL_BATCH = 64;

__aicore__ inline int32_t tb_map_idx(int32_t i, int32_t n, int32_t mode) {
    if (mode == 0) {
        int32_t r = i % n;
        return (r < 0) ? (r + n) : r;
    }
    return (i < 0) ? 0 : (i >= n ? (n - 1) : i);
}

__aicore__ inline int32_t tb_p_per_core_aligned(int32_t N) {
    int32_t raw = (N + TB_NUM_CORES - 1) / TB_NUM_CORES;
    return ((raw + 3) / 4) * 4;
}

// PASS 1: Per-core histogram over 32x32 texel tiles + compact p_tiles_gm[N, 4] (0xFFFF = unused)
extern "C" __global__ __aicore__ void tex_bin_count_kernel(
    GM_ADDR uv_gm,
    GM_ADDR tri_id_gm,
    GM_ADDR p_tiles_gm,
    GM_ADDR counts_gm,
    int32_t Th,
    int32_t Tw,
    int32_t N,
    int32_t ntx,
    int32_t tiles_stride,
    int32_t boundary_mode) {
    int32_t cid = AscendC::GetBlockIdx();
    if (cid >= TB_NUM_CORES) {
        return;
    }

    int32_t p_per_core = tb_p_per_core_aligned(N);
    int32_t p_start = cid * p_per_core;
    int32_t p_end = (p_start + p_per_core < N) ? (p_start + p_per_core) : N;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cnt_buf, pt_buf, u_buf, v_buf, tid_buf;
    pipe.InitBuffer(cnt_buf, tiles_stride * sizeof(uint32_t));
    pipe.InitBuffer(pt_buf, TB_PIXEL_BATCH * 4 * sizeof(uint16_t));
    pipe.InitBuffer(u_buf, TB_PIXEL_BATCH * sizeof(float));
    pipe.InitBuffer(v_buf, TB_PIXEL_BATCH * sizeof(float));
    pipe.InitBuffer(tid_buf, TB_PIXEL_BATCH * sizeof(int32_t));

    AscendC::LocalTensor<uint32_t> local_cnt = cnt_buf.Get<uint32_t>();
    AscendC::LocalTensor<uint16_t> pt_ub = pt_buf.Get<uint16_t>();
    AscendC::LocalTensor<float> u_ub = u_buf.Get<float>();
    AscendC::LocalTensor<float> v_ub = v_buf.Get<float>();
    AscendC::LocalTensor<int32_t> tid_ub = tid_buf.Get<int32_t>();

    AscendC::Duplicate<uint32_t>(local_cnt, 0u, tiles_stride);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::GlobalTensor<float> uv_g;
    AscendC::GlobalTensor<int32_t> tid_g;
    AscendC::GlobalTensor<uint16_t> pt_g;
    AscendC::GlobalTensor<uint32_t> cnt_g;
    uv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uv_gm));
    tid_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tri_id_gm));
    pt_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(p_tiles_gm));
    cnt_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(counts_gm));

    float fTw = static_cast<float>(Tw);
    float fTh = static_cast<float>(Th);

    for (int32_t pb = p_start; pb < p_end; pb += TB_PIXEL_BATCH) {
        int32_t batch_n = (pb + TB_PIXEL_BATCH <= p_end) ? TB_PIXEL_BATCH : (p_end - pb);
        int32_t copy_f = ((batch_n + 7) / 8) * 8;
        AscendC::DataCopy(u_ub, uv_g[pb], copy_f);
        AscendC::DataCopy(v_ub, uv_g[N + pb], copy_f);
        AscendC::DataCopy(tid_ub, tid_g[pb], copy_f);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t k = 0; k < batch_n; ++k) {
            if (tid_ub.GetValue(k) <= 0) {
                pt_ub.SetValue(k * 4 + 0, 0xFFFF);
                pt_ub.SetValue(k * 4 + 1, 0xFFFF);
                pt_ub.SetValue(k * 4 + 2, 0xFFFF);
                pt_ub.SetValue(k * 4 + 3, 0xFFFF);
                continue;
            }
            float cx = u_ub.GetValue(k) * fTw - 0.5f;
            float cy = v_ub.GetValue(k) * fTh - 0.5f;
            int32_t ix0 = static_cast<int32_t>(cx >= 0.0f ? cx : (cx - 0.99999994f));
            if (static_cast<float>(ix0) > cx) --ix0;
            int32_t iy0 = static_cast<int32_t>(cy >= 0.0f ? cy : (cy - 0.99999994f));
            if (static_cast<float>(iy0) > cy) --iy0;

            int32_t tx0 = tb_map_idx(ix0, Tw, boundary_mode) / TB_TEXEL_TILE;
            int32_t tx1 = tb_map_idx(ix0 + 1, Tw, boundary_mode) / TB_TEXEL_TILE;
            int32_t ty0 = tb_map_idx(iy0, Th, boundary_mode) / TB_TEXEL_TILE;
            int32_t ty1 = tb_map_idx(iy0 + 1, Th, boundary_mode) / TB_TEXEL_TILE;

            int32_t cands[4] = {ty0 * ntx + tx0, ty0 * ntx + tx1, ty1 * ntx + tx0, ty1 * ntx + tx1};
            uint16_t uniq[4] = {0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF};
            int32_t ucnt = 0;
            for (int32_t i = 0; i < 4; ++i) {
                bool dup = false;
                for (int32_t j = 0; j < ucnt; ++j) {
                    if (uniq[j] == static_cast<uint16_t>(cands[i])) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    uniq[ucnt++] = static_cast<uint16_t>(cands[i]);
                    local_cnt.SetValue(cands[i], local_cnt.GetValue(cands[i]) + 1u);
                }
            }
            pt_ub.SetValue(k * 4 + 0, uniq[0]);
            pt_ub.SetValue(k * 4 + 1, uniq[1]);
            pt_ub.SetValue(k * 4 + 2, uniq[2]);
            pt_ub.SetValue(k * 4 + 3, uniq[3]);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        int32_t copy_u16 = ((batch_n * 4 + 15) / 16) * 16;
        AscendC::DataCopy(pt_g[pb * 4], pt_ub, copy_u16);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(cnt_g[cid * tiles_stride], local_cnt, tiles_stride);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// PASS 3: Lock-free scatter of pixel IDs into texel-tile CSR via MTE3 DataCopyPad
extern "C" __global__ __aicore__ void tex_bin_scatter_kernel(
    GM_ADDR p_tiles_gm,
    GM_ADDR write_off_gm,
    GM_ADDR bin_pixels_gm,
    int32_t N,
    int32_t tiles_stride,
    uint32_t max_bin_entries) {
    int32_t cid = AscendC::GetBlockIdx();
    if (cid >= TB_NUM_CORES) {
        return;
    }

    int32_t p_per_core = tb_p_per_core_aligned(N);
    int32_t p_start = cid * p_per_core;
    int32_t p_end = (p_start + p_per_core < N) ? (p_start + p_per_core) : N;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cur_buf, pt_buf, stage_buf;
    pipe.InitBuffer(cur_buf, tiles_stride * sizeof(uint32_t));
    pipe.InitBuffer(pt_buf, TB_PIXEL_BATCH * 4 * sizeof(uint16_t));
    pipe.InitBuffer(stage_buf, 8 * sizeof(int32_t));

    AscendC::LocalTensor<uint32_t> cursor = cur_buf.Get<uint32_t>();
    AscendC::LocalTensor<uint16_t> pt_ub = pt_buf.Get<uint16_t>();
    AscendC::LocalTensor<int32_t> stage_ub = stage_buf.Get<int32_t>();

    AscendC::GlobalTensor<uint16_t> pt_g;
    AscendC::GlobalTensor<uint32_t> woff_g;
    AscendC::GlobalTensor<int32_t> out_g;
    pt_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(p_tiles_gm));
    woff_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(write_off_gm));
    out_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bin_pixels_gm));

    AscendC::DataCopy(cursor, woff_g[cid * tiles_stride], tiles_stride);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopyExtParams pad_1i32{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};

    for (int32_t pb = p_start; pb < p_end; pb += TB_PIXEL_BATCH) {
        int32_t batch_n = (pb + TB_PIXEL_BATCH <= p_end) ? TB_PIXEL_BATCH : (p_end - pb);
        int32_t copy_u16 = ((batch_n * 4 + 15) / 16) * 16;
        AscendC::DataCopy(pt_ub, pt_g[pb * 4], copy_u16);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t k = 0; k < batch_n; ++k) {
            int32_t px_id = pb + k;
            for (int32_t i = 0; i < 4; ++i) {
                uint16_t tid = pt_ub.GetValue(k * 4 + i);
                if (tid == 0xFFFF) {
                    break;
                }
                uint32_t dst = cursor.GetValue(tid);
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

// PASS 4: Disjoint 32x32 texel tiles in 12 KB UB (zero atomics, 32B-aligned DataCopy out)
extern "C" __global__ __aicore__ void texture_bwd_texel_tiled_kernel(
    GM_ADDR uv_gm,
    GM_ADDR d_out_gm,
    GM_ADDR tile_off_gm,
    GM_ADDR bin_pixels_gm,
    GM_ADDR d_tex_gm,
    int32_t Th,
    int32_t Tw,
    int32_t N,
    int32_t ntx,
    int32_t nty,
    int32_t boundary_mode) {
    int32_t cid = AscendC::GetBlockIdx();
    if (cid >= TB_NUM_CORES) {
        return;
    }

    int32_t num_tiles = ntx * nty;
    int32_t plane_tex = Th * Tw;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tile_buf, pix_buf;
    pipe.InitBuffer(tile_buf, 3 * TB_TEXEL_TILE * TB_TEXEL_TILE * sizeof(float));  // 12 KB
    pipe.InitBuffer(pix_buf, TB_PIXEL_BATCH * sizeof(int32_t));

    AscendC::LocalTensor<float> local_tile = tile_buf.Get<float>();
    AscendC::LocalTensor<int32_t> pix_ub = pix_buf.Get<int32_t>();

    AscendC::GlobalTensor<float> uv_g, dout_g, dtex_g;
    AscendC::GlobalTensor<uint32_t> toff_g;
    AscendC::GlobalTensor<int32_t> bpix_g;
    uv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uv_gm));
    dout_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_out_gm));
    toff_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tile_off_gm));
    bpix_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bin_pixels_gm));
    dtex_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_tex_gm));

    float fTw = static_cast<float>(Tw);
    float fTh = static_cast<float>(Th);

    for (int32_t tid = cid; tid < num_tiles; tid += TB_NUM_CORES) {
        int32_t ty = tid / ntx;
        int32_t tx = tid % ntx;
        int32_t xStart = tx * TB_TEXEL_TILE;
        int32_t yStart = ty * TB_TEXEL_TILE;
        int32_t tw = (xStart + TB_TEXEL_TILE <= Tw) ? TB_TEXEL_TILE : (Tw - xStart);
        int32_t th = (yStart + TB_TEXEL_TILE <= Th) ? TB_TEXEL_TILE : (Th - yStart);
        int32_t row_copy = ((tw + 7) / 8) * 8;

        AscendC::Duplicate<float>(local_tile, 0.0f, 3 * TB_TEXEL_TILE * TB_TEXEL_TILE);
        AscendC::PipeBarrier<PIPE_ALL>();

        uint32_t beg = toff_g.GetValue(tid);
        uint32_t end = toff_g.GetValue(tid + 1);

        for (uint32_t b = beg; b < end; b += TB_PIXEL_BATCH) {
            uint32_t b_cnt = (b + TB_PIXEL_BATCH <= end) ? TB_PIXEL_BATCH : (end - b);
            uint32_t copy_i32 = ((b_cnt + 7) / 8) * 8;
            AscendC::DataCopy(pix_ub, bpix_g[b], copy_i32);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (uint32_t i = 0; i < b_cnt; ++i) {
                int32_t p = pix_ub.GetValue(i);
                float cx = uv_g.GetValue(0 * N + p) * fTw - 0.5f;
                float cy = uv_g.GetValue(1 * N + p) * fTh - 0.5f;
                int32_t ix0 = static_cast<int32_t>(cx >= 0.0f ? cx : (cx - 0.99999994f));
                if (static_cast<float>(ix0) > cx) --ix0;
                int32_t iy0 = static_cast<int32_t>(cy >= 0.0f ? cy : (cy - 0.99999994f));
                if (static_cast<float>(iy0) > cy) --iy0;

                float fx = cx - static_cast<float>(ix0);
                float fy = cy - static_cast<float>(iy0);
                int32_t x0 = tb_map_idx(ix0, Tw, boundary_mode);
                int32_t x1 = tb_map_idx(ix0 + 1, Tw, boundary_mode);
                int32_t y0 = tb_map_idx(iy0, Th, boundary_mode);
                int32_t y1 = tb_map_idx(iy0 + 1, Th, boundary_mode);

                float w00 = (1.0f - fx) * (1.0f - fy);
                float w10 = fx * (1.0f - fy);
                float w01 = (1.0f - fx) * fy;
                float w11 = fx * fy;

                int32_t xs[4] = {x0, x1, x0, x1};
                int32_t ys[4] = {y0, y0, y1, y1};
                float ws[4] = {w00, w10, w01, w11};

                float g0 = dout_g.GetValue(0 * N + p);
                float g1 = dout_g.GetValue(1 * N + p);
                float g2 = dout_g.GetValue(2 * N + p);

                for (int32_t q = 0; q < 4; ++q) {
                    int32_t lx = xs[q] - xStart;
                    int32_t ly = ys[q] - yStart;
                    if (lx >= 0 && lx < tw && ly >= 0 && ly < th) {
                        int32_t u_off = ly * TB_TEXEL_TILE + lx;
                        local_tile.SetValue(0 * 1024 + u_off, local_tile.GetValue(0 * 1024 + u_off) + g0 * ws[q]);
                        local_tile.SetValue(1 * 1024 + u_off, local_tile.GetValue(1 * 1024 + u_off) + g1 * ws[q]);
                        local_tile.SetValue(2 * 1024 + u_off, local_tile.GetValue(2 * 1024 + u_off) + g2 * ws[q]);
                    }
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t c = 0; c < 3; ++c) {
            for (int32_t r = 0; r < th; ++r) {
                int32_t gm_off = c * plane_tex + (yStart + r) * Tw + xStart;
                int32_t ub_off = c * 1024 + r * TB_TEXEL_TILE;
                AscendC::DataCopy(dtex_g[gm_off], local_tile[ub_off], row_copy);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void launch_tex_bin_count(
    void* stream, uint32_t blockDim, uint8_t* uv_gm, uint8_t* tri_id_gm,
    uint8_t* p_tiles_gm, uint8_t* counts_gm, int32_t Th, int32_t Tw, int32_t N,
    int32_t ntx, int32_t tiles_stride, int32_t boundary_mode) {
    tex_bin_count_kernel<<<blockDim, nullptr, stream>>>(
        uv_gm, tri_id_gm, p_tiles_gm, counts_gm, Th, Tw, N, ntx, tiles_stride, boundary_mode);
}

extern "C" void launch_tex_bin_scatter(
    void* stream, uint32_t blockDim, uint8_t* p_tiles_gm, uint8_t* write_off_gm,
    uint8_t* bin_pixels_gm, int32_t N, int32_t tiles_stride, uint32_t max_bin_entries) {
    tex_bin_scatter_kernel<<<blockDim, nullptr, stream>>>(
        p_tiles_gm, write_off_gm, bin_pixels_gm, N, tiles_stride, max_bin_entries);
}

extern "C" void launch_texture_bwd_texel_tiled(
    void* stream, uint32_t blockDim, uint8_t* uv_gm, uint8_t* d_out_gm,
    uint8_t* tile_off_gm, uint8_t* bin_pixels_gm, uint8_t* d_tex_gm,
    int32_t Th, int32_t Tw, int32_t N, int32_t ntx, int32_t nty, int32_t boundary_mode) {
    texture_bwd_texel_tiled_kernel<<<blockDim, nullptr, stream>>>(
        uv_gm, d_out_gm, tile_off_gm, bin_pixels_gm, d_tex_gm, Th, Tw, N, ntx, nty, boundary_mode);
}
