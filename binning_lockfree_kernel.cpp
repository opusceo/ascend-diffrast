// Lock-free Two-Level Tile Binning kernels for Ascend 910C (v0.2.0).
// 3 passes with zero global atomics and deterministic CSR output:
//   Pass 1 (bin_count_kernel):      32 AIV cores compute per-core tile histograms in UB + TileBox.
//   Pass 2 (bin_prefix_sum_kernel): 1 AIV core computes columnar prefix sums in 256-tile strips.
//   Pass 3 (bin_scatter_kernel):    32 AIV cores scatter triangle IDs into disjoint CSR slices.

#include "kernel_operator.h"

constexpr int32_t BIN_NUM_CORES = 32;
constexpr int32_t BIN_COARSE_TILE = 32;
constexpr int32_t BIN_TRI_BATCH = 64;
constexpr int32_t BIN_STRIP_TILES = 256;

// Align per-core triangle count to 4 triangles (16 uint16 = 32 bytes) so
// DataCopy(box_g[tb * 4], ...) is always 32B-aligned and race-free across cores.
__aicore__ inline int32_t compute_t_per_core_aligned(int32_t T) {
    int32_t raw = (T + BIN_NUM_CORES - 1) / BIN_NUM_CORES;
    return ((raw + 3) / 4) * 4;
}

// PASS 1: Per-core histogram in UB + precompute TileBox (0 atomics)
extern "C" __global__ __aicore__ void bin_count_kernel(
    GM_ADDR pos_gm,
    GM_ADDR tri_gm,
    GM_ADDR boxes_gm,
    GM_ADDR counts_gm,
    int32_t T,
    int32_t H,
    int32_t W,
    int32_t ntx,
    int32_t nty,
    int32_t tiles_stride) {
    int32_t cid = AscendC::GetBlockIdx();
    if (cid >= BIN_NUM_CORES) {
        return;
    }

    int32_t t_per_core = compute_t_per_core_aligned(T);
    int32_t t_start = cid * t_per_core;
    int32_t t_end = (t_start + t_per_core < T) ? (t_start + t_per_core) : T;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cnt_buf, box_ub_buf;
    pipe.InitBuffer(cnt_buf, tiles_stride * sizeof(uint32_t));
    pipe.InitBuffer(box_ub_buf, BIN_TRI_BATCH * 4 * sizeof(uint16_t));
    AscendC::LocalTensor<uint32_t> local_cnt = cnt_buf.Get<uint32_t>();
    AscendC::LocalTensor<uint16_t> box_ub = box_ub_buf.Get<uint16_t>();

    AscendC::Duplicate<uint32_t>(local_cnt, 0u, tiles_stride);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::GlobalTensor<float> pos_g;
    AscendC::GlobalTensor<int32_t> tri_g;
    AscendC::GlobalTensor<uint16_t> box_g;
    AscendC::GlobalTensor<uint32_t> cnt_g;
    pos_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pos_gm));
    tri_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tri_gm));
    box_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(boxes_gm));
    cnt_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(counts_gm));

    float half_w = 0.5f * static_cast<float>(W);
    float half_h = 0.5f * static_cast<float>(H);
    float inv_tile = 1.0f / static_cast<float>(BIN_COARSE_TILE);

    for (int32_t tb = t_start; tb < t_end; tb += BIN_TRI_BATCH) {
        int32_t batch_n = (tb + BIN_TRI_BATCH <= t_end) ? BIN_TRI_BATCH : (t_end - tb);
        for (int32_t k = 0; k < batch_n; ++k) {
            int32_t t = tb + k;
            int32_t i0 = tri_g.GetValue(t * 3 + 0);
            int32_t i1 = tri_g.GetValue(t * 3 + 1);
            int32_t i2 = tri_g.GetValue(t * 3 + 2);

            float x0_c = pos_g.GetValue(i0 * 4 + 0);
            float y0_c = pos_g.GetValue(i0 * 4 + 1);
            float z0_c = pos_g.GetValue(i0 * 4 + 2);
            float w0 = pos_g.GetValue(i0 * 4 + 3);

            float x1_c = pos_g.GetValue(i1 * 4 + 0);
            float y1_c = pos_g.GetValue(i1 * 4 + 1);
            float z1_c = pos_g.GetValue(i1 * 4 + 2);
            float w1 = pos_g.GetValue(i1 * 4 + 3);

            float x2_c = pos_g.GetValue(i2 * 4 + 0);
            float y2_c = pos_g.GetValue(i2 * 4 + 1);
            float z2_c = pos_g.GetValue(i2 * 4 + 2);
            float w2 = pos_g.GetValue(i2 * 4 + 3);

            float f0 = z0_c + w0;
            float f1 = z1_c + w1;
            float f2 = z2_c + w2;
            bool in0 = (f0 >= 0.0f && w0 > 1e-6f);
            bool in1 = (f1 >= 0.0f && w1 > 1e-6f);
            bool in2 = (f2 >= 0.0f && w2 > 1e-6f);

            float min_x = 0.0f, max_x = 0.0f, min_y = 0.0f, max_y = 0.0f;
            if (in0 && in1 && in2) {
                // Fast path (99% of triangles): all 3 vertices in front of near plane
                float iw0 = 1.0f / w0;
                float iw1 = 1.0f / w1;
                float iw2 = 1.0f / w2;
                float sx0 = (x0_c * iw0 + 1.0f) * half_w;
                float sy0 = (y0_c * iw0 + 1.0f) * half_h;
                float sx1 = (x1_c * iw1 + 1.0f) * half_w;
                float sy1 = (y1_c * iw1 + 1.0f) * half_h;
                float sx2 = (x2_c * iw2 + 1.0f) * half_w;
                float sy2 = (y2_c * iw2 + 1.0f) * half_h;

                min_x = (sx0 < sx1 ? (sx0 < sx2 ? sx0 : sx2) : (sx1 < sx2 ? sx1 : sx2));
                max_x = (sx0 > sx1 ? (sx0 > sx2 ? sx0 : sx2) : (sx1 > sx2 ? sx1 : sx2));
                min_y = (sy0 < sy1 ? (sy0 < sy2 ? sy0 : sy2) : (sy1 < sy2 ? sy1 : sy2));
                max_y = (sy0 > sy1 ? (sy0 > sy2 ? sy0 : sy2) : (sy1 > sy2 ? sy1 : sy2));
            } else if (!in0 && !in1 && !in2) {
                box_ub.SetValue(k * 4 + 0, 0xFFFF);
                continue;
            } else {
                // Register-only AABB near-plane clipping (max 4 vertices, 0 dynamic allocations)
                float vx[3] = {x0_c, x1_c, x2_c};
                float vy[3] = {y0_c, y1_c, y2_c};
                float vz[3] = {z0_c, z1_c, z2_c};
                float vw[3] = {w0, w1, w2};
                float vf[3] = {f0, f1, f2};
                bool vin[3] = {in0, in1, in2};

                float px[4], py[4], pw[4];
                int32_t n_out = 0;
                for (int32_t e = 0; e < 3; ++e) {
                    int32_t ne = (e + 1 == 3) ? 0 : (e + 1);
                    if (vin[e]) {
                        px[n_out] = vx[e];
                        py[n_out] = vy[e];
                        pw[n_out] = vw[e];
                        ++n_out;
                    }
                    if (vin[e] != vin[ne]) {
                        float denom = vf[e] - vf[ne];
                        float alpha = (denom != 0.0f) ? (vf[e] / denom) : 0.0f;
                        float cw = vw[e] + alpha * (vw[ne] - vw[e]);
                        if (cw > 1e-6f) {
                            px[n_out] = vx[e] + alpha * (vx[ne] - vx[e]);
                            py[n_out] = vy[e] + alpha * (vy[ne] - vy[e]);
                            pw[n_out] = cw;
                            ++n_out;
                        }
                    }
                }
                if (n_out < 3) {
                    box_ub.SetValue(k * 4 + 0, 0xFFFF);
                    continue;
                }
                min_x = 1e30f; max_x = -1e30f;
                min_y = 1e30f; max_y = -1e30f;
                for (int32_t i = 0; i < n_out; ++i) {
                    float iw = 1.0f / pw[i];
                    float sx = (px[i] * iw + 1.0f) * half_w;
                    float sy = (py[i] * iw + 1.0f) * half_h;
                    if (sx < min_x) min_x = sx;
                    if (sx > max_x) max_x = sx;
                    if (sy < min_y) min_y = sy;
                    if (sy > max_y) max_y = sy;
                }
            }

            if (max_x < 0.0f || min_x >= static_cast<float>(W) ||
                max_y < 0.0f || min_y >= static_cast<float>(H)) {
                box_ub.SetValue(k * 4 + 0, 0xFFFF);
                continue;
            }

            int32_t x0 = static_cast<int32_t>(min_x * inv_tile);
            int32_t x1 = static_cast<int32_t>(max_x * inv_tile);
            int32_t y0 = static_cast<int32_t>(min_y * inv_tile);
            int32_t y1 = static_cast<int32_t>(max_y * inv_tile);
            if (x0 < 0) x0 = 0;
            if (y0 < 0) y0 = 0;
            if (x1 >= ntx) x1 = ntx - 1;
            if (y1 >= nty) y1 = nty - 1;

            box_ub.SetValue(k * 4 + 0, static_cast<uint16_t>(x0));
            box_ub.SetValue(k * 4 + 1, static_cast<uint16_t>(x1));
            box_ub.SetValue(k * 4 + 2, static_cast<uint16_t>(y0));
            box_ub.SetValue(k * 4 + 3, static_cast<uint16_t>(y1));

            for (int32_t ty = y0; ty <= y1; ++ty) {
                int32_t row_base = ty * ntx;
                for (int32_t tx = x0; tx <= x1; ++tx) {
                    int32_t tid = row_base + tx;
                    local_cnt.SetValue(tid, local_cnt.GetValue(tid) + 1u);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        int32_t copy_u16 = ((batch_n * 4 + 15) / 16) * 16;
        AscendC::DataCopy(box_g[tb * 4], box_ub, copy_u16);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(cnt_g[cid * tiles_stride], local_cnt, tiles_stride);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// PASS 2: Columnar prefix sum on 1 AIV core (in strips of 256 tiles)
extern "C" __global__ __aicore__ void bin_prefix_sum_kernel(
    GM_ADDR counts_gm,
    GM_ADDR write_off_gm,
    GM_ADDR tile_off_gm,
    GM_ADDR meta_gm,
    int32_t num_tiles,
    int32_t tiles_stride,
    uint32_t max_bin_entries) {
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> strip_buf, off_buf;
    pipe.InitBuffer(strip_buf, BIN_NUM_CORES * BIN_STRIP_TILES * sizeof(uint32_t));
    pipe.InitBuffer(off_buf, (BIN_STRIP_TILES + 8) * sizeof(uint32_t));
    AscendC::LocalTensor<uint32_t> strip = strip_buf.Get<uint32_t>();
    AscendC::LocalTensor<uint32_t> t_off = off_buf.Get<uint32_t>();

    AscendC::GlobalTensor<uint32_t> cnt_g;
    AscendC::GlobalTensor<uint32_t> woff_g;
    AscendC::GlobalTensor<uint32_t> toff_g;
    AscendC::GlobalTensor<uint32_t> meta_g;
    cnt_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(counts_gm));
    woff_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(write_off_gm));
    toff_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tile_off_gm));
    meta_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(meta_gm));

    uint32_t running = 0;
    uint32_t overflow = 0;

    for (int32_t t0 = 0; t0 < num_tiles; t0 += BIN_STRIP_TILES) {
        int32_t n = (t0 + BIN_STRIP_TILES <= num_tiles) ? BIN_STRIP_TILES : (num_tiles - t0);
        int32_t n_aligned = ((n + 7) / 8) * 8;

        for (int32_t c = 0; c < BIN_NUM_CORES; ++c) {
            AscendC::DataCopy(strip[c * BIN_STRIP_TILES], cnt_g[c * tiles_stride + t0], n_aligned);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t k = 0; k < n; ++k) {
            t_off.SetValue(k, running);
            for (int32_t c = 0; c < BIN_NUM_CORES; ++c) {
                uint32_t val = strip.GetValue(c * BIN_STRIP_TILES + k);
                strip.SetValue(c * BIN_STRIP_TILES + k, running);
                if (running + val > max_bin_entries) {
                    overflow = 1;
                    running = max_bin_entries;
                } else {
                    running += val;
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t c = 0; c < BIN_NUM_CORES; ++c) {
            AscendC::DataCopy(woff_g[c * tiles_stride + t0], strip[c * BIN_STRIP_TILES], n_aligned);
        }
        AscendC::DataCopy(toff_g[t0], t_off, n_aligned);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Write final tile_offsets[num_tiles] and meta[0..1] via MTE3 DataCopy
    // (GlobalTensor::SetValue uses scalar cache and is not coherent with MTE2 DataCopy in subsequent kernels)
    AscendC::Duplicate(t_off, 0u, 8);
    t_off.SetValue(0, running);
    t_off.SetValue(1, overflow);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(meta_g, t_off, 8);
    AscendC::DataCopyExtParams pad_1u32{1, static_cast<uint32_t>(sizeof(uint32_t)), 0, 0, 0};
    AscendC::DataCopyPad(toff_g[num_tiles], t_off, pad_1u32);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// PASS 3: Lock-free scatter into CSR array (0 atomics, 100% deterministic)
extern "C" __global__ __aicore__ void bin_scatter_kernel(
    GM_ADDR boxes_gm,
    GM_ADDR write_off_gm,
    GM_ADDR bin_tris_gm,
    int32_t T,
    int32_t ntx,
    int32_t tiles_stride,
    uint32_t max_bin_entries) {
    int32_t cid = AscendC::GetBlockIdx();
    if (cid >= BIN_NUM_CORES) {
        return;
    }

    int32_t t_per_core = compute_t_per_core_aligned(T);
    int32_t t_start = cid * t_per_core;
    int32_t t_end = (t_start + t_per_core < T) ? (t_start + t_per_core) : T;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cur_buf, box_buf, stage_buf;
    pipe.InitBuffer(cur_buf, tiles_stride * sizeof(uint32_t));
    pipe.InitBuffer(box_buf, BIN_TRI_BATCH * 4 * sizeof(uint16_t));
    pipe.InitBuffer(stage_buf, 8 * sizeof(int32_t));
    AscendC::LocalTensor<uint32_t> cursor = cur_buf.Get<uint32_t>();
    AscendC::LocalTensor<uint16_t> box_ub = box_buf.Get<uint16_t>();
    AscendC::LocalTensor<int32_t> stage_ub = stage_buf.Get<int32_t>();

    AscendC::GlobalTensor<uint16_t> box_g;
    AscendC::GlobalTensor<uint32_t> woff_g;
    AscendC::GlobalTensor<int32_t> out_g;
    box_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(boxes_gm));
    woff_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(write_off_gm));
    out_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bin_tris_gm));

    AscendC::DataCopy(cursor, woff_g[cid * tiles_stride], tiles_stride);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopyExtParams pad_1i32{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};

    for (int32_t tb = t_start; tb < t_end; tb += BIN_TRI_BATCH) {
        int32_t batch_n = (tb + BIN_TRI_BATCH <= t_end) ? BIN_TRI_BATCH : (t_end - tb);
        int32_t copy_u16 = ((batch_n * 4 + 15) / 16) * 16;

        AscendC::DataCopy(box_ub, box_g[tb * 4], copy_u16);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t k = 0; k < batch_n; ++k) {
            uint16_t x0 = box_ub.GetValue(k * 4 + 0);
            if (x0 == 0xFFFF) {
                continue;
            }

            uint16_t x1 = box_ub.GetValue(k * 4 + 1);
            uint16_t y0 = box_ub.GetValue(k * 4 + 2);
            uint16_t y1 = box_ub.GetValue(k * 4 + 3);
            int32_t tri_id = tb + k;

            for (int32_t ty = y0; ty <= y1; ++ty) {
                int32_t row_base = ty * ntx;
                for (int32_t tx = x0; tx <= x1; ++tx) {
                    int32_t tid = row_base + tx;
                    uint32_t dst = cursor.GetValue(tid);
                    if (dst < max_bin_entries) {
                        stage_ub.SetValue(0, tri_id);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::DataCopyPad(out_g[dst], stage_ub, pad_1i32);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        cursor.SetValue(tid, dst + 1u);
                    }
                }
            }
        }
    }
}

extern "C" void launch_bin_count(
    void* stream,
    uint32_t blockDim,
    uint8_t* pos_gm,
    uint8_t* tri_gm,
    uint8_t* boxes_gm,
    uint8_t* counts_gm,
    int32_t T,
    int32_t H,
    int32_t W,
    int32_t ntx,
    int32_t nty,
    int32_t tiles_stride) {
    bin_count_kernel<<<blockDim, nullptr, stream>>>(
        pos_gm, tri_gm, boxes_gm, counts_gm, T, H, W, ntx, nty, tiles_stride);
}

extern "C" void launch_bin_prefix_sum(
    void* stream,
    uint8_t* counts_gm,
    uint8_t* write_off_gm,
    uint8_t* tile_off_gm,
    uint8_t* meta_gm,
    int32_t num_tiles,
    int32_t tiles_stride,
    uint32_t max_bin_entries) {
    bin_prefix_sum_kernel<<<1, nullptr, stream>>>(
        counts_gm, write_off_gm, tile_off_gm, meta_gm, num_tiles, tiles_stride, max_bin_entries);
}

extern "C" void launch_bin_scatter(
    void* stream,
    uint32_t blockDim,
    uint8_t* boxes_gm,
    uint8_t* write_off_gm,
    uint8_t* bin_tris_gm,
    int32_t T,
    int32_t ntx,
    int32_t tiles_stride,
    uint32_t max_bin_entries) {
    bin_scatter_kernel<<<blockDim, nullptr, stream>>>(
        boxes_gm, write_off_gm, bin_tris_gm, T, ntx, tiles_stride, max_bin_entries);
}
