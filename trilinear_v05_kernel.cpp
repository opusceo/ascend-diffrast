// Ascend C kernels for ascend-diffrast v0.5.0:
//   - General C-channel SoA textures [C, H, W] (C >= 1)
//   - Multi-pass chunked Shared Postman binning (<= 8192 tiles/pass, no 8192 cap)
//   - 33x33 Tile-Swizzled Forward & Atomic-Free Backward + Halo Fold
//
// Zero GM atomics, 100% static shapes per pass for NPUGraph, MTE3 DataCopyPad
// for all GM writes.
#include "kernel_operator.h"
#include "trilinear_v05_fraction.h"

constexpr int32_t V05_CORES = 32;
constexpr int32_t V05_BATCH = 256;
constexpr int32_t V05_MAX_LEVELS = 32;
constexpr int32_t V05_TILE_INTERIOR = 32;
constexpr int32_t V05_TILE_HALO = 33;
constexpr int32_t V05_TILE_CHAN_STRIDE = 1096;  // align_up(33*33, 8)
constexpr int32_t V05_HALO_STRIP_PER_CHAN = 72; // align_up(32+32+1, 8)
constexpr int32_t V05_TILE_META_STRIDE = 10;
constexpr int32_t V05_TASK_META_STRIDE = 4;
constexpr int32_t V05_MAX_TILES_PER_BIN_PASS = 8192;
constexpr int32_t V05_MAX_TILES_PER_SCATTER_PASS = 1024;
constexpr int32_t V05_STORAGE_FP32 = 0;
constexpr int32_t V05_STORAGE_BF16 = 1;
constexpr int32_t V05_STORAGE_FP16 = 2;

extern "C" void launch_bin_prefix_sum(
    void* stream, uint8_t* counts_gm, uint8_t* write_off_gm, uint8_t* tile_off_gm,
    uint8_t* meta_gm, int32_t num_tiles, int32_t tiles_stride, uint32_t max_bin_entries);

__aicore__ inline int32_t v05_floor_f32(float x) {
    int32_t i = static_cast<int32_t>(x);
    if (static_cast<float>(i) > x) {
        --i;
    }
    return i;
}

__aicore__ inline int32_t v05_map_idx(int32_t i, int32_t n, int32_t boundary) {
    if (boundary == 0) {
        const int32_t r = i % n;
        return (r < 0) ? (r + n) : r;
    }
    return (i < 0) ? 0 : (i >= n ? (n - 1) : i);
}

__aicore__ inline int32_t v05_p_per_core_aligned(int32_t n) {
    const int32_t blocks = static_cast<int32_t>(AscendC::GetBlockNum());
    const int32_t raw = (n + blocks - 1) / blocks;
    return ((raw + 3) / 4) * 4;
}

// ---------------------------------------------------------------------------
// 1. Pack planar fine levels [C, H_l, W_l] -> [tile_id, C, 33, 33] (512B aligned)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void pack_swizzled_fine_levels_v05_kernel(
    GM_ADDR pyramid_gm,
    GM_ADDR level_dims_gm,
    GM_ADDR level_planar_offsets_gm,
    GM_ADDR tile_meta_gm,
    GM_ADDR swizzled_gm,
    int32_t channels,
    int32_t tile_elems,
    int32_t levels,
    int32_t total_fine_tiles,
    int32_t boundary,
    int32_t storage_dtype) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= V05_CORES || channels < 1 || levels <= 0 || levels > V05_MAX_LEVELS || total_fine_tiles <= 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> row_buf, out_buf, out16_buf;
    pipe.InitBuffer(row_buf, 64 * sizeof(float));
    pipe.InitBuffer(out_buf, static_cast<uint32_t>(V05_TILE_CHAN_STRIDE) * sizeof(float));
    pipe.InitBuffer(out16_buf, static_cast<uint32_t>(V05_TILE_CHAN_STRIDE) * sizeof(uint16_t));

    AscendC::LocalTensor<float> row_ub = row_buf.Get<float>();
    AscendC::LocalTensor<float> out_ub = out_buf.Get<float>();
    AscendC::LocalTensor<bfloat16_t> out_bf16_ub = out16_buf.Get<bfloat16_t>();
    AscendC::LocalTensor<half> out_fp16_ub = out16_buf.Get<half>();

    AscendC::GlobalTensor<float> pyr_g, swiz_g;
    AscendC::GlobalTensor<bfloat16_t> swiz_bf16_g;
    AscendC::GlobalTensor<half> swiz_fp16_g;
    AscendC::GlobalTensor<int32_t> dims_g, poff_g, tmeta_g;
    pyr_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pyramid_gm));
    swiz_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(swizzled_gm));
    swiz_bf16_g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(swizzled_gm));
    swiz_fp16_g.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(swizzled_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    poff_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_planar_offsets_gm));
    tmeta_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tile_meta_gm));

    const int32_t blocks = static_cast<int32_t>(AscendC::GetBlockNum());
    AscendC::DataCopyExtParams cp_row{1, 0, 0, 0, 0};
    AscendC::DataCopyExtParams cp_chan{1, static_cast<uint32_t>(V05_TILE_HALO * V05_TILE_HALO * sizeof(float)), 0, 0, 0};
    AscendC::DataCopyExtParams cp_chan16{1, static_cast<uint32_t>(V05_TILE_HALO * V05_TILE_HALO * sizeof(uint16_t)), 0, 0, 0};

    for (int32_t tid = cid; tid < total_fine_tiles; tid += blocks) {
        const int32_t mbase = tid * V05_TILE_META_STRIDE;
        const int32_t lv = tmeta_g.GetValue(mbase + 0);
        const int32_t tx = tmeta_g.GetValue(mbase + 1);
        const int32_t ty = tmeta_g.GetValue(mbase + 2);
        const int32_t tw = tmeta_g.GetValue(mbase + 3);
        const int32_t th = tmeta_g.GetValue(mbase + 4);
        const int32_t lh = dims_g.GetValue(lv * 2 + 0);
        const int32_t lw = dims_g.GetValue(lv * 2 + 1);
        const int32_t plane = lh * lw;
        const int32_t p_off = poff_g.GetValue(lv);
        const int32_t x_base = tx * V05_TILE_INTERIOR;
        const int32_t y_base = ty * V05_TILE_INTERIOR;
        const int32_t right_x = v05_map_idx(x_base + tw, lw, boundary);
        const int32_t bot_y = v05_map_idx(y_base + th, lh, boundary);
        const int32_t dst_tile = tid * tile_elems;

        for (int32_t c = 0; c < channels; ++c) {
            const int32_t chan_base = p_off + c * plane;
            AscendC::Duplicate(out_ub, 0.0f, V05_TILE_CHAN_STRIDE);
            AscendC::PipeBarrier<PIPE_ALL>();

            cp_row.blockLen = static_cast<uint32_t>(tw * static_cast<int32_t>(sizeof(float)));
            for (int32_t ly = 0; ly < th; ++ly) {
                const int32_t sy = y_base + ly;
                AscendC::DataCopyPad(row_ub, pyr_g[chan_base + sy * lw + x_base], cp_row,
                                     AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                AscendC::PipeBarrier<PIPE_ALL>();
                for (int32_t lx = 0; lx < tw; ++lx) {
                    out_ub.SetValue(ly * V05_TILE_HALO + lx, row_ub.GetValue(lx));
                }
                const float rval = pyr_g.GetValue(chan_base + sy * lw + right_x);
                out_ub.SetValue(ly * V05_TILE_HALO + tw, rval);
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            for (int32_t lx = 0; lx < tw; ++lx) {
                const float bval = pyr_g.GetValue(chan_base + bot_y * lw + (x_base + lx));
                out_ub.SetValue(th * V05_TILE_HALO + lx, bval);
            }
            const float cval = pyr_g.GetValue(chan_base + bot_y * lw + right_x);
            out_ub.SetValue(th * V05_TILE_HALO + tw, cval);
            AscendC::PipeBarrier<PIPE_ALL>();

            if (storage_dtype == V05_STORAGE_BF16) {
                AscendC::Cast(out_bf16_ub, out_ub, AscendC::RoundMode::CAST_ROUND, V05_TILE_CHAN_STRIDE);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopyPad(swiz_bf16_g[dst_tile + c * V05_TILE_CHAN_STRIDE], out_bf16_ub, cp_chan16);
            } else if (storage_dtype == V05_STORAGE_FP16) {
                AscendC::Cast(out_fp16_ub, out_ub, AscendC::RoundMode::CAST_ROUND, V05_TILE_CHAN_STRIDE);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopyPad(swiz_fp16_g[dst_tile + c * V05_TILE_CHAN_STRIDE], out_fp16_ub, cp_chan16);
            } else {
                AscendC::DataCopyPad(swiz_g[dst_tile + c * V05_TILE_CHAN_STRIDE], out_ub, cp_chan);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Pack coarse levels [coarse_start_level..L-1] into 32B-aligned UB buffer
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void pack_coarse_levels_v05_kernel(
    GM_ADDR pyramid_gm,
    GM_ADDR level_dims_gm,
    GM_ADDR level_planar_offsets_gm,
    GM_ADDR level_coarse_offsets_gm,
    GM_ADDR coarse_buf_gm,
    int32_t channels,
    int32_t levels,
    int32_t coarse_start_level) {
    if (AscendC::GetBlockIdx() != 0 || coarse_start_level >= levels || channels < 1) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_buf;
    pipe.InitBuffer(tmp_buf, 1024 * sizeof(float));
    AscendC::LocalTensor<float> tmp_ub = tmp_buf.Get<float>();

    AscendC::GlobalTensor<float> pyr_g, coarse_g;
    AscendC::GlobalTensor<int32_t> dims_g, poff_g, coff_g;
    pyr_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pyramid_gm));
    coarse_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(coarse_buf_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    poff_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_planar_offsets_gm));
    coff_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_coarse_offsets_gm));

    AscendC::DataCopyExtParams cp{1, 0, 0, 0, 0};
    for (int32_t lv = coarse_start_level; lv < levels; ++lv) {
        const int32_t lh = dims_g.GetValue(lv * 2 + 0);
        const int32_t lw = dims_g.GetValue(lv * 2 + 1);
        const int32_t elems = channels * lh * lw;
        const int32_t p_off = poff_g.GetValue(lv);
        const int32_t c_off = coff_g.GetValue(lv);
        for (int32_t off = 0; off < elems; off += 1024) {
            const int32_t cnt = (off + 1024 <= elems) ? 1024 : (elems - off);
            cp.blockLen = static_cast<uint32_t>(cnt * static_cast<int32_t>(sizeof(float)));
            AscendC::DataCopyPad(tmp_ub, pyr_g[p_off + off], cp, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(coarse_g[c_off + off], tmp_ub, cp);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Multi-pass Shared Postman Count (chunked [pass_tile_base, +pass_tile_count))
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void trilinear_v05_postman_count_kernel(
    GM_ADDR level_dims_gm,
    GM_ADDR level_ntx_gm,
    GM_ADDR level_fine_tile_base_gm,
    GM_ADDR uv_gm,
    GM_ADDR lod_gm,
    GM_ADDR tri_id_gm,
    GM_ADDR p_tiles_gm,
    GM_ADDR counts_gm,
    int32_t levels,
    int32_t coarse_start_level,
    int32_t n,
    int32_t tiles_stride,
    int32_t pass_tile_base,
    int32_t pass_tile_count,
    int32_t write_ptiles,
    int32_t boundary) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= V05_CORES || n <= 0 || pass_tile_count <= 0 || pass_tile_count > V05_MAX_TILES_PER_BIN_PASS) {
        return;
    }

    const int32_t p_per_core = v05_p_per_core_aligned(n);
    const int32_t p_start = cid * p_per_core;
    const int32_t p_end = (p_start + p_per_core <= n) ? (p_start + p_per_core) : n;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> hist_buf, pt_buf, u_buf, v_buf, lod_buf, tid_buf;
    pipe.InitBuffer(hist_buf, static_cast<uint32_t>(V05_MAX_TILES_PER_BIN_PASS) * sizeof(uint32_t));
    pipe.InitBuffer(pt_buf, V05_BATCH * 2 * sizeof(int32_t));
    pipe.InitBuffer(u_buf, V05_BATCH * sizeof(float));
    pipe.InitBuffer(v_buf, V05_BATCH * sizeof(float));
    pipe.InitBuffer(lod_buf, V05_BATCH * sizeof(float));
    pipe.InitBuffer(tid_buf, V05_BATCH * sizeof(float));

    AscendC::LocalTensor<uint32_t> hist_ub = hist_buf.Get<uint32_t>();
    AscendC::LocalTensor<int32_t> pt_ub = pt_buf.Get<int32_t>();
    AscendC::LocalTensor<float> u_ub = u_buf.Get<float>();
    AscendC::LocalTensor<float> v_ub = v_buf.Get<float>();
    AscendC::LocalTensor<float> lod_ub = lod_buf.Get<float>();
    AscendC::LocalTensor<float> tid_ub = tid_buf.Get<float>();

    AscendC::Duplicate(hist_ub, static_cast<uint32_t>(0), pass_tile_count);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::GlobalTensor<float> uv_g, lod_g, tid_g;
    AscendC::GlobalTensor<int32_t> dims_g, ntx_g, fbase_g, ptiles_g;
    AscendC::GlobalTensor<uint32_t> counts_g;
    uv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uv_gm));
    lod_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lod_gm));
    tid_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tri_id_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    ntx_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_ntx_gm));
    fbase_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_fine_tile_base_gm));
    ptiles_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p_tiles_gm));
    counts_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(counts_gm));

    const float max_lod = static_cast<float>(levels - 1);
    const int32_t pass_tile_end = pass_tile_base + pass_tile_count;
    AscendC::DataCopyExtParams cp_in{1, 0, 0, 0, 0};
    AscendC::DataCopyExtParams cp_pt{1, 0, 0, 0, 0};

    for (int32_t p0 = p_start; p0 < p_end; p0 += V05_BATCH) {
        const int32_t cnt = (p0 + V05_BATCH <= p_end) ? V05_BATCH : (p_end - p0);
        cp_in.blockLen = static_cast<uint32_t>(cnt * static_cast<int32_t>(sizeof(float)));
        AscendC::DataCopyPad(u_ub, uv_g[p0], cp_in, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        AscendC::DataCopyPad(v_ub, uv_g[n + p0], cp_in, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        AscendC::DataCopyPad(lod_ub, lod_g[p0], cp_in, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        AscendC::DataCopyPad(tid_ub, tid_g[p0], cp_in, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t k = 0; k < cnt; ++k) {
            int32_t t0 = -1;
            int32_t t1 = -1;
            if (tid_ub.GetValue(k) > 0.5f) {
                float lf = lod_ub.GetValue(k);
                if (lf < 0.0f) lf = 0.0f;
                if (lf > max_lod) lf = max_lod;
                const int32_t l0 = v05_floor_f32(lf);
                const int32_t l1 = (l0 + 1 < levels) ? (l0 + 1) : l0;
                const float u = u_ub.GetValue(k);
                const float v = v_ub.GetValue(k);

                if (l0 < coarse_start_level) {
                    const int32_t lh = dims_g.GetValue(l0 * 2 + 0);
                    const int32_t lw = dims_g.GetValue(l0 * 2 + 1);
                    const int32_t ix = v05_map_idx(v05_base(u, lw, u * static_cast<float>(lw) - 0.5f), lw, boundary);
                    const int32_t iy = v05_map_idx(v05_base(v, lh, v * static_cast<float>(lh) - 0.5f), lh, boundary);
                    t0 = fbase_g.GetValue(l0) + (iy / V05_TILE_INTERIOR) * ntx_g.GetValue(l0) + (ix / V05_TILE_INTERIOR);
                    if (t0 >= pass_tile_base && t0 < pass_tile_end) {
                        const int32_t local_t = t0 - pass_tile_base;
                        hist_ub.SetValue(local_t, hist_ub.GetValue(local_t) + 1u);
                    }
                }
                if (l1 != l0 && l1 < coarse_start_level) {
                    const int32_t lh = dims_g.GetValue(l1 * 2 + 0);
                    const int32_t lw = dims_g.GetValue(l1 * 2 + 1);
                    const int32_t ix = v05_map_idx(v05_base(u, lw, u * static_cast<float>(lw) - 0.5f), lw, boundary);
                    const int32_t iy = v05_map_idx(v05_base(v, lh, v * static_cast<float>(lh) - 0.5f), lh, boundary);
                    t1 = fbase_g.GetValue(l1) + (iy / V05_TILE_INTERIOR) * ntx_g.GetValue(l1) + (ix / V05_TILE_INTERIOR);
                    if (t1 >= pass_tile_base && t1 < pass_tile_end) {
                        const int32_t local_t = t1 - pass_tile_base;
                        hist_ub.SetValue(local_t, hist_ub.GetValue(local_t) + 1u);
                    }
                }
            }
            if (write_ptiles != 0) {
                pt_ub.SetValue(k * 2 + 0, t0);
                pt_ub.SetValue(k * 2 + 1, t1);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        if (write_ptiles != 0) {
            cp_pt.blockLen = static_cast<uint32_t>(cnt * 2 * static_cast<int32_t>(sizeof(int32_t)));
            AscendC::DataCopyPad(ptiles_g[p0 * 2], pt_ub, cp_pt);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    AscendC::DataCopyExtParams cp_hist{1, static_cast<uint32_t>(pass_tile_count * static_cast<int32_t>(sizeof(uint32_t))), 0, 0, 0};
    AscendC::DataCopyPad(counts_g[cid * tiles_stride + pass_tile_base], hist_ub, cp_hist);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// ---------------------------------------------------------------------------
// 4. Shared Postman 4-stream Scatter (bin_entries, csr_u, csr_v, csr_lod)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void trilinear_v05_postman_scatter_kernel(
    GM_ADDR p_tiles_gm,
    GM_ADDR write_off_gm,
    GM_ADDR uv_gm,
    GM_ADDR lod_gm,
    GM_ADDR bin_entries_gm,
    GM_ADDR csr_u_gm,
    GM_ADDR csr_v_gm,
    GM_ADDR csr_lod_gm,
    GM_ADDR pixel_to_csr_gm,
    int32_t n,
    int32_t tiles_stride,
    int32_t pass_tile_base,
    int32_t pass_tile_count,
    int32_t pass_idx,
    uint32_t max_entries) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= V05_CORES || n <= 0 || pass_tile_count <= 0 || pass_tile_count > V05_MAX_TILES_PER_SCATTER_PASS) {
        return;
    }

    const int32_t p_per_core = v05_p_per_core_aligned(n);
    const int32_t p_start = cid * p_per_core;
    const int32_t p_end = (p_start + p_per_core <= n) ? (p_start + p_per_core) : n;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> woff_buf, wc_ent_buf, wc_u_buf, wc_v_buf, wc_lod_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> wc_cnt_buf, wc_dst_buf, pt_buf, u_buf, v_buf, lod_buf, p2c_buf;
    pipe.InitBuffer(woff_buf, static_cast<uint32_t>(V05_MAX_TILES_PER_SCATTER_PASS) * sizeof(uint32_t));
    pipe.InitBuffer(wc_ent_buf, static_cast<uint32_t>(V05_MAX_TILES_PER_SCATTER_PASS) * 8u * sizeof(uint32_t));
    pipe.InitBuffer(wc_u_buf, static_cast<uint32_t>(V05_MAX_TILES_PER_SCATTER_PASS) * 8u * sizeof(float));
    pipe.InitBuffer(wc_v_buf, static_cast<uint32_t>(V05_MAX_TILES_PER_SCATTER_PASS) * 8u * sizeof(float));
    pipe.InitBuffer(wc_lod_buf, static_cast<uint32_t>(V05_MAX_TILES_PER_SCATTER_PASS) * 8u * sizeof(float));
    pipe.InitBuffer(wc_cnt_buf, static_cast<uint32_t>(V05_MAX_TILES_PER_SCATTER_PASS) * sizeof(uint32_t));
    pipe.InitBuffer(wc_dst_buf, static_cast<uint32_t>(V05_MAX_TILES_PER_SCATTER_PASS) * sizeof(uint32_t));
    pipe.InitBuffer(pt_buf, V05_BATCH * 2 * sizeof(int32_t));
    pipe.InitBuffer(u_buf, V05_BATCH * sizeof(float));
    pipe.InitBuffer(v_buf, V05_BATCH * sizeof(float));
    pipe.InitBuffer(lod_buf, V05_BATCH * sizeof(float));
    pipe.InitBuffer(p2c_buf, V05_BATCH * 2 * sizeof(int32_t));

    AscendC::LocalTensor<uint32_t> woff_ub = woff_buf.Get<uint32_t>();
    AscendC::LocalTensor<uint32_t> wc_ent = wc_ent_buf.Get<uint32_t>();
    AscendC::LocalTensor<float> wc_u = wc_u_buf.Get<float>();
    AscendC::LocalTensor<float> wc_v = wc_v_buf.Get<float>();
    AscendC::LocalTensor<float> wc_lod = wc_lod_buf.Get<float>();
    AscendC::LocalTensor<uint32_t> wc_cnt = wc_cnt_buf.Get<uint32_t>();
    AscendC::LocalTensor<uint32_t> wc_dst = wc_dst_buf.Get<uint32_t>();
    AscendC::LocalTensor<int32_t> pt_ub = pt_buf.Get<int32_t>();
    AscendC::LocalTensor<float> u_ub = u_buf.Get<float>();
    AscendC::LocalTensor<float> v_ub = v_buf.Get<float>();
    AscendC::LocalTensor<float> lod_ub = lod_buf.Get<float>();
    AscendC::LocalTensor<int32_t> p2c_ub = p2c_buf.Get<int32_t>();

    AscendC::GlobalTensor<int32_t> ptiles_g, p2c_g;
    AscendC::GlobalTensor<uint32_t> woff_g, entries_g;
    AscendC::GlobalTensor<float> uv_g, lod_g, csr_u_g, csr_v_g, csr_lod_g;
    ptiles_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p_tiles_gm));
    p2c_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pixel_to_csr_gm));
    woff_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(write_off_gm));
    entries_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(bin_entries_gm));
    uv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uv_gm));
    lod_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lod_gm));
    csr_u_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_u_gm));
    csr_v_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_v_gm));
    csr_lod_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_lod_gm));

    AscendC::DataCopyExtParams cp_woff{1, static_cast<uint32_t>(pass_tile_count * static_cast<int32_t>(sizeof(uint32_t))), 0, 0, 0};
    AscendC::DataCopyPad(woff_ub, woff_g[cid * tiles_stride + pass_tile_base], cp_woff,
                         AscendC::DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
    AscendC::Duplicate(wc_cnt, static_cast<uint32_t>(0), pass_tile_count);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (int32_t lt = 0; lt < pass_tile_count; ++lt) {
        wc_dst.SetValue(lt, woff_ub.GetValue(lt));
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    const int32_t pass_tile_end = pass_tile_base + pass_tile_count;
    AscendC::DataCopyExtParams cp_pt{1, 0, 0, 0, 0};
    AscendC::DataCopyExtParams cp_f{1, 0, 0, 0, 0};
    AscendC::DataCopyExtParams cp_burst{1, 32u, 0, 0, 0};

    for (int32_t p0 = p_start; p0 < p_end; p0 += V05_BATCH) {
        const int32_t cnt = (p0 + V05_BATCH <= p_end) ? V05_BATCH : (p_end - p0);
        cp_pt.blockLen = static_cast<uint32_t>(cnt * 2 * static_cast<int32_t>(sizeof(int32_t)));
        cp_f.blockLen = static_cast<uint32_t>(cnt * static_cast<int32_t>(sizeof(float)));
        AscendC::DataCopyPad(pt_ub, ptiles_g[p0 * 2], cp_pt, AscendC::DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        AscendC::DataCopyPad(u_ub, uv_g[p0], cp_f, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        AscendC::DataCopyPad(v_ub, uv_g[n + p0], cp_f, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        AscendC::DataCopyPad(lod_ub, lod_g[p0], cp_f, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        if (pass_idx > 0) {
            AscendC::DataCopyPad(p2c_ub, p2c_g[p0 * 2], cp_pt, AscendC::DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        } else {
            AscendC::Duplicate(p2c_ub, static_cast<int32_t>(-1), cnt * 2);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t k = 0; k < cnt; ++k) {
            const uint32_t px = static_cast<uint32_t>(p0 + k);
            const float uf = u_ub.GetValue(k);
            const float vf = v_ub.GetValue(k);
            const float lf = lod_ub.GetValue(k);

            for (int32_t slot = 0; slot < 2; ++slot) {
                const int32_t tid = pt_ub.GetValue(k * 2 + slot);
                if (tid >= pass_tile_base && tid < pass_tile_end) {
                    const int32_t lt = tid - pass_tile_base;
                    const uint32_t dst_idx = woff_ub.GetValue(lt);
                    woff_ub.SetValue(lt, dst_idx + 1u);
                    if (dst_idx < max_entries) {
                        p2c_ub.SetValue(k * 2 + slot, static_cast<int32_t>(dst_idx));
                        const uint32_t cidx = wc_cnt.GetValue(lt);
                        const int32_t buf_i = lt * 8 + static_cast<int32_t>(cidx);
                        wc_ent.SetValue(buf_i, (static_cast<uint32_t>(slot) << 31) | (px & 0x7FFFFFFFu));
                        wc_u.SetValue(buf_i, uf);
                        wc_v.SetValue(buf_i, vf);
                        wc_lod.SetValue(buf_i, lf);
                        if (cidx + 1u == 8u) {
                            const uint32_t base_dst = wc_dst.GetValue(lt);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::DataCopyPad(entries_g[base_dst], wc_ent[lt * 8], cp_burst);
                            AscendC::DataCopyPad(csr_u_g[base_dst], wc_u[lt * 8], cp_burst);
                            AscendC::DataCopyPad(csr_v_g[base_dst], wc_v[lt * 8], cp_burst);
                            AscendC::DataCopyPad(csr_lod_g[base_dst], wc_lod[lt * 8], cp_burst);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            wc_cnt.SetValue(lt, 0u);
                            wc_dst.SetValue(lt, base_dst + 8u);
                        } else {
                            wc_cnt.SetValue(lt, cidx + 1u);
                        }
                    }
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyPad(p2c_g[p0 * 2], p2c_ub, cp_pt);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::DataCopyExtParams cp_tail{1, 0, 0, 0, 0};
    for (int32_t lt = 0; lt < pass_tile_count; ++lt) {
        const uint32_t rem = wc_cnt.GetValue(lt);
        if (rem > 0u) {
            const uint32_t base_dst = wc_dst.GetValue(lt);
            if (base_dst < max_entries) {
                const uint32_t avail = max_entries - base_dst;
                const uint32_t nwrite = (rem < avail) ? rem : avail;
                cp_tail.blockLen = nwrite * static_cast<uint32_t>(sizeof(float));
                AscendC::DataCopyPad(entries_g[base_dst], wc_ent[lt * 8], cp_tail);
                AscendC::DataCopyPad(csr_u_g[base_dst], wc_u[lt * 8], cp_tail);
                AscendC::DataCopyPad(csr_v_g[base_dst], wc_v[lt * 8], cp_tail);
                AscendC::DataCopyPad(csr_lod_g[base_dst], wc_lod[lt * 8], cp_tail);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. General C-channel Mode A Forward Fine (writes SoA [C, max_entries])
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void trilinear_v05_fwd_fine_kernel(
    GM_ADDR swizzled_gm,
    GM_ADDR level_dims_gm,
    GM_ADDR level_swiz_offsets_gm,
    GM_ADDR level_fine_tile_base_gm,
    GM_ADDR tile_meta_gm,
    GM_ADDR task_meta_gm,
    GM_ADDR tile_off_gm,
    GM_ADDR bin_entries_gm,
    GM_ADDR csr_u_gm,
    GM_ADDR csr_v_gm,
    GM_ADDR csr_lod_gm,
    GM_ADDR slot_fwd_soa_gm,
    int32_t channels,
    int32_t tile_elems,
    int32_t levels,
    int32_t total_tasks,
    int32_t max_entries,
    int32_t storage_dtype,
    int32_t vec_len,
    int32_t boundary) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= V05_CORES || channels < 1 || total_tasks <= 0) {
        return;
    }

    const int32_t batch_len = (vec_len == 64 || vec_len == 128 || vec_len == 256) ? vec_len : V05_BATCH;
    const int32_t raw_elems = (storage_dtype == V05_STORAGE_FP32) ? 16 : tile_elems;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tile_buf, raw_buf, u_buf, v_buf, out_buf, tmp_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> off00_buf, off10_buf, off01_buf, off11_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> w00_buf, w10_buf, w01_buf, w11_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> g00_buf, g10_buf, g01_buf, g11_buf;
    pipe.InitBuffer(tile_buf, static_cast<uint32_t>(tile_elems) * sizeof(float));
    pipe.InitBuffer(raw_buf, static_cast<uint32_t>(raw_elems) * sizeof(uint16_t));
    pipe.InitBuffer(u_buf, static_cast<uint32_t>(batch_len) * sizeof(float));
    pipe.InitBuffer(v_buf, static_cast<uint32_t>(batch_len) * sizeof(float));
    pipe.InitBuffer(out_buf, static_cast<uint32_t>(batch_len) * sizeof(float));
    pipe.InitBuffer(tmp_buf, static_cast<uint32_t>(batch_len) * sizeof(float));
    pipe.InitBuffer(off00_buf, static_cast<uint32_t>(batch_len) * sizeof(uint32_t));
    pipe.InitBuffer(off10_buf, static_cast<uint32_t>(batch_len) * sizeof(uint32_t));
    pipe.InitBuffer(off01_buf, static_cast<uint32_t>(batch_len) * sizeof(uint32_t));
    pipe.InitBuffer(off11_buf, static_cast<uint32_t>(batch_len) * sizeof(uint32_t));
    pipe.InitBuffer(w00_buf, static_cast<uint32_t>(batch_len) * sizeof(float));
    pipe.InitBuffer(w10_buf, static_cast<uint32_t>(batch_len) * sizeof(float));
    pipe.InitBuffer(w01_buf, static_cast<uint32_t>(batch_len) * sizeof(float));
    pipe.InitBuffer(w11_buf, static_cast<uint32_t>(batch_len) * sizeof(float));
    pipe.InitBuffer(g00_buf, static_cast<uint32_t>(batch_len) * sizeof(float));
    pipe.InitBuffer(g10_buf, static_cast<uint32_t>(batch_len) * sizeof(float));
    pipe.InitBuffer(g01_buf, static_cast<uint32_t>(batch_len) * sizeof(float));
    pipe.InitBuffer(g11_buf, static_cast<uint32_t>(batch_len) * sizeof(float));

    AscendC::LocalTensor<float> tile_ub = tile_buf.Get<float>();
    AscendC::LocalTensor<bfloat16_t> raw_bf16_ub = raw_buf.Get<bfloat16_t>();
    AscendC::LocalTensor<half> raw_fp16_ub = raw_buf.Get<half>();
    AscendC::LocalTensor<float> u_ub = u_buf.Get<float>();
    AscendC::LocalTensor<float> v_ub = v_buf.Get<float>();
    AscendC::LocalTensor<float> out_ub = out_buf.Get<float>();
    AscendC::LocalTensor<float> tmp_ub = tmp_buf.Get<float>();
    AscendC::LocalTensor<uint32_t> off00_ub = off00_buf.Get<uint32_t>();
    AscendC::LocalTensor<uint32_t> off10_ub = off10_buf.Get<uint32_t>();
    AscendC::LocalTensor<uint32_t> off01_ub = off01_buf.Get<uint32_t>();
    AscendC::LocalTensor<uint32_t> off11_ub = off11_buf.Get<uint32_t>();
    AscendC::LocalTensor<float> w00_ub = w00_buf.Get<float>();
    AscendC::LocalTensor<float> w10_ub = w10_buf.Get<float>();
    AscendC::LocalTensor<float> w01_ub = w01_buf.Get<float>();
    AscendC::LocalTensor<float> w11_ub = w11_buf.Get<float>();
    AscendC::LocalTensor<float> g00_ub = g00_buf.Get<float>();
    AscendC::LocalTensor<float> g10_ub = g10_buf.Get<float>();
    AscendC::LocalTensor<float> g01_ub = g01_buf.Get<float>();
    AscendC::LocalTensor<float> g11_ub = g11_buf.Get<float>();

    AscendC::GlobalTensor<float> swiz_g, csr_u_g, csr_v_g, slot_g;
    AscendC::GlobalTensor<bfloat16_t> swiz_bf16_g;
    AscendC::GlobalTensor<half> swiz_fp16_g;
    AscendC::GlobalTensor<int32_t> dims_g, fbase_g, tmeta_g, task_g;
    AscendC::GlobalTensor<uint32_t> toff_g;
    swiz_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(swizzled_gm));
    swiz_bf16_g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(swizzled_gm));
    swiz_fp16_g.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(swizzled_gm));
    csr_u_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_u_gm));
    csr_v_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_v_gm));
    slot_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(slot_fwd_soa_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    fbase_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_fine_tile_base_gm));
    tmeta_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tile_meta_gm));
    task_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(task_meta_gm));
    toff_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tile_off_gm));

    const int32_t blocks = static_cast<int32_t>(AscendC::GetBlockNum());
    AscendC::DataCopyExtParams cp_tile{1, static_cast<uint32_t>(tile_elems * static_cast<int32_t>(sizeof(float))), 0, 0, 0};
    AscendC::DataCopyExtParams cp_tile16{1, static_cast<uint32_t>(tile_elems * static_cast<int32_t>(sizeof(uint16_t))), 0, 0, 0};
    AscendC::DataCopyExtParams cp_b{1, 0, 0, 0, 0};

    for (int32_t tk = cid; tk < total_tasks; tk += blocks) {
        const int32_t tid = task_g.GetValue(tk * V05_TASK_META_STRIDE + 0);
        const int32_t split_idx = task_g.GetValue(tk * V05_TASK_META_STRIDE + 1);
        const int32_t split_cnt = task_g.GetValue(tk * V05_TASK_META_STRIDE + 2);

        const uint32_t t_beg_u = toff_g.GetValue(tid);
        const uint32_t t_end_u = toff_g.GetValue(tid + 1);
        if (t_end_u <= t_beg_u) continue;

        const int32_t t_len = static_cast<int32_t>(t_end_u - t_beg_u);
        const int32_t s_beg = static_cast<int32_t>(t_beg_u) + (t_len * split_idx) / split_cnt;
        const int32_t s_end = static_cast<int32_t>(t_beg_u) + (t_len * (split_idx + 1)) / split_cnt;
        if (s_end <= s_beg) continue;

        const int32_t mbase = tid * V05_TILE_META_STRIDE;
        const int32_t lv = tmeta_g.GetValue(mbase + 0);
        const int32_t tx = tmeta_g.GetValue(mbase + 1);
        const int32_t ty = tmeta_g.GetValue(mbase + 2);
        const int32_t lh = dims_g.GetValue(lv * 2 + 0);
        const int32_t lw = dims_g.GetValue(lv * 2 + 1);
        const int32_t x_base = tx * V05_TILE_INTERIOR;
        const int32_t y_base = ty * V05_TILE_INTERIOR;

        if (storage_dtype == V05_STORAGE_BF16) {
            AscendC::DataCopyPad(raw_bf16_ub, swiz_bf16_g[tid * tile_elems], cp_tile16,
                                 AscendC::DataCopyPadExtParams<bfloat16_t>{false, 0, 0, static_cast<bfloat16_t>(0)});
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(tile_ub, raw_bf16_ub, AscendC::RoundMode::CAST_NONE, tile_elems);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (storage_dtype == V05_STORAGE_FP16) {
            AscendC::DataCopyPad(raw_fp16_ub, swiz_fp16_g[tid * tile_elems], cp_tile16,
                                 AscendC::DataCopyPadExtParams<half>{false, 0, 0, static_cast<half>(0)});
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(tile_ub, raw_fp16_ub, AscendC::RoundMode::CAST_NONE, tile_elems);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            AscendC::DataCopyPad(tile_ub, swiz_g[tid * tile_elems], cp_tile,
                                 AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        for (int32_t b0 = s_beg; b0 < s_end; b0 += batch_len) {
            const int32_t cnt = (b0 + batch_len <= s_end) ? batch_len : (s_end - b0);
            const int32_t cnt_align = ((cnt + 63) / 64) * 64;
            cp_b.blockLen = static_cast<uint32_t>(cnt * static_cast<int32_t>(sizeof(float)));
            AscendC::DataCopyPad(u_ub, csr_u_g[b0], cp_b, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            AscendC::DataCopyPad(v_ub, csr_v_g[b0], cp_b, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            AscendC::PipeBarrier<PIPE_ALL>();

            for (int32_t k = 0; k < cnt; ++k) {
                const float sx = u_ub.GetValue(k) * static_cast<float>(lw) - 0.5f;
                const float sy = v_ub.GetValue(k) * static_cast<float>(lh) - 0.5f;
                const int32_t ix = v05_base(u_ub.GetValue(k), lw, sx);
                const int32_t iy = v05_base(v_ub.GetValue(k), lh, sy);
                const float fx = v05_fraction(u_ub.GetValue(k), lw, ix, sx);
                const float fy = v05_fraction(v_ub.GetValue(k), lh, iy, sy);
                const float left_x = v05_complement(u_ub.GetValue(k), lw, ix, sx, fx);
                const float left_y = v05_complement(v_ub.GetValue(k), lh, iy, sy, fy);
                const int32_t mx0 = v05_map_idx(ix, lw, boundary);
                const int32_t my0 = v05_map_idx(iy, lh, boundary);
                const int32_t dx = (boundary != 0 && mx0 == v05_map_idx(ix + 1, lw, boundary)) ? 0 : 1;
                const int32_t dy = (boundary != 0 && my0 == v05_map_idx(iy + 1, lh, boundary)) ? 0 : V05_TILE_HALO;
                int32_t lx = mx0 - x_base;
                int32_t ly = my0 - y_base;
                if (lx < 0) lx = 0; else if (lx >= V05_TILE_INTERIOR) lx = V05_TILE_INTERIOR - 1;
                if (ly < 0) ly = 0; else if (ly >= V05_TILE_INTERIOR) ly = V05_TILE_INTERIOR - 1;
                const int32_t i00 = ly * V05_TILE_HALO + lx;
                off00_ub.SetValue(k, static_cast<uint32_t>(i00 * 4));
                off10_ub.SetValue(k, static_cast<uint32_t>((i00 + dx) * 4));
                off01_ub.SetValue(k, static_cast<uint32_t>((i00 + dy) * 4));
                off11_ub.SetValue(k, static_cast<uint32_t>((i00 + dy + dx) * 4));
                w00_ub.SetValue(k, left_x * left_y);
                w10_ub.SetValue(k, fx * left_y);
                w01_ub.SetValue(k, left_x * fy);
                w11_ub.SetValue(k, fx * fy);
            }
            for (int32_t k = cnt; k < cnt_align; ++k) {
                off00_ub.SetValue(k, 0u);
                off10_ub.SetValue(k, 0u);
                off01_ub.SetValue(k, 0u);
                off11_ub.SetValue(k, 0u);
                w00_ub.SetValue(k, 0.0f);
                w10_ub.SetValue(k, 0.0f);
                w01_ub.SetValue(k, 0.0f);
                w11_ub.SetValue(k, 0.0f);
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            for (int32_t c = 0; c < channels; ++c) {
                const int32_t c_off = c * V05_TILE_CHAN_STRIDE;
                AscendC::Gather(g00_ub, tile_ub[c_off], off00_ub, 0u, static_cast<uint32_t>(cnt_align));
                AscendC::Gather(g10_ub, tile_ub[c_off], off10_ub, 0u, static_cast<uint32_t>(cnt_align));
                AscendC::Gather(g01_ub, tile_ub[c_off], off01_ub, 0u, static_cast<uint32_t>(cnt_align));
                AscendC::Gather(g11_ub, tile_ub[c_off], off11_ub, 0u, static_cast<uint32_t>(cnt_align));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(out_ub, g00_ub, w00_ub, cnt_align);
                AscendC::Mul(tmp_ub, g10_ub, w10_ub, cnt_align);
                AscendC::Add(out_ub, out_ub, tmp_ub, cnt_align);
                AscendC::Mul(tmp_ub, g01_ub, w01_ub, cnt_align);
                AscendC::Add(out_ub, out_ub, tmp_ub, cnt_align);
                AscendC::Mul(tmp_ub, g11_ub, w11_ub, cnt_align);
                AscendC::Add(out_ub, out_ub, tmp_ub, cnt_align);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopyPad(slot_g[static_cast<int64_t>(c) * max_entries + b0], out_ub, cp_b);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. General C-channel Mode B + Final Combine Forward
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void trilinear_v05_fwd_coarse_combine_kernel(
    GM_ADDR coarse_buf_gm,
    GM_ADDR level_dims_gm,
    GM_ADDR level_coarse_offsets_gm,
    GM_ADDR uv_gm,
    GM_ADDR lod_gm,
    GM_ADDR tri_id_gm,
    GM_ADDR pixel_to_csr_gm,
    GM_ADDR slot_fwd_soa_gm,
    GM_ADDR out_gm,
    int32_t channels,
    int32_t levels,
    int32_t coarse_start_level,
    int32_t coarse_elements,
    int32_t n,
    int32_t max_entries,
    int32_t boundary) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= V05_CORES || channels < 1 || n <= 0) {
        return;
    }

    const int32_t p_per_core = v05_p_per_core_aligned(n);
    const int32_t p_start = cid * p_per_core;
    const int32_t p_end = (p_start + p_per_core <= n) ? (p_start + p_per_core) : n;
    if (p_start >= p_end) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> coarse_ub_buf, u_buf, v_buf, lod_buf, tid_buf, p2c_buf, out_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> l0_buf, l1_buf, t_buf;
    const int32_t safe_c = (coarse_elements > 0) ? coarse_elements : 8;
    pipe.InitBuffer(coarse_ub_buf, static_cast<uint32_t>(safe_c) * sizeof(float));
    pipe.InitBuffer(u_buf, V05_BATCH * sizeof(float));
    pipe.InitBuffer(v_buf, V05_BATCH * sizeof(float));
    pipe.InitBuffer(lod_buf, V05_BATCH * sizeof(float));
    pipe.InitBuffer(tid_buf, V05_BATCH * sizeof(float));
    pipe.InitBuffer(p2c_buf, V05_BATCH * 2 * sizeof(int32_t));
    pipe.InitBuffer(out_buf, V05_BATCH * sizeof(float));
    pipe.InitBuffer(l0_buf, V05_BATCH * sizeof(int32_t));
    pipe.InitBuffer(l1_buf, V05_BATCH * sizeof(int32_t));
    pipe.InitBuffer(t_buf, V05_BATCH * sizeof(float));

    AscendC::LocalTensor<float> coarse_ub = coarse_ub_buf.Get<float>();
    AscendC::LocalTensor<float> u_ub = u_buf.Get<float>();
    AscendC::LocalTensor<float> v_ub = v_buf.Get<float>();
    AscendC::LocalTensor<float> lod_ub = lod_buf.Get<float>();
    AscendC::LocalTensor<float> tid_ub = tid_buf.Get<float>();
    AscendC::LocalTensor<int32_t> p2c_ub = p2c_buf.Get<int32_t>();
    AscendC::LocalTensor<float> out_ub = out_buf.Get<float>();
    AscendC::LocalTensor<int32_t> l0_ub = l0_buf.Get<int32_t>();
    AscendC::LocalTensor<int32_t> l1_ub = l1_buf.Get<int32_t>();
    AscendC::LocalTensor<float> t_ub = t_buf.Get<float>();

    AscendC::GlobalTensor<float> coarse_g, uv_g, lod_g, tid_g, slot_g, out_g;
    AscendC::GlobalTensor<int32_t> dims_g, coff_g, p2c_g;
    coarse_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(coarse_buf_gm));
    uv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uv_gm));
    lod_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lod_gm));
    tid_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tri_id_gm));
    slot_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(slot_fwd_soa_gm));
    out_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    coff_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_coarse_offsets_gm));
    p2c_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pixel_to_csr_gm));

    if (coarse_elements > 0) {
        AscendC::DataCopyExtParams cp_c{1, static_cast<uint32_t>(coarse_elements * static_cast<int32_t>(sizeof(float))), 0, 0, 0};
        AscendC::DataCopyPad(coarse_ub, coarse_g, cp_c, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    const float max_lod = static_cast<float>(levels - 1);
    AscendC::DataCopyExtParams cp_f{1, 0, 0, 0, 0};
    AscendC::DataCopyExtParams cp_p{1, 0, 0, 0, 0};

    for (int32_t p0 = p_start; p0 < p_end; p0 += V05_BATCH) {
        const int32_t cnt = (p0 + V05_BATCH <= p_end) ? V05_BATCH : (p_end - p0);
        cp_f.blockLen = static_cast<uint32_t>(cnt * static_cast<int32_t>(sizeof(float)));
        cp_p.blockLen = static_cast<uint32_t>(cnt * 2 * static_cast<int32_t>(sizeof(int32_t)));
        AscendC::DataCopyPad(u_ub, uv_g[p0], cp_f, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        AscendC::DataCopyPad(v_ub, uv_g[n + p0], cp_f, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        AscendC::DataCopyPad(lod_ub, lod_g[p0], cp_f, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        AscendC::DataCopyPad(tid_ub, tid_g[p0], cp_f, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        AscendC::DataCopyPad(p2c_ub, p2c_g[p0 * 2], cp_p, AscendC::DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        AscendC::PipeBarrier<PIPE_ALL>();

        const bool use_lod_cache = (channels > 4);
        if (use_lod_cache) {
            bool any_active = false;
            for (int32_t k = 0; k < cnt; ++k) {
                if (tid_ub.GetValue(k) > 0.5f) {
                    any_active = true;
                    float lf = lod_ub.GetValue(k);
                    if (lf < 0.0f) lf = 0.0f;
                    if (lf > max_lod) lf = max_lod;
                    const int32_t l0 = v05_floor_f32(lf);
                    const int32_t l1 = (l0 + 1 < levels) ? (l0 + 1) : l0;
                    const float t = lf - static_cast<float>(l0);
                    l0_ub.SetValue(k, l0);
                    l1_ub.SetValue(k, l1);
                    t_ub.SetValue(k, t);
                } else {
                    l0_ub.SetValue(k, -1);
                }
            }
            if (!any_active) {
                AscendC::Duplicate(out_ub, 0.0f, V05_BATCH);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (int32_t c = 0; c < channels; ++c) {
                    AscendC::DataCopyPad(out_g[static_cast<int64_t>(c) * n + p0], out_ub, cp_f);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                continue;
            }
        }

        for (int32_t c = 0; c < channels; ++c) {
            for (int32_t k = 0; k < cnt; ++k) {
                float val = 0.0f;
                int32_t l0 = -1;
                int32_t l1 = 0;
                float t = 0.0f;
                if (use_lod_cache) {
                    l0 = l0_ub.GetValue(k);
                    if (l0 >= 0) {
                        l1 = l1_ub.GetValue(k);
                        t = t_ub.GetValue(k);
                    }
                } else if (tid_ub.GetValue(k) > 0.5f) {
                    float lf = lod_ub.GetValue(k);
                    if (lf < 0.0f) lf = 0.0f;
                    if (lf > max_lod) lf = max_lod;
                    l0 = v05_floor_f32(lf);
                    l1 = (l0 + 1 < levels) ? (l0 + 1) : l0;
                    t = lf - static_cast<float>(l0);
                }
                if (l0 >= 0) {
                    const float u = u_ub.GetValue(k);
                    const float v = v_ub.GetValue(k);

                    float s0 = 0.0f;
                    float s1 = 0.0f;
                    for (int32_t slot = 0; slot < 2; ++slot) {
                        if (slot == 1 && l1 == l0) {
                            s1 = s0;
                            continue;
                        }
                        const int32_t lv = (slot == 0) ? l0 : l1;
                        float s_val = 0.0f;
                        if (lv < coarse_start_level) {
                            const int32_t csr_i = p2c_ub.GetValue(k * 2 + slot);
                            s_val = (csr_i >= 0) ? slot_g.GetValue(static_cast<int64_t>(c) * max_entries + csr_i) : 0.0f;
                        } else {
                            const int32_t lh = dims_g.GetValue(lv * 2 + 0);
                            const int32_t lw = dims_g.GetValue(lv * 2 + 1);
                            const int32_t c_off = coff_g.GetValue(lv) + c * lh * lw;
                            const float sx = u * static_cast<float>(lw) - 0.5f;
                            const float sy = v * static_cast<float>(lh) - 0.5f;
                            const int32_t ix0 = v05_base(u, lw, sx);
                            const int32_t iy0 = v05_base(v, lh, sy);
                            const float fx = v05_fraction(u, lw, ix0, sx);
                            const float fy = v05_fraction(v, lh, iy0, sy);
                            const float left_x = v05_complement(u, lw, ix0, sx, fx);
                            const float left_y = v05_complement(v, lh, iy0, sy, fy);
                            const int32_t x0 = v05_map_idx(ix0, lw, boundary);
                            const int32_t x1 = v05_map_idx(ix0 + 1, lw, boundary);
                            const int32_t y0 = v05_map_idx(iy0, lh, boundary);
                            const int32_t y1 = v05_map_idx(iy0 + 1, lh, boundary);
                            const float v00 = coarse_ub.GetValue(c_off + y0 * lw + x0);
                            const float v10 = coarse_ub.GetValue(c_off + y0 * lw + x1);
                            const float v01 = coarse_ub.GetValue(c_off + y1 * lw + x0);
                            const float v11 = coarse_ub.GetValue(c_off + y1 * lw + x1);
                            s_val = (v00 * left_x + v10 * fx) * left_y + (v01 * left_x + v11 * fx) * fy;
                        }
                        if (slot == 0) s0 = s_val;
                        else s1 = s_val;
                    }
                    val = s0 + t * (s1 - s0);
                }
                out_ub.SetValue(k, val);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(out_g[static_cast<int64_t>(c) * n + p0], out_ub, cp_f);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Host orchestrator for v0.5.0 Multi-Pass Postman + Pack + Forward
// ---------------------------------------------------------------------------
extern "C" void trilinear_v05_forward_do(
    void* stream,
    uint32_t blockDim,
    uint8_t* pyramid_gm,
    uint8_t* swizzled_gm,
    uint8_t* coarse_buf_gm,
    uint8_t* level_dims_gm,
    uint8_t* level_planar_offsets_gm,
    uint8_t* level_coarse_offsets_gm,
    uint8_t* level_ntx_gm,
    uint8_t* level_fine_tile_base_gm,
    uint8_t* tile_meta_gm,
    uint8_t* task_meta_gm,
    uint8_t* uv_gm,
    uint8_t* lod_gm,
    uint8_t* tri_id_gm,
    uint8_t* p_tiles_gm,
    uint8_t* counts_gm,
    uint8_t* write_off_gm,
    uint8_t* tile_off_gm,
    uint8_t* prefix_meta_gm,
    uint8_t* bin_entries_gm,
    uint8_t* csr_u_gm,
    uint8_t* csr_v_gm,
    uint8_t* csr_lod_gm,
    uint8_t* pixel_to_csr_gm,
    uint8_t* slot_fwd_soa_gm,
    uint8_t* out_gm,
    int32_t channels,
    int32_t tile_elems,
    int32_t levels,
    int32_t coarse_start_level,
    int32_t coarse_elements,
    int32_t total_fine_tiles,
    int32_t total_tasks,
    int32_t tiles_stride,
    int32_t n,
    int32_t max_entries,
    int32_t boundary,
    int32_t run_postman,
    int32_t storage_dtype,
    int32_t fwd_vec_len) {
    if (total_fine_tiles > 0) {
        pack_swizzled_fine_levels_v05_kernel<<<blockDim, nullptr, stream>>>(
            pyramid_gm, level_dims_gm, level_planar_offsets_gm, tile_meta_gm, swizzled_gm,
            channels, tile_elems, levels, total_fine_tiles, boundary, storage_dtype);
    }
    if (coarse_start_level < levels && coarse_elements > 0) {
        pack_coarse_levels_v05_kernel<<<1, nullptr, stream>>>(
            pyramid_gm, level_dims_gm, level_planar_offsets_gm, level_coarse_offsets_gm,
            coarse_buf_gm, channels, levels, coarse_start_level);
    }
    if (run_postman != 0 && total_fine_tiles > 0) {
        const int32_t num_bin_passes =
            (total_fine_tiles + V05_MAX_TILES_PER_BIN_PASS - 1) / V05_MAX_TILES_PER_BIN_PASS;
        for (int32_t bp = 0; bp < num_bin_passes; ++bp) {
            const int32_t p_base = bp * V05_MAX_TILES_PER_BIN_PASS;
            const int32_t p_cnt = (p_base + V05_MAX_TILES_PER_BIN_PASS <= total_fine_tiles)
                                      ? V05_MAX_TILES_PER_BIN_PASS
                                      : (total_fine_tiles - p_base);
            trilinear_v05_postman_count_kernel<<<blockDim, nullptr, stream>>>(
                level_dims_gm, level_ntx_gm, level_fine_tile_base_gm, uv_gm, lod_gm, tri_id_gm,
                p_tiles_gm, counts_gm, levels, coarse_start_level, n, tiles_stride,
                p_base, p_cnt, (bp == 0) ? 1 : 0, boundary);
        }
        launch_bin_prefix_sum(stream, counts_gm, write_off_gm, tile_off_gm, prefix_meta_gm,
                              total_fine_tiles, tiles_stride, static_cast<uint32_t>(max_entries));
        const int32_t num_sc_passes =
            (total_fine_tiles + V05_MAX_TILES_PER_SCATTER_PASS - 1) / V05_MAX_TILES_PER_SCATTER_PASS;
        for (int32_t sp = 0; sp < num_sc_passes; ++sp) {
            const int32_t s_base = sp * V05_MAX_TILES_PER_SCATTER_PASS;
            const int32_t s_cnt = (s_base + V05_MAX_TILES_PER_SCATTER_PASS <= total_fine_tiles)
                                      ? V05_MAX_TILES_PER_SCATTER_PASS
                                      : (total_fine_tiles - s_base);
            trilinear_v05_postman_scatter_kernel<<<blockDim, nullptr, stream>>>(
                p_tiles_gm, write_off_gm, uv_gm, lod_gm, bin_entries_gm,
                csr_u_gm, csr_v_gm, csr_lod_gm, pixel_to_csr_gm,
                n, tiles_stride, s_base, s_cnt, sp, static_cast<uint32_t>(max_entries));
        }
    }
    if (total_tasks > 0) {
        trilinear_v05_fwd_fine_kernel<<<blockDim, nullptr, stream>>>(
            swizzled_gm, level_dims_gm, level_planar_offsets_gm, level_fine_tile_base_gm,
            tile_meta_gm, task_meta_gm, tile_off_gm, bin_entries_gm,
            csr_u_gm, csr_v_gm, csr_lod_gm, slot_fwd_soa_gm,
            channels, tile_elems, levels, total_tasks, max_entries, storage_dtype, fwd_vec_len, boundary);
    }
    trilinear_v05_fwd_coarse_combine_kernel<<<blockDim, nullptr, stream>>>(
        coarse_buf_gm, level_dims_gm, level_coarse_offsets_gm, uv_gm, lod_gm, tri_id_gm,
        pixel_to_csr_gm, slot_fwd_soa_gm, out_gm, channels, levels, coarse_start_level,
        coarse_elements, n, max_entries, boundary);
}
