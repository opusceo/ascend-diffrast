// Ascend C kernels for ascend-diffrast v0.4.0 Wave 4 Pillar 1 (Shared Postman +
// 4-stream CSR Payload Packing) and Pillar 2 (Tile-Swizzled 33x33 + Coarse Packing).
//
// Kernels:
//   1. pack_swizzled_fine_levels_kernel: [3, H_l, W_l] -> [tile_id, 3, 33, 33] (13.0 KiB/tile, 512B aligned)
//   2. pack_coarse_levels_kernel: planar coarse levels [coarse_start_level..L-1] -> contiguous 32B-aligned buffer
//   3. trilinear_postman_count_kernel: 32-core per-tile histogram + compact p_tiles[N, 2]
//   4. trilinear_postman_scatter_kernel: 4-stream 32B WC burst scatter into
//      (bin_entries, csr_u, csr_v, csr_lod) + pixel_to_csr[N, 2]
//   5. gather_go_to_csr_kernel: optional parallel pre-gather of grad_out into csr_go[used_entries, 4]
//
// All GM writes use MTE3 DataCopy/DataCopyPad (zero GlobalTensor::SetValue, zero GM atomics).
#include "kernel_operator.h"

constexpr int32_t V04_CORES = 32;
constexpr int32_t V04_BATCH = 256;
constexpr int32_t V04_MAX_LEVELS = 32;
constexpr int32_t V04_TILE_INTERIOR = 32;
constexpr int32_t V04_TILE_HALO = 33;
constexpr int32_t V04_TILE_CHAN_STRIDE = 1096;  // align_up(33 * 33, 8) -> 32B aligned
constexpr int32_t V04_TILE_TOTAL_ELEMS = 3328;  // align_up(3 * 1096, 128) -> 512B aligned (13.0 KiB)
constexpr int32_t V04_TILE_META_STRIDE = 10;
constexpr int32_t V04_MAX_TILES_PER_PASS = 1024;

__aicore__ inline int32_t v04_floor_f32(float x) {
    int32_t i = static_cast<int32_t>(x);
    if (static_cast<float>(i) > x) {
        --i;
    }
    return i;
}

__aicore__ inline int32_t v04_map_idx(int32_t i, int32_t n, int32_t boundary) {
    if (boundary == 0) {
        const int32_t r = i % n;
        return (r < 0) ? (r + n) : r;
    }
    return (i < 0) ? 0 : (i >= n ? (n - 1) : i);
}

__aicore__ inline int32_t v04_p_per_core_aligned(int32_t n) {
    const int32_t blocks = static_cast<int32_t>(AscendC::GetBlockNum());
    const int32_t raw = (n + blocks - 1) / blocks;
    return ((raw + 3) / 4) * 4;
}

// ---------------------------------------------------------------------------
// 1. Pack planar fine levels into [total_fine_tiles, 3, 33, 33] (13.0 KiB/tile)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void pack_swizzled_fine_levels_kernel(
    GM_ADDR pyramid_gm,
    GM_ADDR level_dims_gm,
    GM_ADDR level_planar_offsets_gm,
    GM_ADDR tile_meta_gm,
    GM_ADDR swizzled_gm,
    int32_t levels,
    int32_t total_fine_tiles,
    int32_t boundary) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= V04_CORES || levels <= 0 || levels > V04_MAX_LEVELS || total_fine_tiles <= 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tile_buf, row_buf;
    pipe.InitBuffer(tile_buf, V04_TILE_TOTAL_ELEMS * sizeof(float));
    pipe.InitBuffer(row_buf, 40 * sizeof(float));
    AscendC::LocalTensor<float> tile_ub = tile_buf.Get<float>();
    AscendC::LocalTensor<float> row_ub = row_buf.Get<float>();

    AscendC::GlobalTensor<float> pyr_g, swz_g;
    AscendC::GlobalTensor<int32_t> dims_g, off_g, tmeta_g;
    pyr_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pyramid_gm));
    swz_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(swizzled_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    off_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_planar_offsets_gm));
    tmeta_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tile_meta_gm));

    int32_t l_h[V04_MAX_LEVELS];
    int32_t l_w[V04_MAX_LEVELS];
    int32_t l_off[V04_MAX_LEVELS];
    for (int32_t l = 0; l < levels; ++l) {
        l_h[l] = dims_g.GetValue(l * 2);
        l_w[l] = dims_g.GetValue(l * 2 + 1);
        l_off[l] = off_g.GetValue(l);
    }

    const AscendC::DataCopyPadExtParams<float> pad_f32{false, 0, 0, 0.0f};
    AscendC::DataCopyExtParams row_params{1, 0, 0, 0, 0};

    for (int32_t tid = cid; tid < total_fine_tiles; tid += static_cast<int32_t>(AscendC::GetBlockNum())) {
        const int32_t level = tmeta_g.GetValue(tid * V04_TILE_META_STRIDE + 0);
        const int32_t tx = tmeta_g.GetValue(tid * V04_TILE_META_STRIDE + 1);
        const int32_t ty = tmeta_g.GetValue(tid * V04_TILE_META_STRIDE + 2);
        const int32_t tw = tmeta_g.GetValue(tid * V04_TILE_META_STRIDE + 3);
        const int32_t th = tmeta_g.GetValue(tid * V04_TILE_META_STRIDE + 4);

        const int32_t H = l_h[level];
        const int32_t W = l_w[level];
        const int32_t plane = H * W;
        const int32_t base = l_off[level];
        const int32_t x_start = tx * V04_TILE_INTERIOR;
        const int32_t y_start = ty * V04_TILE_INTERIOR;

        AscendC::Duplicate<float>(tile_ub, 0.0f, V04_TILE_TOTAL_ELEMS);
        AscendC::PipeBarrier<PIPE_ALL>();

        row_params.blockLen = static_cast<uint32_t>(tw * static_cast<int32_t>(sizeof(float)));
        const int32_t halo_gx = v04_map_idx(x_start + tw, W, boundary);

        for (int32_t c = 0; c < 3; ++c) {
            const int32_t src_c = base + c * plane;
            const int32_t dst_c = c * V04_TILE_CHAN_STRIDE;
            for (int32_t ly = 0; ly <= th; ++ly) {
                const int32_t gy = v04_map_idx(y_start + ly, H, boundary);
                AscendC::DataCopyPad(row_ub, pyr_g[src_c + gy * W + x_start], row_params, pad_f32);
                AscendC::PipeBarrier<PIPE_ALL>();
                const int32_t dst_row = dst_c + ly * V04_TILE_HALO;
                for (int32_t lx = 0; lx < tw; ++lx) {
                    tile_ub.SetValue(dst_row + lx, row_ub.GetValue(lx));
                }
                tile_ub.SetValue(dst_row + tw, pyr_g.GetValue(src_c + gy * W + halo_gx));
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }

        AscendC::DataCopy(swz_g[tid * V04_TILE_TOTAL_ELEMS], tile_ub, V04_TILE_TOTAL_ELEMS);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// ---------------------------------------------------------------------------
// 2. Pack Mode B coarse levels [coarse_start_level..L-1] into <= 80 KB buffer
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void pack_coarse_levels_kernel(
    GM_ADDR pyramid_gm,
    GM_ADDR level_dims_gm,
    GM_ADDR level_planar_offsets_gm,
    GM_ADDR level_coarse_offsets_gm,
    GM_ADDR coarse_buf_gm,
    int32_t levels,
    int32_t coarse_start_level) {
    if (AscendC::GetBlockIdx() != 0 || coarse_start_level >= levels) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> chunk_buf;
    pipe.InitBuffer(chunk_buf, V04_BATCH * sizeof(float));
    AscendC::LocalTensor<float> chunk_ub = chunk_buf.Get<float>();

    AscendC::GlobalTensor<float> pyr_g, coarse_g;
    AscendC::GlobalTensor<int32_t> dims_g, poff_g, coff_g;
    pyr_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pyramid_gm));
    coarse_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(coarse_buf_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    poff_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_planar_offsets_gm));
    coff_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_coarse_offsets_gm));

    const AscendC::DataCopyPadExtParams<float> pad_f32{false, 0, 0, 0.0f};
    AscendC::DataCopyExtParams copy_params{1, 0, 0, 0, 0};

    for (int32_t l = coarse_start_level; l < levels; ++l) {
        const int32_t elems = 3 * dims_g.GetValue(l * 2) * dims_g.GetValue(l * 2 + 1);
        const int32_t p_off = poff_g.GetValue(l);
        const int32_t c_off = coff_g.GetValue(l);
        for (int32_t i = 0; i < elems; i += V04_BATCH) {
            const int32_t cnt = (i + V04_BATCH <= elems) ? V04_BATCH : (elems - i);
            copy_params.blockLen = static_cast<uint32_t>(cnt * static_cast<int32_t>(sizeof(float)));
            AscendC::DataCopyPad(chunk_ub, pyr_g[p_off + i], copy_params, pad_f32);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(coarse_g[c_off + i], chunk_ub, copy_params);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Shared Postman Pass 1: 32-core anchor tile histogram + p_tiles[N, 2]
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void trilinear_postman_count_kernel(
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
    int32_t boundary) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= V04_CORES || levels <= 0 || levels > V04_MAX_LEVELS || tiles_stride <= 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cnt_buf, pt_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tid_buf, u_buf, v_buf, lod_buf;
    pipe.InitBuffer(cnt_buf, tiles_stride * sizeof(uint32_t));
    pipe.InitBuffer(pt_buf, V04_BATCH * 2 * sizeof(int32_t));
    pipe.InitBuffer(tid_buf, V04_BATCH * sizeof(int32_t));
    pipe.InitBuffer(u_buf, V04_BATCH * sizeof(float));
    pipe.InitBuffer(v_buf, V04_BATCH * sizeof(float));
    pipe.InitBuffer(lod_buf, V04_BATCH * sizeof(float));

    AscendC::LocalTensor<uint32_t> local_cnt = cnt_buf.Get<uint32_t>();
    AscendC::LocalTensor<int32_t> pt_ub = pt_buf.Get<int32_t>();
    AscendC::LocalTensor<int32_t> tid_ub = tid_buf.Get<int32_t>();
    AscendC::LocalTensor<float> u_ub = u_buf.Get<float>();
    AscendC::LocalTensor<float> v_ub = v_buf.Get<float>();
    AscendC::LocalTensor<float> lod_ub = lod_buf.Get<float>();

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
    tbase_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_fine_tile_base_gm));
    pt_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p_tiles_gm));
    cnt_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(counts_gm));

    int32_t l_h[V04_MAX_LEVELS];
    int32_t l_w[V04_MAX_LEVELS];
    int32_t l_ntx[V04_MAX_LEVELS];
    int32_t l_tbase[V04_MAX_LEVELS];
    for (int32_t l = 0; l < levels; ++l) {
        l_h[l] = dims_g.GetValue(l * 2);
        l_w[l] = dims_g.GetValue(l * 2 + 1);
        l_ntx[l] = ntx_g.GetValue(l);
        l_tbase[l] = tbase_g.GetValue(l);
    }

    const int32_t p_per_core = v04_p_per_core_aligned(n);
    const int32_t p_start = cid * p_per_core;
    const int32_t p_end = (p_start + p_per_core < n) ? (p_start + p_per_core) : n;
    const float last_level = static_cast<float>(levels - 1);

    AscendC::DataCopyExtParams in_params{1, 0, 0, 0, 0};
    AscendC::DataCopyExtParams pt_params{1, 0, 0, 0, 0};
    const AscendC::DataCopyPadExtParams<int32_t> pad_i32{false, 0, 0, 0};
    const AscendC::DataCopyPadExtParams<float> pad_f32{false, 0, 0, 0.0f};

    for (int32_t pb = p_start; pb < p_end; pb += V04_BATCH) {
        const int32_t batch_n = (pb + V04_BATCH <= p_end) ? V04_BATCH : (p_end - pb);
        in_params.blockLen = static_cast<uint32_t>(batch_n * static_cast<int32_t>(sizeof(float)));
        AscendC::DataCopyPad(tid_ub, tid_g[pb], in_params, pad_i32);
        AscendC::DataCopyPad(u_ub, uv_g[pb], in_params, pad_f32);
        AscendC::DataCopyPad(v_ub, uv_g[n + pb], in_params, pad_f32);
        AscendC::DataCopyPad(lod_ub, lod_g[pb], in_params, pad_f32);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t k = 0; k < batch_n; ++k) {
            int32_t t0 = -1;
            int32_t t1 = -1;
            if (tid_ub.GetValue(k) > 0) {
                const float u = u_ub.GetValue(k);
                const float v = v_ub.GetValue(k);
                const float lod = lod_ub.GetValue(k);
                const float eff = (lod < 0.0f) ? 0.0f : ((lod > last_level) ? last_level : lod);
                int32_t l0 = v04_floor_f32(eff);
                if (l0 < 0) l0 = 0;
                if (l0 > levels - 1) l0 = levels - 1;
                const int32_t l1 = (l0 + 1 < levels) ? (l0 + 1) : (levels - 1);
                const float t = eff - static_cast<float>(l0);
                const bool active = (lod >= 0.0f) && (lod < last_level);
                const bool need_l1 = (l1 != l0) && ((t > 0.0f) || active);

                if (l0 < coarse_start_level) {
                    const int32_t h = l_h[l0];
                    const int32_t w = l_w[l0];
                    const int32_t x0 = v04_map_idx(v04_floor_f32(u * static_cast<float>(w) - 0.5f), w, boundary);
                    const int32_t y0 = v04_map_idx(v04_floor_f32(v * static_cast<float>(h) - 0.5f), h, boundary);
                    t0 = l_tbase[l0] + (y0 / V04_TILE_INTERIOR) * l_ntx[l0] + (x0 / V04_TILE_INTERIOR);
                    local_cnt.SetValue(t0, local_cnt.GetValue(t0) + 1u);
                }
                if (need_l1 && l1 < coarse_start_level) {
                    const int32_t h = l_h[l1];
                    const int32_t w = l_w[l1];
                    const int32_t x0 = v04_map_idx(v04_floor_f32(u * static_cast<float>(w) - 0.5f), w, boundary);
                    const int32_t y0 = v04_map_idx(v04_floor_f32(v * static_cast<float>(h) - 0.5f), h, boundary);
                    t1 = l_tbase[l1] + (y0 / V04_TILE_INTERIOR) * l_ntx[l1] + (x0 / V04_TILE_INTERIOR);
                    local_cnt.SetValue(t1, local_cnt.GetValue(t1) + 1u);
                }
            }
            pt_ub.SetValue(k * 2 + 0, t0);
            pt_ub.SetValue(k * 2 + 1, t1);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        pt_params.blockLen = static_cast<uint32_t>(batch_n * 2 * static_cast<int32_t>(sizeof(int32_t)));
        AscendC::DataCopyPad(pt_g[pb * 2], pt_ub, pt_params);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(cnt_g[cid * tiles_stride], local_cnt, tiles_stride);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// ---------------------------------------------------------------------------
// 4. Shared Postman Pass 3: 4-stream 32B WC CSR Scatter
//    Writes bin_entries, csr_u, csr_v, csr_lod + pixel_to_csr[N, 2].
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void trilinear_postman_scatter_kernel(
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
    if (cid >= V04_CORES || n <= 0 || pass_tile_count <= 0 || pass_tile_count > V04_MAX_TILES_PER_PASS) {
        return;
    }

    const int32_t p_per_core = v04_p_per_core_aligned(n);
    const int32_t p_start = cid * p_per_core;
    const int32_t p_end = (p_start + p_per_core < n) ? (p_start + p_per_core) : n;
    const int32_t pass_stride = ((pass_tile_count + 7) / 8) * 8;
    const int32_t pass_tile_end = pass_tile_base + pass_tile_count;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cur_buf, fill_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> wc_ent_buf, wc_u_buf, wc_v_buf, wc_lod_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> pt_buf, p2c_buf, u_buf, v_buf, lod_buf;
    pipe.InitBuffer(cur_buf, pass_stride * sizeof(uint32_t));
    pipe.InitBuffer(fill_buf, pass_stride * sizeof(uint32_t));
    pipe.InitBuffer(wc_ent_buf, pass_stride * 8 * sizeof(uint32_t));
    pipe.InitBuffer(wc_u_buf, pass_stride * 8 * sizeof(float));
    pipe.InitBuffer(wc_v_buf, pass_stride * 8 * sizeof(float));
    pipe.InitBuffer(wc_lod_buf, pass_stride * 8 * sizeof(float));
    pipe.InitBuffer(pt_buf, V04_BATCH * 2 * sizeof(int32_t));
    pipe.InitBuffer(p2c_buf, V04_BATCH * 2 * sizeof(uint32_t));
    pipe.InitBuffer(u_buf, V04_BATCH * sizeof(float));
    pipe.InitBuffer(v_buf, V04_BATCH * sizeof(float));
    pipe.InitBuffer(lod_buf, V04_BATCH * sizeof(float));

    AscendC::LocalTensor<uint32_t> cursor = cur_buf.Get<uint32_t>();
    AscendC::LocalTensor<uint32_t> fill = fill_buf.Get<uint32_t>();
    AscendC::LocalTensor<uint32_t> wc_ent = wc_ent_buf.Get<uint32_t>();
    AscendC::LocalTensor<float> wc_u = wc_u_buf.Get<float>();
    AscendC::LocalTensor<float> wc_v = wc_v_buf.Get<float>();
    AscendC::LocalTensor<float> wc_lod = wc_lod_buf.Get<float>();
    AscendC::LocalTensor<int32_t> pt_ub = pt_buf.Get<int32_t>();
    AscendC::LocalTensor<uint32_t> p2c_ub = p2c_buf.Get<uint32_t>();
    AscendC::LocalTensor<float> u_ub = u_buf.Get<float>();
    AscendC::LocalTensor<float> v_ub = v_buf.Get<float>();
    AscendC::LocalTensor<float> lod_ub = lod_buf.Get<float>();

    AscendC::GlobalTensor<int32_t> pt_g;
    AscendC::GlobalTensor<uint32_t> woff_g, out_g, p2c_g;
    AscendC::GlobalTensor<float> uv_g, lod_g, cu_g, cv_g, clod_g;
    pt_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p_tiles_gm));
    woff_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(write_off_gm));
    uv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uv_gm));
    lod_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lod_gm));
    out_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(bin_entries_gm));
    cu_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_u_gm));
    cv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_v_gm));
    clod_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_lod_gm));
    p2c_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(pixel_to_csr_gm));

    AscendC::Duplicate<uint32_t>(fill, 0u, pass_stride);
    const AscendC::DataCopyPadExtParams<uint32_t> pad_u32{false, 0, 0, 0u};
    const AscendC::DataCopyPadExtParams<int32_t> pad_i32{false, 0, 0, -1};
    const AscendC::DataCopyPadExtParams<float> pad_f32{false, 0, 0, 0.0f};
    AscendC::DataCopyExtParams off_params{
        1, static_cast<uint32_t>(pass_tile_count * static_cast<int32_t>(sizeof(uint32_t))), 0, 0, 0};
    AscendC::DataCopyPad(cursor, woff_g[cid * tiles_stride + pass_tile_base], off_params, pad_u32);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::DataCopyExtParams in_params{1, 0, 0, 0, 0};
    AscendC::DataCopyExtParams pt_params{1, 0, 0, 0, 0};
    AscendC::DataCopyExtParams flush_params{1, 32u, 0, 0, 0};

    for (int32_t pb = p_start; pb < p_end; pb += V04_BATCH) {
        const int32_t batch_n = (pb + V04_BATCH <= p_end) ? V04_BATCH : (p_end - pb);
        in_params.blockLen = static_cast<uint32_t>(batch_n * static_cast<int32_t>(sizeof(float)));
        pt_params.blockLen = static_cast<uint32_t>(batch_n * 2 * static_cast<int32_t>(sizeof(int32_t)));
        AscendC::DataCopyPad(pt_ub, pt_g[pb * 2], pt_params, pad_i32);
        AscendC::DataCopyPad(u_ub, uv_g[pb], in_params, pad_f32);
        AscendC::DataCopyPad(v_ub, uv_g[n + pb], in_params, pad_f32);
        AscendC::DataCopyPad(lod_ub, lod_g[pb], in_params, pad_f32);
        if (pass_idx > 0) {
            AscendC::DataCopyPad(p2c_ub, p2c_g[pb * 2], pt_params, pad_u32);
        } else {
            AscendC::Duplicate<uint32_t>(p2c_ub, 0xFFFFFFFFu, batch_n * 2);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t k = 0; k < batch_n; ++k) {
            const uint32_t px_id = static_cast<uint32_t>(pb + k);
            const float u_val = u_ub.GetValue(k);
            const float v_val = v_ub.GetValue(k);
            const float lod_val = lod_ub.GetValue(k);

            for (int32_t which = 0; which < 2; ++which) {
                const int32_t tid = pt_ub.GetValue(k * 2 + which);
                if (tid < pass_tile_base || tid >= pass_tile_end) {
                    continue;
                }
                const int32_t lt = tid - pass_tile_base;
                const uint32_t f = fill.GetValue(lt);
                const uint32_t base_dst = cursor.GetValue(lt);
                const uint32_t dst = base_dst + f;
                if (dst < max_entries) {
                    p2c_ub.SetValue(k * 2 + which, dst);
                    const int32_t wc_idx = lt * 8 + static_cast<int32_t>(f);
                    wc_ent.SetValue(wc_idx, (static_cast<uint32_t>(which) << 31) | (px_id & 0x7FFFFFFFu));
                    wc_u.SetValue(wc_idx, u_val);
                    wc_v.SetValue(wc_idx, v_val);
                    wc_lod.SetValue(wc_idx, lod_val);
                }
                const uint32_t next_f = f + 1u;
                if (next_f == 8u) {
                    if (base_dst + 8u <= max_entries) {
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::DataCopyPad(out_g[base_dst], wc_ent[lt * 8], flush_params);
                        AscendC::DataCopyPad(cu_g[base_dst], wc_u[lt * 8], flush_params);
                        AscendC::DataCopyPad(cv_g[base_dst], wc_v[lt * 8], flush_params);
                        AscendC::DataCopyPad(clod_g[base_dst], wc_lod[lt * 8], flush_params);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    } else if (base_dst < max_entries) {
                        const uint32_t rem = max_entries - base_dst;
                        AscendC::DataCopyExtParams partial_p{
                            1, static_cast<uint32_t>(rem * sizeof(uint32_t)), 0, 0, 0};
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::DataCopyPad(out_g[base_dst], wc_ent[lt * 8], partial_p);
                        AscendC::DataCopyPad(cu_g[base_dst], wc_u[lt * 8], partial_p);
                        AscendC::DataCopyPad(cv_g[base_dst], wc_v[lt * 8], partial_p);
                        AscendC::DataCopyPad(clod_g[base_dst], wc_lod[lt * 8], partial_p);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    cursor.SetValue(lt, base_dst + 8u);
                    fill.SetValue(lt, 0u);
                } else {
                    fill.SetValue(lt, next_f);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyPad(p2c_g[pb * 2], p2c_ub, pt_params);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::PipeBarrier<PIPE_ALL>();
    for (int32_t lt = 0; lt < pass_tile_count; ++lt) {
        const uint32_t f = fill.GetValue(lt);
        if (f == 0u) {
            continue;
        }
        const uint32_t base_dst = cursor.GetValue(lt);
        if (base_dst < max_entries) {
            const uint32_t avail = max_entries - base_dst;
            const uint32_t cnt = (f < avail) ? f : avail;
            AscendC::DataCopyExtParams tail_p{
                1, static_cast<uint32_t>(cnt * sizeof(uint32_t)), 0, 0, 0};
            AscendC::DataCopyPad(out_g[base_dst], wc_ent[lt * 8], tail_p);
            AscendC::DataCopyPad(cu_g[base_dst], wc_u[lt * 8], tail_p);
            AscendC::DataCopyPad(cv_g[base_dst], wc_v[lt * 8], tail_p);
            AscendC::DataCopyPad(clod_g[base_dst], wc_lod[lt * 8], tail_p);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Optional Parallel Pre-Gather of grad_out[3, N] -> csr_go[used_entries, 4]
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void gather_go_to_csr_kernel(
    GM_ADDR meta_gm,
    GM_ADDR bin_entries_gm,
    GM_ADDR grad_out_gm,
    GM_ADDR csr_go_gm,
    int32_t n,
    uint32_t max_entries) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= V04_CORES || n <= 0) {
        return;
    }

    AscendC::GlobalTensor<uint32_t> meta_g, bin_g;
    AscendC::GlobalTensor<float> go_g, cgo_g;
    meta_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(meta_gm));
    bin_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(bin_entries_gm));
    go_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(grad_out_gm));
    cgo_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_go_gm));

    const uint32_t raw_used = meta_g.GetValue(0);
    const uint32_t used = (raw_used < max_entries) ? raw_used : max_entries;
    if (used == 0u) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ent_buf, go_buf;
    pipe.InitBuffer(ent_buf, V04_BATCH * sizeof(uint32_t));
    pipe.InitBuffer(go_buf, V04_BATCH * 4 * sizeof(float));
    AscendC::LocalTensor<uint32_t> ent_ub = ent_buf.Get<uint32_t>();
    AscendC::LocalTensor<float> go_ub = go_buf.Get<float>();

    const AscendC::DataCopyPadExtParams<uint32_t> pad_u32{false, 0, 0, 0u};
    AscendC::DataCopyExtParams in_params{1, 0, 0, 0, 0};
    AscendC::DataCopyExtParams out_params{1, 0, 0, 0, 0};
    const uint32_t stride = static_cast<uint32_t>(AscendC::GetBlockNum()) * static_cast<uint32_t>(V04_BATCH);

    for (uint32_t b = static_cast<uint32_t>(cid) * static_cast<uint32_t>(V04_BATCH); b < used; b += stride) {
        const uint32_t cnt = (b + static_cast<uint32_t>(V04_BATCH) <= used)
            ? static_cast<uint32_t>(V04_BATCH)
            : (used - b);
        in_params.blockLen = cnt * static_cast<uint32_t>(sizeof(uint32_t));
        AscendC::DataCopyPad(ent_ub, bin_g[b], in_params, pad_u32);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (uint32_t i = 0; i < cnt; ++i) {
            const int32_t ki = static_cast<int32_t>(i);
            const int32_t s = static_cast<int32_t>(ent_ub.GetValue(ki) & 0x7FFFFFFFu);
            go_ub.SetValue(ki * 4 + 0, go_g.GetValue(0 * n + s));
            go_ub.SetValue(ki * 4 + 1, go_g.GetValue(1 * n + s));
            go_ub.SetValue(ki * 4 + 2, go_g.GetValue(2 * n + s));
            go_ub.SetValue(ki * 4 + 3, 0.0f);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        out_params.blockLen = cnt * 4u * static_cast<uint32_t>(sizeof(float));
        AscendC::DataCopyPad(cgo_g[b * 4u], go_ub, out_params);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void launch_pack_swizzled_fine_levels(
    void* stream, uint32_t blockDim, uint8_t* pyramid_gm, uint8_t* level_dims_gm,
    uint8_t* level_planar_offsets_gm, uint8_t* tile_meta_gm, uint8_t* swizzled_gm,
    int32_t levels, int32_t total_fine_tiles, int32_t boundary) {
    pack_swizzled_fine_levels_kernel<<<blockDim, nullptr, stream>>>(
        pyramid_gm, level_dims_gm, level_planar_offsets_gm, tile_meta_gm, swizzled_gm,
        levels, total_fine_tiles, boundary);
}

extern "C" void launch_pack_coarse_levels(
    void* stream, uint8_t* pyramid_gm, uint8_t* level_dims_gm,
    uint8_t* level_planar_offsets_gm, uint8_t* level_coarse_offsets_gm,
    uint8_t* coarse_buf_gm, int32_t levels, int32_t coarse_start_level) {
    pack_coarse_levels_kernel<<<1, nullptr, stream>>>(
        pyramid_gm, level_dims_gm, level_planar_offsets_gm, level_coarse_offsets_gm,
        coarse_buf_gm, levels, coarse_start_level);
}

extern "C" void launch_trilinear_postman_count(
    void* stream, uint32_t blockDim, uint8_t* level_dims_gm, uint8_t* level_ntx_gm,
    uint8_t* level_fine_tile_base_gm, uint8_t* uv_gm, uint8_t* lod_gm, uint8_t* tri_id_gm,
    uint8_t* p_tiles_gm, uint8_t* counts_gm, int32_t levels, int32_t coarse_start_level,
    int32_t n, int32_t tiles_stride, int32_t boundary) {
    trilinear_postman_count_kernel<<<blockDim, nullptr, stream>>>(
        level_dims_gm, level_ntx_gm, level_fine_tile_base_gm, uv_gm, lod_gm, tri_id_gm,
        p_tiles_gm, counts_gm, levels, coarse_start_level, n, tiles_stride, boundary);
}

extern "C" void launch_trilinear_postman_scatter(
    void* stream, uint32_t blockDim, uint8_t* p_tiles_gm, uint8_t* write_off_gm,
    uint8_t* uv_gm, uint8_t* lod_gm, uint8_t* bin_entries_gm, uint8_t* csr_u_gm,
    uint8_t* csr_v_gm, uint8_t* csr_lod_gm, uint8_t* pixel_to_csr_gm, int32_t n,
    int32_t tiles_stride, int32_t pass_tile_base, int32_t pass_tile_count,
    int32_t pass_idx, uint32_t max_entries) {
    trilinear_postman_scatter_kernel<<<blockDim, nullptr, stream>>>(
        p_tiles_gm, write_off_gm, uv_gm, lod_gm, bin_entries_gm, csr_u_gm, csr_v_gm,
        csr_lod_gm, pixel_to_csr_gm, n, tiles_stride, pass_tile_base, pass_tile_count,
        pass_idx, max_entries);
}

extern "C" void launch_gather_go_to_csr(
    void* stream, uint32_t blockDim, uint8_t* meta_gm, uint8_t* bin_entries_gm,
    uint8_t* grad_out_gm, uint8_t* csr_go_gm, int32_t n, uint32_t max_entries) {
    gather_go_to_csr_kernel<<<blockDim, nullptr, stream>>>(
        meta_gm, bin_entries_gm, grad_out_gm, csr_go_gm, n, max_entries);
}
