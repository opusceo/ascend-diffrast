// Ascend C kernels for ascend-diffrast v0.4.0 Trilinear Forward:
//   1. trilinear_v04_fwd_fine_kernel: Mode A over split fine tasks ([tile_id, 3, 33, 33] + CSR UV payload)
//   2. trilinear_v04_fwd_coarse_combine_kernel: Mode B (<= 80 KB UB-resident) + final trilinear combine
//   3. trilinear_v04_forward_do: Host orchestrator (optional Shared Postman + Pack + Fine + Coarse/Combine)
//
// Zero GM atomics, 100% static shapes for NPUGraph, MTE3 DataCopy/DataCopyPad for all GM writes.
#include "kernel_operator.h"

constexpr int32_t V04_FWD_CORES = 32;
constexpr int32_t V04_FWD_BATCH = 256;
constexpr int32_t V04_FWD_MAX_LEVELS = 32;
constexpr int32_t V04_FWD_TILE_INTERIOR = 32;
constexpr int32_t V04_FWD_TILE_HALO = 33;
constexpr int32_t V04_FWD_TILE_CHAN_STRIDE = 1096;
constexpr int32_t V04_FWD_TILE_TOTAL_ELEMS = 3328;
constexpr int32_t V04_FWD_TILE_META_STRIDE = 10;
constexpr int32_t V04_FWD_TASK_META_STRIDE = 4;
constexpr int32_t V04_FWD_MAX_TILES_PER_PASS = 1024;

extern "C" void launch_bin_prefix_sum(
    void* stream, uint8_t* counts_gm, uint8_t* write_off_gm, uint8_t* tile_off_gm,
    uint8_t* meta_gm, int32_t num_tiles, int32_t tiles_stride, uint32_t max_bin_entries);

extern "C" void launch_pack_swizzled_fine_levels(
    void* stream, uint32_t blockDim, uint8_t* pyramid_gm, uint8_t* level_dims_gm,
    uint8_t* level_planar_offsets_gm, uint8_t* tile_meta_gm, uint8_t* swizzled_gm,
    int32_t levels, int32_t total_fine_tiles, int32_t boundary);

extern "C" void launch_pack_coarse_levels(
    void* stream, uint8_t* pyramid_gm, uint8_t* level_dims_gm,
    uint8_t* level_planar_offsets_gm, uint8_t* level_coarse_offsets_gm,
    uint8_t* coarse_buf_gm, int32_t levels, int32_t coarse_start_level);

extern "C" void launch_trilinear_postman_count(
    void* stream, uint32_t blockDim, uint8_t* level_dims_gm, uint8_t* level_ntx_gm,
    uint8_t* level_fine_tile_base_gm, uint8_t* uv_gm, uint8_t* lod_gm, uint8_t* tri_id_gm,
    uint8_t* p_tiles_gm, uint8_t* counts_gm, int32_t levels, int32_t coarse_start_level,
    int32_t n, int32_t tiles_stride, int32_t boundary);

extern "C" void launch_trilinear_postman_scatter(
    void* stream, uint32_t blockDim, uint8_t* p_tiles_gm, uint8_t* write_off_gm,
    uint8_t* uv_gm, uint8_t* lod_gm, uint8_t* bin_entries_gm, uint8_t* csr_u_gm,
    uint8_t* csr_v_gm, uint8_t* csr_lod_gm, uint8_t* pixel_to_csr_gm, int32_t n,
    int32_t tiles_stride, int32_t pass_tile_base, int32_t pass_tile_count,
    int32_t pass_idx, uint32_t max_entries);

__aicore__ inline int32_t v04_fwd_floor_f32(float x) {
    int32_t i = static_cast<int32_t>(x);
    if (static_cast<float>(i) > x) {
        --i;
    }
    return i;
}

__aicore__ inline int32_t v04_fwd_map_idx(int32_t i, int32_t n, int32_t boundary) {
    if (boundary == 0) {
        const int32_t r = i % n;
        return (r < 0) ? (r + n) : r;
    }
    return (i < 0) ? 0 : (i >= n ? (n - 1) : i);
}

// ---------------------------------------------------------------------------
// 1. Mode A Forward: Single 13.0 KiB DataCopy/tile + contiguous CSR UV payload
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void trilinear_v04_fwd_fine_kernel(
    GM_ADDR swizzled_gm,
    GM_ADDR level_dims_gm,
    GM_ADDR tile_meta_gm,
    GM_ADDR task_meta_gm,
    GM_ADDR tile_off_gm,
    GM_ADDR csr_u_gm,
    GM_ADDR csr_v_gm,
    GM_ADDR csr_fwd_gm,
    int32_t levels,
    int32_t total_fine_tasks,
    uint32_t max_entries,
    int32_t boundary) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= V04_FWD_CORES || levels <= 0 || levels > V04_FWD_MAX_LEVELS || total_fine_tasks <= 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tile_buf, u_buf, v_buf, out_buf;
    pipe.InitBuffer(tile_buf, V04_FWD_TILE_TOTAL_ELEMS * sizeof(float));
    pipe.InitBuffer(u_buf, V04_FWD_BATCH * sizeof(float));
    pipe.InitBuffer(v_buf, V04_FWD_BATCH * sizeof(float));
    pipe.InitBuffer(out_buf, V04_FWD_BATCH * 4 * sizeof(float));

    AscendC::LocalTensor<float> tile_ub = tile_buf.Get<float>();
    AscendC::LocalTensor<float> u_ub = u_buf.Get<float>();
    AscendC::LocalTensor<float> v_ub = v_buf.Get<float>();
    AscendC::LocalTensor<float> out_ub = out_buf.Get<float>();

    AscendC::GlobalTensor<float> swz_g, cu_g, cv_g, csr_g;
    AscendC::GlobalTensor<int32_t> dims_g, tmeta_g, task_g;
    AscendC::GlobalTensor<uint32_t> toff_g;
    swz_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(swizzled_gm));
    cu_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_u_gm));
    cv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_v_gm));
    csr_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_fwd_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    tmeta_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tile_meta_gm));
    task_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(task_meta_gm));
    toff_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tile_off_gm));

    int32_t l_h[V04_FWD_MAX_LEVELS];
    int32_t l_w[V04_FWD_MAX_LEVELS];
    for (int32_t l = 0; l < levels; ++l) {
        l_h[l] = dims_g.GetValue(l * 2);
        l_w[l] = dims_g.GetValue(l * 2 + 1);
    }

    const AscendC::DataCopyPadExtParams<float> pad_f32{false, 0, 0, 0.0f};
    AscendC::DataCopyExtParams copy_params{1, 0, 0, 0, 0};
    AscendC::DataCopyExtParams out_params{1, 0, 0, 0, 0};
    int32_t cached_tid = -1;

    for (int32_t task_id = cid; task_id < total_fine_tasks; task_id += static_cast<int32_t>(AscendC::GetBlockNum())) {
        const int32_t tid = task_g.GetValue(task_id * V04_FWD_TASK_META_STRIDE + 0);
        const int32_t si = task_g.GetValue(task_id * V04_FWD_TASK_META_STRIDE + 1);
        const int32_t sc = task_g.GetValue(task_id * V04_FWD_TASK_META_STRIDE + 2);
        const uint32_t full_beg = toff_g.GetValue(tid);
        const uint32_t full_end = toff_g.GetValue(tid + 1);
        const uint32_t total_cnt = (full_end > full_beg) ? (full_end - full_beg) : 0u;
        const uint32_t beg = full_beg + static_cast<uint32_t>(
            (static_cast<uint64_t>(total_cnt) * static_cast<uint64_t>(si)) / static_cast<uint64_t>(sc));
        const uint32_t end = full_beg + static_cast<uint32_t>(
            (static_cast<uint64_t>(total_cnt) * static_cast<uint64_t>(si + 1)) / static_cast<uint64_t>(sc));
        if (beg >= end) {
            continue;
        }

        const int32_t tm_base = tid * V04_FWD_TILE_META_STRIDE;
        const int32_t level = tmeta_g.GetValue(tm_base + 0);
        const int32_t tx = tmeta_g.GetValue(tm_base + 1);
        const int32_t ty = tmeta_g.GetValue(tm_base + 2);
        const int32_t H = l_h[level];
        const int32_t W = l_w[level];
        const int32_t x_start = tx * V04_FWD_TILE_INTERIOR;
        const int32_t y_start = ty * V04_FWD_TILE_INTERIOR;
        const float fW = static_cast<float>(W);
        const float fH = static_cast<float>(H);

        if (tid != cached_tid) {
            // Single contiguous 13.0 KiB DMA load of [3, 33, 33]
            AscendC::DataCopy(tile_ub, swz_g[tid * V04_FWD_TILE_TOTAL_ELEMS], V04_FWD_TILE_TOTAL_ELEMS);
            AscendC::PipeBarrier<PIPE_ALL>();
            cached_tid = tid;
        }

        for (uint32_t b = beg; b < end; b += static_cast<uint32_t>(V04_FWD_BATCH)) {
            const uint32_t b_cnt = (b + static_cast<uint32_t>(V04_FWD_BATCH) <= end)
                ? static_cast<uint32_t>(V04_FWD_BATCH)
                : (end - b);
            copy_params.blockLen = b_cnt * static_cast<uint32_t>(sizeof(float));
            AscendC::DataCopyPad(u_ub, cu_g[b], copy_params, pad_f32);
            AscendC::DataCopyPad(v_ub, cv_g[b], copy_params, pad_f32);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (uint32_t i = 0; i < b_cnt; ++i) {
                const int32_t ki = static_cast<int32_t>(i);
                const float cx = u_ub.GetValue(ki) * fW - 0.5f;
                const float cy = v_ub.GetValue(ki) * fH - 0.5f;
                const int32_t ix0 = v04_fwd_floor_f32(cx);
                const int32_t iy0 = v04_fwd_floor_f32(cy);
                const float fx = cx - static_cast<float>(ix0);
                const float fy = cy - static_cast<float>(iy0);

                const int32_t x0 = v04_fwd_map_idx(ix0, W, boundary);
                const int32_t x1 = v04_fwd_map_idx(ix0 + 1, W, boundary);
                const int32_t y0 = v04_fwd_map_idx(iy0, H, boundary);
                const int32_t y1 = v04_fwd_map_idx(iy0 + 1, H, boundary);

                const int32_t lx0 = x0 - x_start;
                const int32_t lx1 = (x1 == x0) ? lx0 : (lx0 + 1);
                const int32_t ly0 = y0 - y_start;
                const int32_t ly1 = (y1 == y0) ? ly0 : (ly0 + 1);

                const int32_t o00 = ly0 * V04_FWD_TILE_HALO + lx0;
                const int32_t o10 = ly0 * V04_FWD_TILE_HALO + lx1;
                const int32_t o01 = ly1 * V04_FWD_TILE_HALO + lx0;
                const int32_t o11 = ly1 * V04_FWD_TILE_HALO + lx1;

                const float w00 = (1.0f - fx) * (1.0f - fy);
                const float w10 = fx * (1.0f - fy);
                const float w01 = (1.0f - fx) * fy;
                const float w11 = fx * fy;

                const float v0 = w00 * tile_ub.GetValue(0 * V04_FWD_TILE_CHAN_STRIDE + o00) +
                                 w10 * tile_ub.GetValue(0 * V04_FWD_TILE_CHAN_STRIDE + o10) +
                                 w01 * tile_ub.GetValue(0 * V04_FWD_TILE_CHAN_STRIDE + o01) +
                                 w11 * tile_ub.GetValue(0 * V04_FWD_TILE_CHAN_STRIDE + o11);
                const float v1 = w00 * tile_ub.GetValue(1 * V04_FWD_TILE_CHAN_STRIDE + o00) +
                                 w10 * tile_ub.GetValue(1 * V04_FWD_TILE_CHAN_STRIDE + o10) +
                                 w01 * tile_ub.GetValue(1 * V04_FWD_TILE_CHAN_STRIDE + o01) +
                                 w11 * tile_ub.GetValue(1 * V04_FWD_TILE_CHAN_STRIDE + o11);
                const float v2 = w00 * tile_ub.GetValue(2 * V04_FWD_TILE_CHAN_STRIDE + o00) +
                                 w10 * tile_ub.GetValue(2 * V04_FWD_TILE_CHAN_STRIDE + o10) +
                                 w01 * tile_ub.GetValue(2 * V04_FWD_TILE_CHAN_STRIDE + o01) +
                                 w11 * tile_ub.GetValue(2 * V04_FWD_TILE_CHAN_STRIDE + o11);

                out_ub.SetValue(ki * 4 + 0, v0);
                out_ub.SetValue(ki * 4 + 1, v1);
                out_ub.SetValue(ki * 4 + 2, v2);
                out_ub.SetValue(ki * 4 + 3, 0.0f);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            if (b < max_entries) {
                const uint32_t avail = max_entries - b;
                const uint32_t w_cnt = (b_cnt < avail) ? b_cnt : avail;
                out_params.blockLen = w_cnt * 4u * static_cast<uint32_t>(sizeof(float));
                AscendC::DataCopyPad(csr_g[static_cast<uint64_t>(b) * 4ull], out_ub, out_params);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Mode B (UB-resident coarse levels <= 80 KB) + Final Trilinear Combine
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void trilinear_v04_fwd_coarse_combine_kernel(
    GM_ADDR coarse_buf_gm,
    GM_ADDR level_dims_gm,
    GM_ADDR level_coarse_offsets_gm,
    GM_ADDR uv_gm,
    GM_ADDR lod_gm,
    GM_ADDR tri_id_gm,
    GM_ADDR pixel_to_csr_gm,
    GM_ADDR csr_fwd_gm,
    GM_ADDR out_gm,
    int32_t levels,
    int32_t coarse_start_level,
    int32_t coarse_elements,
    int32_t n,
    uint32_t max_entries,
    int32_t boundary) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= V04_FWD_CORES || levels <= 0 || levels > V04_FWD_MAX_LEVELS || n <= 0) {
        return;
    }

    const int32_t coarse_alloc = (coarse_elements > 0) ? coarse_elements : 8;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> coarse_buf, tid_buf, u_buf, v_buf, lod_buf, p2c_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> out0_buf, out1_buf, out2_buf;
    pipe.InitBuffer(coarse_buf, coarse_alloc * sizeof(float));
    pipe.InitBuffer(tid_buf, V04_FWD_BATCH * sizeof(int32_t));
    pipe.InitBuffer(u_buf, V04_FWD_BATCH * sizeof(float));
    pipe.InitBuffer(v_buf, V04_FWD_BATCH * sizeof(float));
    pipe.InitBuffer(lod_buf, V04_FWD_BATCH * sizeof(float));
    pipe.InitBuffer(p2c_buf, V04_FWD_BATCH * 2 * sizeof(uint32_t));
    pipe.InitBuffer(out0_buf, V04_FWD_BATCH * sizeof(float));
    pipe.InitBuffer(out1_buf, V04_FWD_BATCH * sizeof(float));
    pipe.InitBuffer(out2_buf, V04_FWD_BATCH * sizeof(float));

    AscendC::LocalTensor<float> coarse_ub = coarse_buf.Get<float>();
    AscendC::LocalTensor<int32_t> tid_ub = tid_buf.Get<int32_t>();
    AscendC::LocalTensor<float> u_ub = u_buf.Get<float>();
    AscendC::LocalTensor<float> v_ub = v_buf.Get<float>();
    AscendC::LocalTensor<float> lod_ub = lod_buf.Get<float>();
    AscendC::LocalTensor<uint32_t> p2c_ub = p2c_buf.Get<uint32_t>();
    AscendC::LocalTensor<float> out0_ub = out0_buf.Get<float>();
    AscendC::LocalTensor<float> out1_ub = out1_buf.Get<float>();
    AscendC::LocalTensor<float> out2_ub = out2_buf.Get<float>();

    AscendC::GlobalTensor<float> coarse_g, uv_g, lod_g, csr_g, out_g;
    AscendC::GlobalTensor<int32_t> dims_g, coff_g, tid_g;
    AscendC::GlobalTensor<uint32_t> p2c_g;
    coarse_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(coarse_buf_gm));
    uv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uv_gm));
    lod_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lod_gm));
    csr_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_fwd_gm));
    out_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    coff_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_coarse_offsets_gm));
    tid_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tri_id_gm));
    p2c_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(pixel_to_csr_gm));

    if (coarse_elements > 0) {
        AscendC::DataCopy(coarse_ub, coarse_g, coarse_elements);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    int32_t l_h[V04_FWD_MAX_LEVELS];
    int32_t l_w[V04_FWD_MAX_LEVELS];
    int32_t l_coff[V04_FWD_MAX_LEVELS];
    for (int32_t l = 0; l < levels; ++l) {
        l_h[l] = dims_g.GetValue(l * 2);
        l_w[l] = dims_g.GetValue(l * 2 + 1);
        l_coff[l] = coff_g.GetValue(l);
    }

    const float last_level = static_cast<float>(levels - 1);
    const int32_t tiles = (n + V04_FWD_BATCH - 1) / V04_FWD_BATCH;
    AscendC::DataCopyExtParams in_params{1, 0, 0, 0, 0};
    AscendC::DataCopyExtParams p2c_params{1, 0, 0, 0, 0};
    const AscendC::DataCopyPadExtParams<int32_t> pad_i32{false, 0, 0, 0};
    const AscendC::DataCopyPadExtParams<float> pad_f32{false, 0, 0, 0.0f};
    const AscendC::DataCopyPadExtParams<uint32_t> pad_u32{false, 0, 0, 0xFFFFFFFFu};

    for (int32_t tile = cid; tile < tiles; tile += static_cast<int32_t>(AscendC::GetBlockNum())) {
        const int32_t base = tile * V04_FWD_BATCH;
        const int32_t cnt = (base + V04_FWD_BATCH <= n) ? V04_FWD_BATCH : (n - base);
        in_params.blockLen = static_cast<uint32_t>(cnt * static_cast<int32_t>(sizeof(float)));
        p2c_params.blockLen = static_cast<uint32_t>(cnt * 2 * static_cast<int32_t>(sizeof(uint32_t)));

        AscendC::DataCopyPad(tid_ub, tid_g[base], in_params, pad_i32);
        AscendC::DataCopyPad(lod_ub, lod_g[base], in_params, pad_f32);
        if (coarse_start_level > 0) {
            AscendC::DataCopyPad(p2c_ub, p2c_g[base * 2], p2c_params, pad_u32);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        bool any_active = false;
        bool any_coarse = false;
        for (int32_t k = 0; k < cnt; ++k) {
            if (tid_ub.GetValue(k) <= 0) {
                continue;
            }
            any_active = true;
            if (coarse_start_level < levels) {
                const float lod = lod_ub.GetValue(k);
                const float eff = (lod < 0.0f) ? 0.0f : ((lod > last_level) ? last_level : lod);
                int32_t l0 = v04_fwd_floor_f32(eff);
                if (l0 < 0) l0 = 0;
                if (l0 > levels - 1) l0 = levels - 1;
                const int32_t l1 = (l0 + 1 < levels) ? (l0 + 1) : (levels - 1);
                const float t = eff - static_cast<float>(l0);
                if (l0 >= coarse_start_level || (t > 0.0f && l1 != l0 && l1 >= coarse_start_level)) {
                    any_coarse = true;
                    break;
                }
            }
        }
        if (!any_active) {
            AscendC::Duplicate<float>(out0_ub, 0.0f, V04_FWD_BATCH);
            AscendC::Duplicate<float>(out1_ub, 0.0f, V04_FWD_BATCH);
            AscendC::Duplicate<float>(out2_ub, 0.0f, V04_FWD_BATCH);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(out_g[0 * n + base], out0_ub, in_params);
            AscendC::DataCopyPad(out_g[1 * n + base], out1_ub, in_params);
            AscendC::DataCopyPad(out_g[2 * n + base], out2_ub, in_params);
            AscendC::PipeBarrier<PIPE_ALL>();
            continue;
        }
        if (any_coarse) {
            AscendC::DataCopyPad(u_ub, uv_g[base], in_params, pad_f32);
            AscendC::DataCopyPad(v_ub, uv_g[n + base], in_params, pad_f32);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        for (int32_t k = 0; k < cnt; ++k) {
            if (tid_ub.GetValue(k) <= 0) {
                out0_ub.SetValue(k, 0.0f);
                out1_ub.SetValue(k, 0.0f);
                out2_ub.SetValue(k, 0.0f);
                continue;
            }
            const float lod = lod_ub.GetValue(k);
            const float eff = (lod < 0.0f) ? 0.0f : ((lod > last_level) ? last_level : lod);
            int32_t l0 = v04_fwd_floor_f32(eff);
            if (l0 < 0) l0 = 0;
            if (l0 > levels - 1) l0 = levels - 1;
            const int32_t l1 = (l0 + 1 < levels) ? (l0 + 1) : (levels - 1);
            const float t = eff - static_cast<float>(l0);

            float b0[3] = {0.0f, 0.0f, 0.0f};
            if (l0 >= coarse_start_level) {
                const float u = u_ub.GetValue(k);
                const float v = v_ub.GetValue(k);
                const int32_t h = l_h[l0];
                const int32_t w = l_w[l0];
                const int32_t plane = h * w;
                const int32_t coff = l_coff[l0];
                const float cx = u * static_cast<float>(w) - 0.5f;
                const float cy = v * static_cast<float>(h) - 0.5f;
                const int32_t ix0 = v04_fwd_floor_f32(cx);
                const int32_t iy0 = v04_fwd_floor_f32(cy);
                const float fx = cx - static_cast<float>(ix0);
                const float fy = cy - static_cast<float>(iy0);
                const int32_t x0 = v04_fwd_map_idx(ix0, w, boundary);
                const int32_t x1 = v04_fwd_map_idx(ix0 + 1, w, boundary);
                const int32_t y0 = v04_fwd_map_idx(iy0, h, boundary);
                const int32_t y1 = v04_fwd_map_idx(iy0 + 1, h, boundary);
                const float w00 = (1.0f - fx) * (1.0f - fy);
                const float w10 = fx * (1.0f - fy);
                const float w01 = (1.0f - fx) * fy;
                const float w11 = fx * fy;
                for (int32_t c = 0; c < 3; ++c) {
                    const int32_t cb = coff + c * plane;
                    b0[c] = w00 * coarse_ub.GetValue(cb + y0 * w + x0) +
                            w10 * coarse_ub.GetValue(cb + y0 * w + x1) +
                            w01 * coarse_ub.GetValue(cb + y1 * w + x0) +
                            w11 * coarse_ub.GetValue(cb + y1 * w + x1);
                }
            } else {
                const uint32_t dst0 = p2c_ub.GetValue(k * 2 + 0);
                if (dst0 < max_entries) {
                    const uint64_t off0 = static_cast<uint64_t>(dst0) * 4ull;
                    b0[0] = csr_g.GetValue(off0 + 0ull);
                    b0[1] = csr_g.GetValue(off0 + 1ull);
                    b0[2] = csr_g.GetValue(off0 + 2ull);
                }
            }

            if (t > 0.0f && l1 != l0) {
                float b1[3] = {0.0f, 0.0f, 0.0f};
                if (l1 >= coarse_start_level) {
                    const float u = u_ub.GetValue(k);
                    const float v = v_ub.GetValue(k);
                    const int32_t h = l_h[l1];
                    const int32_t w = l_w[l1];
                    const int32_t plane = h * w;
                    const int32_t coff = l_coff[l1];
                    const float cx = u * static_cast<float>(w) - 0.5f;
                    const float cy = v * static_cast<float>(h) - 0.5f;
                    const int32_t ix0 = v04_fwd_floor_f32(cx);
                    const int32_t iy0 = v04_fwd_floor_f32(cy);
                    const float fx = cx - static_cast<float>(ix0);
                    const float fy = cy - static_cast<float>(iy0);
                    const int32_t x0 = v04_fwd_map_idx(ix0, w, boundary);
                    const int32_t x1 = v04_fwd_map_idx(ix0 + 1, w, boundary);
                    const int32_t y0 = v04_fwd_map_idx(iy0, h, boundary);
                    const int32_t y1 = v04_fwd_map_idx(iy0 + 1, h, boundary);
                    const float w00 = (1.0f - fx) * (1.0f - fy);
                    const float w10 = fx * (1.0f - fy);
                    const float w01 = (1.0f - fx) * fy;
                    const float w11 = fx * fy;
                    for (int32_t c = 0; c < 3; ++c) {
                        const int32_t cb = coff + c * plane;
                        b1[c] = w00 * coarse_ub.GetValue(cb + y0 * w + x0) +
                                w10 * coarse_ub.GetValue(cb + y0 * w + x1) +
                                w01 * coarse_ub.GetValue(cb + y1 * w + x0) +
                                w11 * coarse_ub.GetValue(cb + y1 * w + x1);
                    }
                } else {
                    const uint32_t dst1 = p2c_ub.GetValue(k * 2 + 1);
                    if (dst1 < max_entries) {
                        const uint64_t off1 = static_cast<uint64_t>(dst1) * 4ull;
                        b1[0] = csr_g.GetValue(off1 + 0ull);
                        b1[1] = csr_g.GetValue(off1 + 1ull);
                        b1[2] = csr_g.GetValue(off1 + 2ull);
                    }
                }
                const float omt = 1.0f - t;
                out0_ub.SetValue(k, omt * b0[0] + t * b1[0]);
                out1_ub.SetValue(k, omt * b0[1] + t * b1[1]);
                out2_ub.SetValue(k, omt * b0[2] + t * b1[2]);
            } else {
                out0_ub.SetValue(k, b0[0]);
                out1_ub.SetValue(k, b0[1]);
                out2_ub.SetValue(k, b0[2]);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::DataCopyPad(out_g[0 * n + base], out0_ub, in_params);
        AscendC::DataCopyPad(out_g[1 * n + base], out1_ub, in_params);
        AscendC::DataCopyPad(out_g[2 * n + base], out2_ub, in_params);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void launch_trilinear_v04_fwd_fine(
    void* stream, uint32_t blockDim, uint8_t* swizzled_gm, uint8_t* level_dims_gm,
    uint8_t* tile_meta_gm, uint8_t* task_meta_gm, uint8_t* tile_off_gm,
    uint8_t* csr_u_gm, uint8_t* csr_v_gm, uint8_t* csr_fwd_gm,
    int32_t levels, int32_t total_fine_tasks, uint32_t max_entries, int32_t boundary) {
    trilinear_v04_fwd_fine_kernel<<<blockDim, nullptr, stream>>>(
        swizzled_gm, level_dims_gm, tile_meta_gm, task_meta_gm, tile_off_gm,
        csr_u_gm, csr_v_gm, csr_fwd_gm, levels, total_fine_tasks, max_entries, boundary);
}

extern "C" void launch_trilinear_v04_fwd_coarse_combine(
    void* stream, uint32_t blockDim, uint8_t* coarse_buf_gm, uint8_t* level_dims_gm,
    uint8_t* level_coarse_offsets_gm, uint8_t* uv_gm, uint8_t* lod_gm, uint8_t* tri_id_gm,
    uint8_t* pixel_to_csr_gm, uint8_t* csr_fwd_gm, uint8_t* out_gm, int32_t levels,
    int32_t coarse_start_level, int32_t coarse_elements, int32_t n, uint32_t max_entries,
    int32_t boundary) {
    trilinear_v04_fwd_coarse_combine_kernel<<<blockDim, nullptr, stream>>>(
        coarse_buf_gm, level_dims_gm, level_coarse_offsets_gm, uv_gm, lod_gm, tri_id_gm,
        pixel_to_csr_gm, csr_fwd_gm, out_gm, levels, coarse_start_level, coarse_elements,
        n, max_entries, boundary);
}

// Host-side orchestration for v0.4.0 trilinear forward (Shared Postman + Swizzle + Mode A/B).
extern "C" void trilinear_v04_forward_do(
    void* stream,
    uint32_t blockDim,
    uint8_t* pyramid_gm,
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
    uint8_t* meta_gm,
    uint8_t* bin_entries_gm,
    uint8_t* csr_u_gm,
    uint8_t* csr_v_gm,
    uint8_t* csr_lod_gm,
    uint8_t* pixel_to_csr_gm,
    uint8_t* swizzled_gm,
    uint8_t* coarse_buf_gm,
    uint8_t* csr_fwd_gm,
    uint8_t* out_gm,
    int32_t levels,
    int32_t coarse_start_level,
    int32_t coarse_elements,
    int32_t n,
    int32_t total_fine_tiles,
    int32_t total_fine_tasks,
    int32_t tiles_stride,
    int32_t scatter_passes,
    uint32_t max_entries,
    int32_t boundary,
    int32_t run_postman) {
    if (n <= 0) {
        return;
    }
    if (total_fine_tiles > 0) {
        if (run_postman != 0) {
            launch_trilinear_postman_count(
                stream, blockDim, level_dims_gm, level_ntx_gm, level_fine_tile_base_gm,
                uv_gm, lod_gm, tri_id_gm, p_tiles_gm, counts_gm,
                levels, coarse_start_level, n, tiles_stride, boundary);
            launch_bin_prefix_sum(
                stream, counts_gm, write_off_gm, tile_off_gm, meta_gm,
                total_fine_tiles, tiles_stride, max_entries);
            for (int32_t pass_idx = 0; pass_idx < scatter_passes; ++pass_idx) {
                const int32_t pass_tile_base = pass_idx * V04_FWD_MAX_TILES_PER_PASS;
                const int32_t rem = total_fine_tiles - pass_tile_base;
                const int32_t pass_tile_count = (rem > V04_FWD_MAX_TILES_PER_PASS)
                    ? V04_FWD_MAX_TILES_PER_PASS
                    : rem;
                launch_trilinear_postman_scatter(
                    stream, blockDim, p_tiles_gm, write_off_gm, uv_gm, lod_gm,
                    bin_entries_gm, csr_u_gm, csr_v_gm, csr_lod_gm, pixel_to_csr_gm,
                    n, tiles_stride, pass_tile_base, pass_tile_count, pass_idx, max_entries);
            }
        }
        launch_pack_swizzled_fine_levels(
            stream, blockDim, pyramid_gm, level_dims_gm, level_planar_offsets_gm,
            tile_meta_gm, swizzled_gm, levels, total_fine_tiles, boundary);
        launch_trilinear_v04_fwd_fine(
            stream, blockDim, swizzled_gm, level_dims_gm, tile_meta_gm, task_meta_gm,
            tile_off_gm, csr_u_gm, csr_v_gm, csr_fwd_gm,
            levels, total_fine_tasks, max_entries, boundary);
    }
    if (coarse_elements > 0) {
        launch_pack_coarse_levels(
            stream, pyramid_gm, level_dims_gm, level_planar_offsets_gm,
            level_coarse_offsets_gm, coarse_buf_gm, levels, coarse_start_level);
    }
    launch_trilinear_v04_fwd_coarse_combine(
        stream, blockDim, coarse_buf_gm, level_dims_gm, level_coarse_offsets_gm,
        uv_gm, lod_gm, tri_id_gm, pixel_to_csr_gm, csr_fwd_gm, out_gm,
        levels, coarse_start_level, coarse_elements, n, max_entries, boundary);
}
