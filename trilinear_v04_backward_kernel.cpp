// Ascend C kernels for ascend-diffrast v0.4.0 Trilinear Backward:
//   1. trilinear_v04_bwd_fine_kernel: Mode A over split fine tasks (reuses Shared Postman CSR + UV/LOD;
//      optional csr_go pre-gather; emits d_interior + 864B halo_grad per task slot)
//   2. unpack_and_fold_halo_kernel: deterministic split-reduce + atomic-free Halo Fold -> planar d_levels
//   3. trilinear_v04_bwd_coarse_combine_kernel: Mode B (<= 80 KB UB-resident) + final d_uv/d_lod combine
//   4. reduce_coarse_grad_kernel: deterministic 32-core reduction of partial_coarse_grad -> planar d_levels
//   5. trilinear_v04_backward_do: Host orchestrator (reuses CSR, repacks current texture)
//
// Zero GM atomics, 100% static shapes for NPUGraph, MTE3 DataCopy/DataCopyPad for all GM writes.
#include "kernel_operator.h"

constexpr int32_t V04_BWD_CORES = 32;
constexpr int32_t V04_BWD_BATCH = 256;
constexpr int32_t V04_BWD_MAX_LEVELS = 32;
constexpr int32_t V04_BWD_TILE_INTERIOR = 32;
constexpr int32_t V04_BWD_TILE_ELEMS = V04_BWD_TILE_INTERIOR * V04_BWD_TILE_INTERIOR;  // 1024
constexpr int32_t V04_BWD_TILE_HALO = 33;
constexpr int32_t V04_BWD_TILE_CHAN_STRIDE = 1096;
constexpr int32_t V04_BWD_TILE_TOTAL_ELEMS = 3328;  // 13.0 KiB
constexpr int32_t V04_BWD_HALO_PER_CHAN = 72;
constexpr int32_t V04_BWD_HALO_TOTAL_ELEMS = 216;   // 864 B
constexpr int32_t V04_BWD_TILE_META_STRIDE = 10;
constexpr int32_t V04_BWD_TASK_META_STRIDE = 4;
constexpr int32_t V04_BWD_REDUCE_CHUNK = 512;
constexpr int32_t V04_BWD_MAX_TILES_PER_PASS = 1024;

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

extern "C" void launch_gather_go_to_csr(
    void* stream, uint32_t blockDim, uint8_t* meta_gm, uint8_t* bin_entries_gm,
    uint8_t* grad_out_gm, uint8_t* csr_go_gm, int32_t n, uint32_t max_entries);

__aicore__ inline int32_t v04_bwd_floor_f32(float x) {
    int32_t i = static_cast<int32_t>(x);
    if (static_cast<float>(i) > x) {
        --i;
    }
    return i;
}

__aicore__ inline int32_t v04_bwd_map_idx(int32_t i, int32_t n, int32_t boundary) {
    if (boundary == 0) {
        const int32_t r = i % n;
        return (r < 0) ? (r + n) : r;
    }
    return (i < 0) ? 0 : (i >= n ? (n - 1) : i);
}

// ---------------------------------------------------------------------------
// 1. Mode A Backward: Reuses Shared Postman CSR + UV/LOD + [tile_id, 3, 33, 33]
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void trilinear_v04_bwd_fine_kernel(
    GM_ADDR swizzled_gm,
    GM_ADDR level_dims_gm,
    GM_ADDR tile_meta_gm,
    GM_ADDR task_meta_gm,
    GM_ADDR tile_off_gm,
    GM_ADDR bin_entries_gm,
    GM_ADDR csr_u_gm,
    GM_ADDR csr_v_gm,
    GM_ADDR csr_lod_gm,
    GM_ADDR csr_go_gm,
    GM_ADDR grad_out_gm,
    GM_ADDR d_interior_gm,
    GM_ADDR halo_grad_gm,
    GM_ADDR csr_bwd_gm,
    int32_t levels,
    int32_t n,
    int32_t total_fine_tasks,
    uint32_t max_entries,
    int32_t boundary,
    int32_t with_lod,
    int32_t use_pregather_go) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= V04_BWD_CORES || levels <= 0 || levels > V04_BWD_MAX_LEVELS || n <= 0 || total_fine_tasks <= 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tex_buf, lgrad_buf, dint_buf, halo_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ent_buf, u_buf, v_buf, lod_buf, go_buf, out_buf;
    pipe.InitBuffer(tex_buf, V04_BWD_TILE_TOTAL_ELEMS * sizeof(float));     // 13.0 KiB
    pipe.InitBuffer(lgrad_buf, V04_BWD_TILE_TOTAL_ELEMS * sizeof(float));   // 13.0 KiB
    pipe.InitBuffer(dint_buf, 3 * V04_BWD_TILE_ELEMS * sizeof(float));      // 12.0 KiB
    pipe.InitBuffer(halo_buf, V04_BWD_HALO_TOTAL_ELEMS * sizeof(float));    // 864 B
    pipe.InitBuffer(ent_buf, V04_BWD_BATCH * sizeof(uint32_t));             // 1.0 KiB
    pipe.InitBuffer(u_buf, V04_BWD_BATCH * sizeof(float));                  // 1.0 KiB
    pipe.InitBuffer(v_buf, V04_BWD_BATCH * sizeof(float));                  // 1.0 KiB
    pipe.InitBuffer(lod_buf, V04_BWD_BATCH * sizeof(float));                // 1.0 KiB
    pipe.InitBuffer(go_buf, V04_BWD_BATCH * 4 * sizeof(float));             // 4.0 KiB
    pipe.InitBuffer(out_buf, V04_BWD_BATCH * 4 * sizeof(float));            // 4.0 KiB

    AscendC::LocalTensor<float> tex_ub = tex_buf.Get<float>();
    AscendC::LocalTensor<float> lgrad_ub = lgrad_buf.Get<float>();
    AscendC::LocalTensor<float> dint_ub = dint_buf.Get<float>();
    AscendC::LocalTensor<float> halo_ub = halo_buf.Get<float>();
    AscendC::LocalTensor<uint32_t> ent_ub = ent_buf.Get<uint32_t>();
    AscendC::LocalTensor<float> u_ub = u_buf.Get<float>();
    AscendC::LocalTensor<float> v_ub = v_buf.Get<float>();
    AscendC::LocalTensor<float> lod_ub = lod_buf.Get<float>();
    AscendC::LocalTensor<float> go_ub = go_buf.Get<float>();
    AscendC::LocalTensor<float> out_ub = out_buf.Get<float>();

    AscendC::GlobalTensor<float> swz_g, cu_g, cv_g, clod_g, cgo_g, go_g, dint_g, halo_g, csr_g;
    AscendC::GlobalTensor<int32_t> dims_g, tmeta_g, task_g;
    AscendC::GlobalTensor<uint32_t> toff_g, bin_g;
    swz_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(swizzled_gm));
    cu_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_u_gm));
    cv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_v_gm));
    clod_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_lod_gm));
    cgo_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_go_gm));
    go_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(grad_out_gm));
    dint_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_interior_gm));
    halo_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(halo_grad_gm));
    csr_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_bwd_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    tmeta_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tile_meta_gm));
    task_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(task_meta_gm));
    toff_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tile_off_gm));
    bin_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(bin_entries_gm));

    int32_t l_h[V04_BWD_MAX_LEVELS];
    int32_t l_w[V04_BWD_MAX_LEVELS];
    for (int32_t l = 0; l < levels; ++l) {
        l_h[l] = dims_g.GetValue(l * 2);
        l_w[l] = dims_g.GetValue(l * 2 + 1);
    }

    const float last_level = static_cast<float>(levels - 1);
    const AscendC::DataCopyPadExtParams<uint32_t> pad_u32{false, 0, 0, 0u};
    const AscendC::DataCopyPadExtParams<float> pad_f32{false, 0, 0, 0.0f};
    AscendC::DataCopyExtParams copy_params{1, 0, 0, 0, 0};
    AscendC::DataCopyExtParams go_params{1, 0, 0, 0, 0};
    AscendC::DataCopyExtParams out_params{1, 0, 0, 0, 0};
    int32_t cached_tid = -1;

    for (int32_t task_id = cid; task_id < total_fine_tasks; task_id += static_cast<int32_t>(AscendC::GetBlockNum())) {
        const int32_t tid = task_g.GetValue(task_id * V04_BWD_TASK_META_STRIDE + 0);
        const int32_t si = task_g.GetValue(task_id * V04_BWD_TASK_META_STRIDE + 1);
        const int32_t sc = task_g.GetValue(task_id * V04_BWD_TASK_META_STRIDE + 2);
        const int32_t slot_id = task_g.GetValue(task_id * V04_BWD_TASK_META_STRIDE + 3);
        const uint32_t full_beg = toff_g.GetValue(tid);
        const uint32_t full_end = toff_g.GetValue(tid + 1);
        const uint32_t total_cnt = (full_end > full_beg) ? (full_end - full_beg) : 0u;
        const uint32_t beg = full_beg + static_cast<uint32_t>(
            (static_cast<uint64_t>(total_cnt) * static_cast<uint64_t>(si)) / static_cast<uint64_t>(sc));
        const uint32_t end = full_beg + static_cast<uint32_t>(
            (static_cast<uint64_t>(total_cnt) * static_cast<uint64_t>(si + 1)) / static_cast<uint64_t>(sc));

        AscendC::Duplicate<float>(dint_ub, 0.0f, 3 * V04_BWD_TILE_ELEMS);
        AscendC::Duplicate<float>(halo_ub, 0.0f, V04_BWD_HALO_TOTAL_ELEMS);
        const uint64_t slot_int_off = static_cast<uint64_t>(slot_id) * static_cast<uint64_t>(3 * V04_BWD_TILE_ELEMS);
        const uint64_t slot_halo_off = static_cast<uint64_t>(slot_id) * static_cast<uint64_t>(V04_BWD_HALO_TOTAL_ELEMS);
        if (beg >= end) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(dint_g[slot_int_off], dint_ub, 3 * V04_BWD_TILE_ELEMS);
            AscendC::DataCopy(halo_g[slot_halo_off], halo_ub, V04_BWD_HALO_TOTAL_ELEMS);
            AscendC::PipeBarrier<PIPE_ALL>();
            continue;
        }

        const int32_t tm_base = tid * V04_BWD_TILE_META_STRIDE;
        const int32_t level = tmeta_g.GetValue(tm_base + 0);
        const int32_t tx = tmeta_g.GetValue(tm_base + 1);
        const int32_t ty = tmeta_g.GetValue(tm_base + 2);
        const int32_t tw = tmeta_g.GetValue(tm_base + 3);
        const int32_t th = tmeta_g.GetValue(tm_base + 4);
        const int32_t H = l_h[level];
        const int32_t W = l_w[level];
        const int32_t x_start = tx * V04_BWD_TILE_INTERIOR;
        const int32_t y_start = ty * V04_BWD_TILE_INTERIOR;
        const float fW = static_cast<float>(W);
        const float fH = static_cast<float>(H);

        if (tid != cached_tid) {
            AscendC::DataCopy(tex_ub, swz_g[tid * V04_BWD_TILE_TOTAL_ELEMS], V04_BWD_TILE_TOTAL_ELEMS);
            cached_tid = tid;
        }
        AscendC::Duplicate<float>(lgrad_ub, 0.0f, V04_BWD_TILE_TOTAL_ELEMS);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (uint32_t b = beg; b < end; b += static_cast<uint32_t>(V04_BWD_BATCH)) {
            const uint32_t b_cnt = (b + static_cast<uint32_t>(V04_BWD_BATCH) <= end)
                ? static_cast<uint32_t>(V04_BWD_BATCH)
                : (end - b);
            copy_params.blockLen = b_cnt * static_cast<uint32_t>(sizeof(uint32_t));
            AscendC::DataCopyPad(ent_ub, bin_g[b], copy_params, pad_u32);
            AscendC::DataCopyPad(u_ub, cu_g[b], copy_params, pad_f32);
            AscendC::DataCopyPad(v_ub, cv_g[b], copy_params, pad_f32);
            AscendC::DataCopyPad(lod_ub, clod_g[b], copy_params, pad_f32);
            if (use_pregather_go != 0) {
                go_params.blockLen = b_cnt * 4u * static_cast<uint32_t>(sizeof(float));
                AscendC::DataCopyPad(go_ub, cgo_g[static_cast<uint64_t>(b) * 4ull], go_params, pad_f32);
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            for (uint32_t i = 0; i < b_cnt; ++i) {
                const int32_t ki = static_cast<int32_t>(i);
                const uint32_t packed = ent_ub.GetValue(ki);
                const uint32_t which = (packed >> 31) & 1u;

                const float lod = lod_ub.GetValue(ki);
                const float eff = (lod < 0.0f) ? 0.0f : ((lod > last_level) ? last_level : lod);
                int32_t l0 = v04_bwd_floor_f32(eff);
                if (l0 < 0) l0 = 0;
                if (l0 > levels - 1) l0 = levels - 1;
                const float t = eff - static_cast<float>(l0);
                const float lw = (which == 0u) ? (1.0f - t) : t;
                const bool lod_active = (with_lod != 0) && (lod >= 0.0f) && (lod < last_level);

                const float cx = u_ub.GetValue(ki) * fW - 0.5f;
                const float cy = v_ub.GetValue(ki) * fH - 0.5f;
                const int32_t ix0 = v04_bwd_floor_f32(cx);
                const int32_t iy0 = v04_bwd_floor_f32(cy);
                const float fx = cx - static_cast<float>(ix0);
                const float fy = cy - static_cast<float>(iy0);

                const int32_t x0 = v04_bwd_map_idx(ix0, W, boundary);
                const int32_t x1 = v04_bwd_map_idx(ix0 + 1, W, boundary);
                const int32_t y0 = v04_bwd_map_idx(iy0, H, boundary);
                const int32_t y1 = v04_bwd_map_idx(iy0 + 1, H, boundary);

                const int32_t lx0 = x0 - x_start;
                const int32_t lx1 = (x1 == x0) ? lx0 : (lx0 + 1);
                const int32_t ly0 = y0 - y_start;
                const int32_t ly1 = (y1 == y0) ? ly0 : (ly0 + 1);

                const int32_t o00 = ly0 * V04_BWD_TILE_HALO + lx0;
                const int32_t o10 = ly0 * V04_BWD_TILE_HALO + lx1;
                const int32_t o01 = ly1 * V04_BWD_TILE_HALO + lx0;
                const int32_t o11 = ly1 * V04_BWD_TILE_HALO + lx1;

                const float w00 = (1.0f - fx) * (1.0f - fy);
                const float w10 = fx * (1.0f - fy);
                const float w01 = (1.0f - fx) * fy;
                const float w11 = fx * fy;

                float gos[3];
                if (use_pregather_go != 0) {
                    gos[0] = go_ub.GetValue(ki * 4 + 0);
                    gos[1] = go_ub.GetValue(ki * 4 + 1);
                    gos[2] = go_ub.GetValue(ki * 4 + 2);
                } else {
                    const int32_t s = static_cast<int32_t>(packed & 0x7FFFFFFFu);
                    gos[0] = go_g.GetValue(0 * n + s);
                    gos[1] = go_g.GetValue(1 * n + s);
                    gos[2] = go_g.GetValue(2 * n + s);
                }

                float du = 0.0f;
                float dv = 0.0f;
                float dotb = 0.0f;

                for (int32_t c = 0; c < 3; ++c) {
                    const int32_t c_off = c * V04_BWD_TILE_CHAN_STRIDE;
                    const float t00 = tex_ub.GetValue(c_off + o00);
                    const float t10 = tex_ub.GetValue(c_off + o10);
                    const float t01 = tex_ub.GetValue(c_off + o01);
                    const float t11 = tex_ub.GetValue(c_off + o11);
                    const float go = gos[c];

                    if (lod_active) {
                        dotb += go * (w00 * t00 + w10 * t10 + w01 * t01 + w11 * t11);
                    }
                    if (lw != 0.0f) {
                        const float g = go * lw;
                        du += g * fW * ((1.0f - fy) * (t10 - t00) + fy * (t11 - t01));
                        dv += g * fH * ((1.0f - fx) * (t01 - t00) + fx * (t11 - t10));

                        lgrad_ub.SetValue(c_off + o00, lgrad_ub.GetValue(c_off + o00) + g * w00);
                        lgrad_ub.SetValue(c_off + o10, lgrad_ub.GetValue(c_off + o10) + g * w10);
                        lgrad_ub.SetValue(c_off + o01, lgrad_ub.GetValue(c_off + o01) + g * w01);
                        lgrad_ub.SetValue(c_off + o11, lgrad_ub.GetValue(c_off + o11) + g * w11);
                    }
                }

                out_ub.SetValue(ki * 4 + 0, du);
                out_ub.SetValue(ki * 4 + 1, dv);
                out_ub.SetValue(ki * 4 + 2, dotb);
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

        // Pack interior [3, 32, 32] and 1-texel halo [3, 72] into split slot buffers
        for (int32_t c = 0; c < 3; ++c) {
            const int32_t c_src = c * V04_BWD_TILE_CHAN_STRIDE;
            const int32_t c_int = c * V04_BWD_TILE_ELEMS;
            const int32_t c_halo = c * V04_BWD_HALO_PER_CHAN;
            for (int32_t ly = 0; ly < th; ++ly) {
                for (int32_t lx = 0; lx < tw; ++lx) {
                    dint_ub.SetValue(c_int + ly * V04_BWD_TILE_INTERIOR + lx,
                                     lgrad_ub.GetValue(c_src + ly * V04_BWD_TILE_HALO + lx));
                }
                halo_ub.SetValue(c_halo + ly,
                                 lgrad_ub.GetValue(c_src + ly * V04_BWD_TILE_HALO + tw));
            }
            for (int32_t lx = 0; lx < tw; ++lx) {
                halo_ub.SetValue(c_halo + 32 + lx,
                                 lgrad_ub.GetValue(c_src + th * V04_BWD_TILE_HALO + lx));
            }
            halo_ub.SetValue(c_halo + 64,
                             lgrad_ub.GetValue(c_src + th * V04_BWD_TILE_HALO + tw));
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(dint_g[slot_int_off], dint_ub, 3 * V04_BWD_TILE_ELEMS);
        AscendC::DataCopy(halo_g[slot_halo_off], halo_ub, V04_BWD_HALO_TOTAL_ELEMS);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// ---------------------------------------------------------------------------
// 2. Deterministic Atomic-Free Halo Fold + Unpack to Planar d_levels
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void unpack_and_fold_halo_kernel(
    GM_ADDR level_dims_gm,
    GM_ADDR level_planar_offsets_gm,
    GM_ADDR tile_meta_gm,
    GM_ADDR d_interior_gm,
    GM_ADDR halo_grad_gm,
    GM_ADDR d_levels_gm,
    int32_t levels,
    int32_t total_fine_tiles) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= V04_BWD_CORES || levels <= 0 || levels > V04_BWD_MAX_LEVELS || total_fine_tiles <= 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> out_buf, tmp_int_buf, halo_buf;
    pipe.InitBuffer(out_buf, 3 * V04_BWD_TILE_ELEMS * sizeof(float));     // 12.0 KiB
    pipe.InitBuffer(tmp_int_buf, 3 * V04_BWD_TILE_ELEMS * sizeof(float)); // 12.0 KiB
    pipe.InitBuffer(halo_buf, V04_BWD_HALO_TOTAL_ELEMS * sizeof(float));  // 864 B
    AscendC::LocalTensor<float> out_ub = out_buf.Get<float>();
    AscendC::LocalTensor<float> tmp_int_ub = tmp_int_buf.Get<float>();
    AscendC::LocalTensor<float> halo_ub = halo_buf.Get<float>();

    AscendC::GlobalTensor<float> dint_g, halo_g, dlev_g;
    AscendC::GlobalTensor<int32_t> dims_g, off_g, tmeta_g;
    dint_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_interior_gm));
    halo_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(halo_grad_gm));
    dlev_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_levels_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    off_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_planar_offsets_gm));
    tmeta_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tile_meta_gm));

    int32_t l_h[V04_BWD_MAX_LEVELS];
    int32_t l_w[V04_BWD_MAX_LEVELS];
    int32_t l_off[V04_BWD_MAX_LEVELS];
    for (int32_t l = 0; l < levels; ++l) {
        l_h[l] = dims_g.GetValue(l * 2);
        l_w[l] = dims_g.GetValue(l * 2 + 1);
        l_off[l] = off_g.GetValue(l);
    }

    AscendC::DataCopyExtParams row_params{1, 0, 0, 0, 0};

    for (int32_t tid = cid; tid < total_fine_tiles; tid += static_cast<int32_t>(AscendC::GetBlockNum())) {
        const int32_t tm_base = tid * V04_BWD_TILE_META_STRIDE;
        const int32_t level = tmeta_g.GetValue(tm_base + 0);
        const int32_t tx = tmeta_g.GetValue(tm_base + 1);
        const int32_t ty = tmeta_g.GetValue(tm_base + 2);
        const int32_t tw = tmeta_g.GetValue(tm_base + 3);
        const int32_t th = tmeta_g.GetValue(tm_base + 4);
        const int32_t left_tile = tmeta_g.GetValue(tm_base + 5);
        const int32_t top_tile = tmeta_g.GetValue(tm_base + 6);
        const int32_t topleft_tile = tmeta_g.GetValue(tm_base + 7);
        const int32_t first_slot = tmeta_g.GetValue(tm_base + 8);
        const int32_t split_count = tmeta_g.GetValue(tm_base + 9);

        const int32_t H = l_h[level];
        const int32_t W = l_w[level];
        const int32_t plane = H * W;
        const int32_t level_offset = l_off[level];
        const int32_t x_start = tx * V04_BWD_TILE_INTERIOR;
        const int32_t y_start = ty * V04_BWD_TILE_INTERIOR;

        AscendC::DataCopy(
            out_ub,
            dint_g[static_cast<uint64_t>(first_slot) * static_cast<uint64_t>(3 * V04_BWD_TILE_ELEMS)],
            3 * V04_BWD_TILE_ELEMS);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t sp = 1; sp < split_count; ++sp) {
            AscendC::DataCopy(
                tmp_int_ub,
                dint_g[static_cast<uint64_t>(first_slot + sp) * static_cast<uint64_t>(3 * V04_BWD_TILE_ELEMS)],
                3 * V04_BWD_TILE_ELEMS);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Add(out_ub, out_ub, tmp_int_ub, 3 * V04_BWD_TILE_ELEMS);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        if (left_tile >= 0) {
            const int32_t left_base = left_tile * V04_BWD_TILE_META_STRIDE;
            const int32_t left_first = tmeta_g.GetValue(left_base + 8);
            const int32_t left_splits = tmeta_g.GetValue(left_base + 9);
            for (int32_t sp = 0; sp < left_splits; ++sp) {
                AscendC::DataCopy(
                    halo_ub,
                    halo_g[static_cast<uint64_t>(left_first + sp) * static_cast<uint64_t>(V04_BWD_HALO_TOTAL_ELEMS)],
                    V04_BWD_HALO_TOTAL_ELEMS);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (int32_t c = 0; c < 3; ++c) {
                    const int32_t c_out = c * V04_BWD_TILE_ELEMS;
                    const int32_t c_halo = c * V04_BWD_HALO_PER_CHAN;
                    for (int32_t ly = 0; ly < th; ++ly) {
                        const int32_t idx = c_out + ly * V04_BWD_TILE_INTERIOR;
                        out_ub.SetValue(idx, out_ub.GetValue(idx) + halo_ub.GetValue(c_halo + ly));
                    }
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }

        if (top_tile >= 0) {
            const int32_t top_base = top_tile * V04_BWD_TILE_META_STRIDE;
            const int32_t top_first = tmeta_g.GetValue(top_base + 8);
            const int32_t top_splits = tmeta_g.GetValue(top_base + 9);
            for (int32_t sp = 0; sp < top_splits; ++sp) {
                AscendC::DataCopy(
                    halo_ub,
                    halo_g[static_cast<uint64_t>(top_first + sp) * static_cast<uint64_t>(V04_BWD_HALO_TOTAL_ELEMS)],
                    V04_BWD_HALO_TOTAL_ELEMS);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (int32_t c = 0; c < 3; ++c) {
                    const int32_t c_out = c * V04_BWD_TILE_ELEMS;
                    const int32_t c_halo = c * V04_BWD_HALO_PER_CHAN + 32;
                    for (int32_t lx = 0; lx < tw; ++lx) {
                        const int32_t idx = c_out + lx;
                        out_ub.SetValue(idx, out_ub.GetValue(idx) + halo_ub.GetValue(c_halo + lx));
                    }
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }

        if (topleft_tile >= 0) {
            const int32_t tl_base = topleft_tile * V04_BWD_TILE_META_STRIDE;
            const int32_t tl_first = tmeta_g.GetValue(tl_base + 8);
            const int32_t tl_splits = tmeta_g.GetValue(tl_base + 9);
            for (int32_t sp = 0; sp < tl_splits; ++sp) {
                AscendC::DataCopy(
                    halo_ub,
                    halo_g[static_cast<uint64_t>(tl_first + sp) * static_cast<uint64_t>(V04_BWD_HALO_TOTAL_ELEMS)],
                    V04_BWD_HALO_TOTAL_ELEMS);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (int32_t c = 0; c < 3; ++c) {
                    const int32_t idx = c * V04_BWD_TILE_ELEMS;
                    out_ub.SetValue(idx, out_ub.GetValue(idx) + halo_ub.GetValue(c * V04_BWD_HALO_PER_CHAN + 64));
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }

        row_params.blockLen = static_cast<uint32_t>(tw * static_cast<int32_t>(sizeof(float)));
        for (int32_t c = 0; c < 3; ++c) {
            for (int32_t ly = 0; ly < th; ++ly) {
                const int32_t gm_off = level_offset + c * plane + (y_start + ly) * W + x_start;
                const int32_t ub_off = c * V04_BWD_TILE_ELEMS + ly * V04_BWD_TILE_INTERIOR;
                AscendC::DataCopyPad(dlev_g[gm_off], out_ub[ub_off], row_params);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// ---------------------------------------------------------------------------
// 3. Mode B Backward (UB-resident <= 80 KB) + Final d_uv / d_lod Combine
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void trilinear_v04_bwd_coarse_combine_kernel(
    GM_ADDR coarse_buf_gm,
    GM_ADDR level_dims_gm,
    GM_ADDR level_coarse_offsets_gm,
    GM_ADDR uv_gm,
    GM_ADDR lod_gm,
    GM_ADDR tri_id_gm,
    GM_ADDR grad_out_gm,
    GM_ADDR pixel_to_csr_gm,
    GM_ADDR csr_bwd_gm,
    GM_ADDR partial_coarse_grad_gm,
    GM_ADDR d_uv_gm,
    GM_ADDR d_lod_gm,
    int32_t levels,
    int32_t coarse_start_level,
    int32_t coarse_elements,
    int32_t n,
    uint32_t max_entries,
    int32_t boundary,
    int32_t with_lod) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= V04_BWD_CORES || levels <= 0 || levels > V04_BWD_MAX_LEVELS || n <= 0) {
        return;
    }

    const int32_t coarse_alloc = (coarse_elements > 0) ? coarse_elements : 8;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ctex_buf, cgrad_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tid_buf, u_buf, v_buf, lod_buf, p2c_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> go0_buf, go1_buf, go2_buf, du_buf, dv_buf, dl_buf;
    pipe.InitBuffer(ctex_buf, coarse_alloc * sizeof(float));
    pipe.InitBuffer(cgrad_buf, coarse_alloc * sizeof(float));
    pipe.InitBuffer(tid_buf, V04_BWD_BATCH * sizeof(int32_t));
    pipe.InitBuffer(u_buf, V04_BWD_BATCH * sizeof(float));
    pipe.InitBuffer(v_buf, V04_BWD_BATCH * sizeof(float));
    pipe.InitBuffer(lod_buf, V04_BWD_BATCH * sizeof(float));
    pipe.InitBuffer(p2c_buf, V04_BWD_BATCH * 2 * sizeof(uint32_t));
    pipe.InitBuffer(go0_buf, V04_BWD_BATCH * sizeof(float));
    pipe.InitBuffer(go1_buf, V04_BWD_BATCH * sizeof(float));
    pipe.InitBuffer(go2_buf, V04_BWD_BATCH * sizeof(float));
    pipe.InitBuffer(du_buf, V04_BWD_BATCH * sizeof(float));
    pipe.InitBuffer(dv_buf, V04_BWD_BATCH * sizeof(float));
    pipe.InitBuffer(dl_buf, V04_BWD_BATCH * sizeof(float));

    AscendC::LocalTensor<float> ctex_ub = ctex_buf.Get<float>();
    AscendC::LocalTensor<float> cgrad_ub = cgrad_buf.Get<float>();
    AscendC::LocalTensor<int32_t> tid_ub = tid_buf.Get<int32_t>();
    AscendC::LocalTensor<float> u_ub = u_buf.Get<float>();
    AscendC::LocalTensor<float> v_ub = v_buf.Get<float>();
    AscendC::LocalTensor<float> lod_ub = lod_buf.Get<float>();
    AscendC::LocalTensor<uint32_t> p2c_ub = p2c_buf.Get<uint32_t>();
    AscendC::LocalTensor<float> go0_ub = go0_buf.Get<float>();
    AscendC::LocalTensor<float> go1_ub = go1_buf.Get<float>();
    AscendC::LocalTensor<float> go2_ub = go2_buf.Get<float>();
    AscendC::LocalTensor<float> du_ub = du_buf.Get<float>();
    AscendC::LocalTensor<float> dv_ub = dv_buf.Get<float>();
    AscendC::LocalTensor<float> dl_ub = dl_buf.Get<float>();

    AscendC::GlobalTensor<float> coarse_g, uv_g, lod_g, go_g, csr_g, pcoarse_g, duv_g, dl_g;
    AscendC::GlobalTensor<int32_t> dims_g, coff_g, tid_g;
    AscendC::GlobalTensor<uint32_t> p2c_g;
    coarse_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(coarse_buf_gm));
    uv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uv_gm));
    lod_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lod_gm));
    go_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(grad_out_gm));
    csr_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_bwd_gm));
    pcoarse_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial_coarse_grad_gm));
    duv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_uv_gm));
    dl_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_lod_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    coff_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_coarse_offsets_gm));
    tid_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tri_id_gm));
    p2c_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(pixel_to_csr_gm));

    if (coarse_elements > 0) {
        AscendC::DataCopy(ctex_ub, coarse_g, coarse_elements);
        AscendC::Duplicate<float>(cgrad_ub, 0.0f, coarse_elements);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    int32_t l_h[V04_BWD_MAX_LEVELS];
    int32_t l_w[V04_BWD_MAX_LEVELS];
    int32_t l_coff[V04_BWD_MAX_LEVELS];
    for (int32_t l = 0; l < levels; ++l) {
        l_h[l] = dims_g.GetValue(l * 2);
        l_w[l] = dims_g.GetValue(l * 2 + 1);
        l_coff[l] = coff_g.GetValue(l);
    }

    const float last_level = static_cast<float>(levels - 1);
    const int32_t tiles = (n + V04_BWD_BATCH - 1) / V04_BWD_BATCH;
    AscendC::DataCopyExtParams in_params{1, 0, 0, 0, 0};
    AscendC::DataCopyExtParams p2c_params{1, 0, 0, 0, 0};
    const AscendC::DataCopyPadExtParams<int32_t> pad_i32{false, 0, 0, 0};
    const AscendC::DataCopyPadExtParams<float> pad_f32{false, 0, 0, 0.0f};
    const AscendC::DataCopyPadExtParams<uint32_t> pad_u32{false, 0, 0, 0xFFFFFFFFu};

    for (int32_t tile = cid; tile < tiles; tile += static_cast<int32_t>(AscendC::GetBlockNum())) {
        const int32_t base = tile * V04_BWD_BATCH;
        const int32_t cnt = (base + V04_BWD_BATCH <= n) ? V04_BWD_BATCH : (n - base);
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
                int32_t l0 = v04_bwd_floor_f32(eff);
                if (l0 < 0) l0 = 0;
                if (l0 > levels - 1) l0 = levels - 1;
                const int32_t l1 = (l0 + 1 < levels) ? (l0 + 1) : (levels - 1);
                const float t = eff - static_cast<float>(l0);
                const bool lod_active = (with_lod != 0) && (lod >= 0.0f) && (lod < last_level);
                const bool need_l1 = (l1 != l0) && ((t > 0.0f) || lod_active);
                if (l0 >= coarse_start_level || (need_l1 && l1 >= coarse_start_level)) {
                    any_coarse = true;
                    break;
                }
            }
        }
        if (!any_active) {
            AscendC::Duplicate<float>(du_ub, 0.0f, V04_BWD_BATCH);
            AscendC::Duplicate<float>(dv_ub, 0.0f, V04_BWD_BATCH);
            if (with_lod != 0) {
                AscendC::Duplicate<float>(dl_ub, 0.0f, V04_BWD_BATCH);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(duv_g[base], du_ub, in_params);
            AscendC::DataCopyPad(duv_g[n + base], dv_ub, in_params);
            if (with_lod != 0) {
                AscendC::DataCopyPad(dl_g[base], dl_ub, in_params);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            continue;
        }
        if (any_coarse) {
            AscendC::DataCopyPad(u_ub, uv_g[base], in_params, pad_f32);
            AscendC::DataCopyPad(v_ub, uv_g[n + base], in_params, pad_f32);
            AscendC::DataCopyPad(go0_ub, go_g[0 * n + base], in_params, pad_f32);
            AscendC::DataCopyPad(go1_ub, go_g[1 * n + base], in_params, pad_f32);
            AscendC::DataCopyPad(go2_ub, go_g[2 * n + base], in_params, pad_f32);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        for (int32_t k = 0; k < cnt; ++k) {
            float du_tot = 0.0f;
            float dv_tot = 0.0f;
            float dl_tot = 0.0f;

            if (tid_ub.GetValue(k) > 0) {
                const float lod = lod_ub.GetValue(k);
                const float eff = (lod < 0.0f) ? 0.0f : ((lod > last_level) ? last_level : lod);
                int32_t l0 = v04_bwd_floor_f32(eff);
                if (l0 < 0) l0 = 0;
                if (l0 > levels - 1) l0 = levels - 1;
                const int32_t l1 = (l0 + 1 < levels) ? (l0 + 1) : (levels - 1);
                const float t = eff - static_cast<float>(l0);
                const bool lod_active = (with_lod != 0) && (lod >= 0.0f) && (lod < last_level);
                const bool need_l1 = (l1 != l0) && ((t > 0.0f) || lod_active);

                float dotb0 = 0.0f;
                float dotb1 = 0.0f;

                for (int32_t which = 0; which < 2; ++which) {
                    if (which == 1 && !need_l1) {
                        continue;
                    }
                    const int32_t lv = (which == 0) ? l0 : l1;
                    if (lv >= coarse_start_level) {
                        const float u = u_ub.GetValue(k);
                        const float v = v_ub.GetValue(k);
                        const float gos[3] = {go0_ub.GetValue(k), go1_ub.GetValue(k), go2_ub.GetValue(k)};
                        const int32_t h = l_h[lv];
                        const int32_t w = l_w[lv];
                        const int32_t plane = h * w;
                        const int32_t coff = l_coff[lv];
                        const float lw = (which == 0) ? (1.0f - t) : t;

                        const float cx = u * static_cast<float>(w) - 0.5f;
                        const float cy = v * static_cast<float>(h) - 0.5f;
                        const int32_t ix0 = v04_bwd_floor_f32(cx);
                        const int32_t iy0 = v04_bwd_floor_f32(cy);
                        const float fx = cx - static_cast<float>(ix0);
                        const float fy = cy - static_cast<float>(iy0);

                        const int32_t x0 = v04_bwd_map_idx(ix0, w, boundary);
                        const int32_t x1 = v04_bwd_map_idx(ix0 + 1, w, boundary);
                        const int32_t y0 = v04_bwd_map_idx(iy0, h, boundary);
                        const int32_t y1 = v04_bwd_map_idx(iy0 + 1, h, boundary);

                        const float w00 = (1.0f - fx) * (1.0f - fy);
                        const float w10 = fx * (1.0f - fy);
                        const float w01 = (1.0f - fx) * fy;
                        const float w11 = fx * fy;

                        float dotb = 0.0f;
                        for (int32_t c = 0; c < 3; ++c) {
                            const int32_t cb = coff + c * plane;
                            const int32_t i00 = cb + y0 * w + x0;
                            const int32_t i10 = cb + y0 * w + x1;
                            const int32_t i01 = cb + y1 * w + x0;
                            const int32_t i11 = cb + y1 * w + x1;
                            const float t00 = ctex_ub.GetValue(i00);
                            const float t10 = ctex_ub.GetValue(i10);
                            const float t01 = ctex_ub.GetValue(i01);
                            const float t11 = ctex_ub.GetValue(i11);
                            if (lod_active) {
                                dotb += gos[c] * (w00 * t00 + w10 * t10 + w01 * t01 + w11 * t11);
                            }
                            if (lw != 0.0f) {
                                const float g = gos[c] * lw;
                                du_tot += g * static_cast<float>(w) * ((1.0f - fy) * (t10 - t00) + fy * (t11 - t01));
                                dv_tot += g * static_cast<float>(h) * ((1.0f - fx) * (t01 - t00) + fx * (t11 - t10));

                                cgrad_ub.SetValue(i00, cgrad_ub.GetValue(i00) + g * w00);
                                cgrad_ub.SetValue(i10, cgrad_ub.GetValue(i10) + g * w10);
                                cgrad_ub.SetValue(i01, cgrad_ub.GetValue(i01) + g * w01);
                                cgrad_ub.SetValue(i11, cgrad_ub.GetValue(i11) + g * w11);
                            }
                        }
                        if (which == 0) dotb0 = dotb; else dotb1 = dotb;
                    } else {
                        const uint32_t dst = p2c_ub.GetValue(k * 2 + which);
                        if (dst < max_entries) {
                            const uint64_t off = static_cast<uint64_t>(dst) * 4ull;
                            du_tot += csr_g.GetValue(off + 0ull);
                            dv_tot += csr_g.GetValue(off + 1ull);
                            if (lod_active) {
                                const float db = csr_g.GetValue(off + 2ull);
                                if (which == 0) dotb0 = db; else dotb1 = db;
                            }
                        }
                    }
                }
                if (lod_active) {
                    dl_tot = dotb1 - dotb0;
                }
            }
            du_ub.SetValue(k, du_tot);
            dv_ub.SetValue(k, dv_tot);
            dl_ub.SetValue(k, dl_tot);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::DataCopyPad(duv_g[base], du_ub, in_params);
        AscendC::DataCopyPad(duv_g[n + base], dv_ub, in_params);
        if (with_lod != 0) {
            AscendC::DataCopyPad(dl_g[base], dl_ub, in_params);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    if (coarse_elements > 0) {
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(pcoarse_g[cid * coarse_elements], cgrad_ub, coarse_elements);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// ---------------------------------------------------------------------------
// 4. Deterministic 32-core Reduction of partial_coarse_grad -> planar d_levels
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void reduce_coarse_grad_kernel(
    GM_ADDR partial_coarse_grad_gm,
    GM_ADDR level_dims_gm,
    GM_ADDR level_planar_offsets_gm,
    GM_ADDR level_coarse_offsets_gm,
    GM_ADDR d_levels_gm,
    int32_t levels,
    int32_t coarse_start_level,
    int32_t coarse_elements,
    int32_t active_cores) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= V04_BWD_CORES || coarse_elements <= 0 || coarse_start_level >= levels) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> strip_buf, acc_buf;
    pipe.InitBuffer(strip_buf, V04_BWD_CORES * V04_BWD_REDUCE_CHUNK * sizeof(float));  // 64.0 KiB
    pipe.InitBuffer(acc_buf, V04_BWD_REDUCE_CHUNK * sizeof(float));                   // 2.0 KiB
    AscendC::LocalTensor<float> strip_ub = strip_buf.Get<float>();
    AscendC::LocalTensor<float> acc_ub = acc_buf.Get<float>();

    AscendC::GlobalTensor<float> pcoarse_g, dlev_g;
    AscendC::GlobalTensor<int32_t> dims_g, poff_g, coff_g;
    pcoarse_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial_coarse_grad_gm));
    dlev_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_levels_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    poff_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_planar_offsets_gm));
    coff_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_coarse_offsets_gm));

    const AscendC::DataCopyPadExtParams<float> pad_f32{false, 0, 0, 0.0f};
    AscendC::DataCopyExtParams copy_params{1, 0, 0, 0, 0};
    const int32_t blocks = static_cast<int32_t>(AscendC::GetBlockNum());
    const int32_t reduce_cores = (active_cores < V04_BWD_CORES) ? active_cores : V04_BWD_CORES;

    for (int32_t l = coarse_start_level; l < levels; ++l) {
        const int32_t elems = 3 * dims_g.GetValue(l * 2) * dims_g.GetValue(l * 2 + 1);
        const int32_t p_off = poff_g.GetValue(l);
        const int32_t c_off = coff_g.GetValue(l);

        for (int32_t off = cid * V04_BWD_REDUCE_CHUNK; off < elems; off += blocks * V04_BWD_REDUCE_CHUNK) {
            const int32_t cnt = (off + V04_BWD_REDUCE_CHUNK <= elems) ? V04_BWD_REDUCE_CHUNK : (elems - off);
            copy_params.blockLen = static_cast<uint32_t>(cnt * static_cast<int32_t>(sizeof(float)));

            for (int32_t r = 0; r < reduce_cores; ++r) {
                AscendC::DataCopyPad(strip_ub[r * V04_BWD_REDUCE_CHUNK],
                                     pcoarse_g[r * coarse_elements + c_off + off],
                                     copy_params, pad_f32);
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            for (int32_t i = 0; i < cnt; ++i) {
                float sum = 0.0f;
                for (int32_t r = 0; r < reduce_cores; ++r) {
                    sum += strip_ub.GetValue(r * V04_BWD_REDUCE_CHUNK + i);
                }
                acc_ub.SetValue(i, sum);
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            AscendC::DataCopyPad(dlev_g[p_off + off], acc_ub, copy_params);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

extern "C" void launch_trilinear_v04_bwd_fine(
    void* stream, uint32_t blockDim, uint8_t* swizzled_gm, uint8_t* level_dims_gm,
    uint8_t* tile_meta_gm, uint8_t* task_meta_gm, uint8_t* tile_off_gm, uint8_t* bin_entries_gm,
    uint8_t* csr_u_gm, uint8_t* csr_v_gm, uint8_t* csr_lod_gm, uint8_t* csr_go_gm,
    uint8_t* grad_out_gm, uint8_t* d_interior_gm, uint8_t* halo_grad_gm, uint8_t* csr_bwd_gm,
    int32_t levels, int32_t n, int32_t total_fine_tasks, uint32_t max_entries,
    int32_t boundary, int32_t with_lod, int32_t use_pregather_go) {
    trilinear_v04_bwd_fine_kernel<<<blockDim, nullptr, stream>>>(
        swizzled_gm, level_dims_gm, tile_meta_gm, task_meta_gm, tile_off_gm, bin_entries_gm,
        csr_u_gm, csr_v_gm, csr_lod_gm, csr_go_gm, grad_out_gm, d_interior_gm, halo_grad_gm,
        csr_bwd_gm, levels, n, total_fine_tasks, max_entries, boundary, with_lod, use_pregather_go);
}

extern "C" void launch_unpack_and_fold_halo(
    void* stream, uint32_t blockDim, uint8_t* level_dims_gm, uint8_t* level_planar_offsets_gm,
    uint8_t* tile_meta_gm, uint8_t* d_interior_gm, uint8_t* halo_grad_gm, uint8_t* d_levels_gm,
    int32_t levels, int32_t total_fine_tiles) {
    unpack_and_fold_halo_kernel<<<blockDim, nullptr, stream>>>(
        level_dims_gm, level_planar_offsets_gm, tile_meta_gm, d_interior_gm, halo_grad_gm,
        d_levels_gm, levels, total_fine_tiles);
}

extern "C" void launch_trilinear_v04_bwd_coarse_combine(
    void* stream, uint32_t blockDim, uint8_t* coarse_buf_gm, uint8_t* level_dims_gm,
    uint8_t* level_coarse_offsets_gm, uint8_t* uv_gm, uint8_t* lod_gm, uint8_t* tri_id_gm,
    uint8_t* grad_out_gm, uint8_t* pixel_to_csr_gm, uint8_t* csr_bwd_gm,
    uint8_t* partial_coarse_grad_gm, uint8_t* d_uv_gm, uint8_t* d_lod_gm,
    int32_t levels, int32_t coarse_start_level, int32_t coarse_elements,
    int32_t n, uint32_t max_entries, int32_t boundary, int32_t with_lod) {
    trilinear_v04_bwd_coarse_combine_kernel<<<blockDim, nullptr, stream>>>(
        coarse_buf_gm, level_dims_gm, level_coarse_offsets_gm, uv_gm, lod_gm, tri_id_gm,
        grad_out_gm, pixel_to_csr_gm, csr_bwd_gm, partial_coarse_grad_gm, d_uv_gm, d_lod_gm,
        levels, coarse_start_level, coarse_elements, n, max_entries, boundary, with_lod);
}

extern "C" void launch_reduce_coarse_grad(
    void* stream, uint32_t blockDim, uint8_t* partial_coarse_grad_gm, uint8_t* level_dims_gm,
    uint8_t* level_planar_offsets_gm, uint8_t* level_coarse_offsets_gm, uint8_t* d_levels_gm,
    int32_t levels, int32_t coarse_start_level, int32_t coarse_elements, int32_t active_cores) {
    reduce_coarse_grad_kernel<<<blockDim, nullptr, stream>>>(
        partial_coarse_grad_gm, level_dims_gm, level_planar_offsets_gm, level_coarse_offsets_gm,
        d_levels_gm, levels, coarse_start_level, coarse_elements, active_cores);
}

// Host-side orchestration for v0.4.0 trilinear backward (reuses Postman CSR & swizzled pyramid).
extern "C" void trilinear_v04_backward_do(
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
    uint8_t* grad_out_gm,
    uint8_t* p_tiles_gm,
    uint8_t* counts_gm,
    uint8_t* write_off_gm,
    uint8_t* tile_off_gm,
    uint8_t* meta_gm,
    uint8_t* bin_entries_gm,
    uint8_t* csr_u_gm,
    uint8_t* csr_v_gm,
    uint8_t* csr_lod_gm,
    uint8_t* csr_go_gm,
    uint8_t* pixel_to_csr_gm,
    uint8_t* swizzled_gm,
    uint8_t* coarse_buf_gm,
    uint8_t* csr_bwd_gm,
    uint8_t* d_interior_gm,
    uint8_t* halo_grad_gm,
    uint8_t* partial_coarse_grad_gm,
    uint8_t* d_levels_gm,
    uint8_t* d_uv_gm,
    uint8_t* d_lod_gm,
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
    int32_t with_lod,
    int32_t run_postman,
    int32_t run_pack,
    int32_t use_pregather_go) {
    if (n <= 0) {
        return;
    }
    if (run_postman != 0 && total_fine_tiles > 0) {
        launch_trilinear_postman_count(
            stream, blockDim, level_dims_gm, level_ntx_gm, level_fine_tile_base_gm,
            uv_gm, lod_gm, tri_id_gm, p_tiles_gm, counts_gm,
            levels, coarse_start_level, n, tiles_stride, boundary);
        launch_bin_prefix_sum(
            stream, counts_gm, write_off_gm, tile_off_gm, meta_gm,
            total_fine_tiles, tiles_stride, max_entries);
        for (int32_t pass_idx = 0; pass_idx < scatter_passes; ++pass_idx) {
            const int32_t pass_tile_base = pass_idx * V04_BWD_MAX_TILES_PER_PASS;
            const int32_t rem = total_fine_tiles - pass_tile_base;
            const int32_t pass_tile_count = (rem > V04_BWD_MAX_TILES_PER_PASS)
                ? V04_BWD_MAX_TILES_PER_PASS
                : rem;
            launch_trilinear_postman_scatter(
                stream, blockDim, p_tiles_gm, write_off_gm, uv_gm, lod_gm,
                bin_entries_gm, csr_u_gm, csr_v_gm, csr_lod_gm, pixel_to_csr_gm,
                n, tiles_stride, pass_tile_base, pass_tile_count, pass_idx, max_entries);
        }
    }
    // CSR payload depends only on UV/LOD/tri_id, while the swizzled fine and
    // coarse buffers depend on the current pyramid.  Backward therefore needs
    // a fresh pack even when it legitimately reuses a matching cached CSR.
    if (run_pack != 0) {
        if (total_fine_tiles > 0) {
            launch_pack_swizzled_fine_levels(
                stream, blockDim, pyramid_gm, level_dims_gm, level_planar_offsets_gm,
                tile_meta_gm, swizzled_gm, levels, total_fine_tiles, boundary);
        }
        if (coarse_elements > 0) {
            launch_pack_coarse_levels(
                stream, pyramid_gm, level_dims_gm, level_planar_offsets_gm,
                level_coarse_offsets_gm, coarse_buf_gm, levels, coarse_start_level);
        }
    }

    if (total_fine_tiles > 0) {
        if (use_pregather_go != 0) {
            launch_gather_go_to_csr(
                stream, blockDim, meta_gm, bin_entries_gm, grad_out_gm, csr_go_gm, n, max_entries);
        }
        launch_trilinear_v04_bwd_fine(
            stream, blockDim, swizzled_gm, level_dims_gm, tile_meta_gm, task_meta_gm, tile_off_gm,
            bin_entries_gm, csr_u_gm, csr_v_gm, csr_lod_gm, csr_go_gm, grad_out_gm,
            d_interior_gm, halo_grad_gm, csr_bwd_gm, levels, n, total_fine_tasks,
            max_entries, boundary, with_lod, use_pregather_go);
        launch_unpack_and_fold_halo(
            stream, blockDim, level_dims_gm, level_planar_offsets_gm, tile_meta_gm,
            d_interior_gm, halo_grad_gm, d_levels_gm, levels, total_fine_tiles);
    }

    launch_trilinear_v04_bwd_coarse_combine(
        stream, blockDim, coarse_buf_gm, level_dims_gm, level_coarse_offsets_gm,
        uv_gm, lod_gm, tri_id_gm, grad_out_gm, pixel_to_csr_gm, csr_bwd_gm,
        partial_coarse_grad_gm, d_uv_gm, d_lod_gm,
        levels, coarse_start_level, coarse_elements, n, max_entries, boundary, with_lod);

    if (coarse_elements > 0) {
        const int32_t active_cores = (blockDim < static_cast<uint32_t>(V04_BWD_CORES))
            ? static_cast<int32_t>(blockDim)
            : V04_BWD_CORES;
        launch_reduce_coarse_grad(
            stream, blockDim, partial_coarse_grad_gm, level_dims_gm, level_planar_offsets_gm,
            level_coarse_offsets_gm, d_levels_gm, levels, coarse_start_level, coarse_elements,
            active_cores);
    }
}
