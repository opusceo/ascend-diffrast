// Ascend C kernels for ascend-diffrast v0.5.0 Trilinear Backward:
//   - General C-channel SoA textures [C, H, W] (C >= 1)
//   - Atomic-free split-tile accumulation + deterministic Halo Fold
//   - Atomic-free Mode B coarse gradient reduction
#include "kernel_operator.h"
#include "trilinear_v05_fraction.h"

constexpr int32_t V05_BWD_CORES = 32;
constexpr int32_t V05_BWD_BATCH = 256;
constexpr int32_t V05_BWD_MAX_LEVELS = 32;
constexpr int32_t V05_BWD_TILE_INTERIOR = 32;
constexpr int32_t V05_BWD_TILE_HALO = 33;
constexpr int32_t V05_BWD_TILE_CHAN_STRIDE = 1096;
constexpr int32_t V05_BWD_HALO_STRIP_PER_CHAN = 72;
constexpr int32_t V05_BWD_TILE_META_STRIDE = 10;
constexpr int32_t V05_BWD_TASK_META_STRIDE = 4;

__aicore__ inline int32_t v05_bwd_floor_f32(float x) {
    int32_t i = static_cast<int32_t>(x);
    if (static_cast<float>(i) > x) {
        --i;
    }
    return i;
}

__aicore__ inline int32_t v05_bwd_map_idx(int32_t i, int32_t n, int32_t boundary) {
    if (boundary == 0) {
        const int32_t r = i % n;
        return (r < 0) ? (r + n) : r;
    }
    return (i < 0) ? 0 : (i >= n ? (n - 1) : i);
}

__aicore__ inline int32_t v05_bwd_p_per_core_aligned(int32_t n) {
    const int32_t blocks = static_cast<int32_t>(AscendC::GetBlockNum());
    const int32_t raw = (n + blocks - 1) / blocks;
    return ((raw + 3) / 4) * 4;
}

// ---------------------------------------------------------------------------
// 1. Mode A Backward Fine (general C channels, atomic-free split slots)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void trilinear_v05_bwd_fine_kernel(
    GM_ADDR swizzled_gm,
    GM_ADDR level_dims_gm,
    GM_ADDR tile_meta_gm,
    GM_ADDR task_meta_gm,
    GM_ADDR tile_off_gm,
    GM_ADDR bin_entries_gm,
    GM_ADDR csr_u_gm,
    GM_ADDR csr_v_gm,
    GM_ADDR csr_lod_gm,
    GM_ADDR grad_out_gm,
    GM_ADDR split_d_interior_gm,
    GM_ADDR halo_grad_gm,
    GM_ADDR slot_bwd_gm,
    int32_t channels,
    int32_t tile_elems,
    int32_t halo_strip_elems,
    int32_t levels,
    int32_t total_tasks,
    int32_t n,
    int32_t max_entries,
    int32_t need_grad_uv,
    int32_t storage_dtype,
    int32_t boundary) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= V05_BWD_CORES || channels < 1 || total_tasks <= 0) {
        return;
    }

    const bool calc_uv = (need_grad_uv != 0);
    const uint32_t tex_buf_elems = calc_uv ? static_cast<uint32_t>(tile_elems) : 8u;
    const uint32_t uv_buf_elems = calc_uv ? static_cast<uint32_t>(V05_BWD_BATCH) : 8u;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tex_buf, dtex_buf, halo_buf, ent_buf, u_buf, v_buf, lod_buf, du_buf, dv_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> px_buf, i00_buf, fx_buf, fy_buf, lw_buf, w00_buf, w10_buf, w01_buf, w11_buf;
    pipe.InitBuffer(tex_buf, tex_buf_elems * sizeof(float));
    pipe.InitBuffer(dtex_buf, static_cast<uint32_t>(tile_elems) * sizeof(float));
    pipe.InitBuffer(halo_buf, static_cast<uint32_t>(halo_strip_elems) * sizeof(float));
    pipe.InitBuffer(ent_buf, V05_BWD_BATCH * sizeof(uint32_t));
    pipe.InitBuffer(u_buf, V05_BWD_BATCH * sizeof(float));
    pipe.InitBuffer(v_buf, V05_BWD_BATCH * sizeof(float));
    pipe.InitBuffer(lod_buf, V05_BWD_BATCH * sizeof(float));
    pipe.InitBuffer(du_buf, uv_buf_elems * sizeof(float));
    pipe.InitBuffer(dv_buf, uv_buf_elems * sizeof(float));
    pipe.InitBuffer(px_buf, V05_BWD_BATCH * sizeof(int32_t));
    pipe.InitBuffer(i00_buf, V05_BWD_BATCH * sizeof(int32_t));
    pipe.InitBuffer(fx_buf, uv_buf_elems * sizeof(float));
    pipe.InitBuffer(fy_buf, uv_buf_elems * sizeof(float));
    pipe.InitBuffer(lw_buf, V05_BWD_BATCH * sizeof(float));
    pipe.InitBuffer(w00_buf, V05_BWD_BATCH * sizeof(float));
    pipe.InitBuffer(w10_buf, V05_BWD_BATCH * sizeof(float));
    pipe.InitBuffer(w01_buf, V05_BWD_BATCH * sizeof(float));
    pipe.InitBuffer(w11_buf, V05_BWD_BATCH * sizeof(float));

    AscendC::LocalTensor<float> tex_ub = tex_buf.Get<float>();
    AscendC::LocalTensor<float> dtex_ub = dtex_buf.Get<float>();
    AscendC::LocalTensor<bfloat16_t> dtex_bf16_ub = dtex_buf.Get<bfloat16_t>();
    AscendC::LocalTensor<half> dtex_fp16_ub = dtex_buf.Get<half>();
    AscendC::LocalTensor<float> halo_ub = halo_buf.Get<float>();
    AscendC::LocalTensor<uint32_t> ent_ub = ent_buf.Get<uint32_t>();
    AscendC::LocalTensor<float> u_ub = u_buf.Get<float>();
    AscendC::LocalTensor<float> v_ub = v_buf.Get<float>();
    AscendC::LocalTensor<float> lod_ub = lod_buf.Get<float>();
    AscendC::LocalTensor<float> du_ub = du_buf.Get<float>();
    AscendC::LocalTensor<float> dv_ub = dv_buf.Get<float>();
    AscendC::LocalTensor<int32_t> px_ub = px_buf.Get<int32_t>();
    AscendC::LocalTensor<int32_t> i00_ub = i00_buf.Get<int32_t>();
    AscendC::LocalTensor<float> fx_ub = fx_buf.Get<float>();
    AscendC::LocalTensor<float> fy_ub = fy_buf.Get<float>();
    AscendC::LocalTensor<float> lw_ub = lw_buf.Get<float>();
    AscendC::LocalTensor<float> w00_ub = w00_buf.Get<float>();
    AscendC::LocalTensor<float> w10_ub = w10_buf.Get<float>();
    AscendC::LocalTensor<float> w01_ub = w01_buf.Get<float>();
    AscendC::LocalTensor<float> w11_ub = w11_buf.Get<float>();

    AscendC::GlobalTensor<float> swiz_g, csr_u_g, csr_v_g, csr_lod_g, gout_g, d_int_g, halo_g, sbwd_g;
    AscendC::GlobalTensor<bfloat16_t> swiz_bf16_g;
    AscendC::GlobalTensor<half> swiz_fp16_g;
    AscendC::GlobalTensor<int32_t> dims_g, tmeta_g, task_g;
    AscendC::GlobalTensor<uint32_t> toff_g, ent_g;
    swiz_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(swizzled_gm));
    swiz_bf16_g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(swizzled_gm));
    swiz_fp16_g.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(swizzled_gm));
    csr_u_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_u_gm));
    csr_v_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_v_gm));
    csr_lod_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(csr_lod_gm));
    gout_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(grad_out_gm));
    d_int_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(split_d_interior_gm));
    halo_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(halo_grad_gm));
    sbwd_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(slot_bwd_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    tmeta_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tile_meta_gm));
    task_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(task_meta_gm));
    toff_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tile_off_gm));
    ent_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(bin_entries_gm));

    const int32_t blocks = static_cast<int32_t>(AscendC::GetBlockNum());
    const float max_lod = static_cast<float>(levels - 1);
    AscendC::DataCopyExtParams cp_tile{1, static_cast<uint32_t>(tile_elems * static_cast<int32_t>(sizeof(float))), 0, 0, 0};
    AscendC::DataCopyExtParams cp_tile16{1, static_cast<uint32_t>(tile_elems * static_cast<int32_t>(sizeof(uint16_t))), 0, 0, 0};
    AscendC::DataCopyExtParams cp_halo{1, static_cast<uint32_t>(halo_strip_elems * static_cast<int32_t>(sizeof(float))), 0, 0, 0};
    AscendC::DataCopyExtParams cp_b{1, 0, 0, 0, 0};

    for (int32_t tk = cid; tk < total_tasks; tk += blocks) {
        const int32_t tid = task_g.GetValue(tk * V05_BWD_TASK_META_STRIDE + 0);
        const int32_t split_idx = task_g.GetValue(tk * V05_BWD_TASK_META_STRIDE + 1);
        const int32_t split_cnt = task_g.GetValue(tk * V05_BWD_TASK_META_STRIDE + 2);
        const int32_t slot_id = task_g.GetValue(tk * V05_BWD_TASK_META_STRIDE + 3);

        const uint32_t t_beg_u = toff_g.GetValue(tid);
        const uint32_t t_end_u = toff_g.GetValue(tid + 1);

        AscendC::Duplicate(dtex_ub, 0.0f, tile_elems);
        AscendC::Duplicate(halo_ub, 0.0f, halo_strip_elems);
        AscendC::PipeBarrier<PIPE_ALL>();

        if (t_end_u > t_beg_u) {
            const int32_t t_len = static_cast<int32_t>(t_end_u - t_beg_u);
            const int32_t s_beg = static_cast<int32_t>(t_beg_u) + (t_len * split_idx) / split_cnt;
            const int32_t s_end = static_cast<int32_t>(t_beg_u) + (t_len * (split_idx + 1)) / split_cnt;

            if (s_end > s_beg) {
                const int32_t mbase = tid * V05_BWD_TILE_META_STRIDE;
                const int32_t lv = tmeta_g.GetValue(mbase + 0);
                const int32_t tx = tmeta_g.GetValue(mbase + 1);
                const int32_t ty = tmeta_g.GetValue(mbase + 2);
                const int32_t tw = tmeta_g.GetValue(mbase + 3);
                const int32_t th = tmeta_g.GetValue(mbase + 4);
                const int32_t lh = dims_g.GetValue(lv * 2 + 0);
                const int32_t lw = dims_g.GetValue(lv * 2 + 1);
                const int32_t x_base = tx * V05_BWD_TILE_INTERIOR;
                const int32_t y_base = ty * V05_BWD_TILE_INTERIOR;

                if (calc_uv) {
                    if (storage_dtype == 1) {
                        AscendC::DataCopyPad(dtex_bf16_ub, swiz_bf16_g[tid * tile_elems], cp_tile16,
                                             AscendC::DataCopyPadExtParams<bfloat16_t>{false, 0, 0, static_cast<bfloat16_t>(0)});
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Cast(tex_ub, dtex_bf16_ub, AscendC::RoundMode::CAST_NONE, tile_elems);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Duplicate(dtex_ub, 0.0f, tile_elems);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    } else if (storage_dtype == 2) {
                        AscendC::DataCopyPad(dtex_fp16_ub, swiz_fp16_g[tid * tile_elems], cp_tile16,
                                             AscendC::DataCopyPadExtParams<half>{false, 0, 0, static_cast<half>(0)});
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Cast(tex_ub, dtex_fp16_ub, AscendC::RoundMode::CAST_NONE, tile_elems);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Duplicate(dtex_ub, 0.0f, tile_elems);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    } else {
                        AscendC::DataCopyPad(tex_ub, swiz_g[tid * tile_elems], cp_tile,
                                             AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                }

                for (int32_t b0 = s_beg; b0 < s_end; b0 += V05_BWD_BATCH) {
                    const int32_t cnt = (b0 + V05_BWD_BATCH <= s_end) ? V05_BWD_BATCH : (s_end - b0);
                    cp_b.blockLen = static_cast<uint32_t>(cnt * static_cast<int32_t>(sizeof(float)));
                    AscendC::DataCopyPad(ent_ub, ent_g[b0], cp_b, AscendC::DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
                    AscendC::DataCopyPad(u_ub, csr_u_g[b0], cp_b, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                    AscendC::DataCopyPad(v_ub, csr_v_g[b0], cp_b, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                    AscendC::DataCopyPad(lod_ub, csr_lod_g[b0], cp_b, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                    AscendC::PipeBarrier<PIPE_ALL>();

                    for (int32_t k = 0; k < cnt; ++k) {
                        const uint32_t packed = ent_ub.GetValue(k);
                        px_ub.SetValue(k, static_cast<int32_t>(packed & 0x7FFFFFFFu));
                        const uint32_t which = (packed >> 31) & 1u;

                        float lf = lod_ub.GetValue(k);
                        if (lf < 0.0f) lf = 0.0f;
                        if (lf > max_lod) lf = max_lod;
                        const int32_t l0 = v05_bwd_floor_f32(lf);
                        const int32_t l1 = (l0 + 1 < levels) ? (l0 + 1) : l0;
                        const float t = lf - static_cast<float>(l0);
                        lw_ub.SetValue(k, (l0 == l1) ? 1.0f : ((which == 0u) ? (1.0f - t) : t));

                        const float sx = u_ub.GetValue(k) * static_cast<float>(lw) - 0.5f;
                        const float sy = v_ub.GetValue(k) * static_cast<float>(lh) - 0.5f;
                        const int32_t ix = v05_base(u_ub.GetValue(k), lw, sx);
                        const int32_t iy = v05_base(v_ub.GetValue(k), lh, sy);
                        const float fx = v05_fraction(u_ub.GetValue(k), lw, ix, sx);
                        const float fy = v05_fraction(v_ub.GetValue(k), lh, iy, sy);
                        const float left_x = v05_complement(u_ub.GetValue(k), lw, ix, sx, fx);
                        const float left_y = v05_complement(v_ub.GetValue(k), lh, iy, sy, fy);
                        const int32_t mx0 = v05_bwd_map_idx(ix, lw, boundary);
                        const int32_t my0 = v05_bwd_map_idx(iy, lh, boundary);
                        const bool same_x = boundary != 0 && mx0 == v05_bwd_map_idx(ix + 1, lw, boundary);
                        const bool same_y = boundary != 0 && my0 == v05_bwd_map_idx(iy + 1, lh, boundary);
                        int32_t lx = mx0 - x_base;
                        int32_t ly = my0 - y_base;
                        if (lx < 0) lx = 0; else if (lx >= V05_BWD_TILE_INTERIOR) lx = V05_BWD_TILE_INTERIOR - 1;
                        if (ly < 0) ly = 0; else if (ly >= V05_BWD_TILE_INTERIOR) ly = V05_BWD_TILE_INTERIOR - 1;
                        // Tile offsets are below 2048; encode coincident clamp neighbors above them.
                        i00_ub.SetValue(k, ly * V05_BWD_TILE_HALO + lx + (same_x ? 2048 : 0) + (same_y ? 4096 : 0));
                        w00_ub.SetValue(k, left_x * left_y);
                        w10_ub.SetValue(k, fx * left_y);
                        w01_ub.SetValue(k, left_x * fy);
                        w11_ub.SetValue(k, fx * fy);
                        if (calc_uv) {
                            fx_ub.SetValue(k, fx);
                            fy_ub.SetValue(k, fy);
                            du_ub.SetValue(k, 0.0f);
                            dv_ub.SetValue(k, 0.0f);
                        }
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();

                    // Channel-outer loop with precomputed (i00, w00..w11) and safe sequential UB scatter
                    for (int32_t c = 0; c < channels; ++c) {
                        const int32_t c_off = c * V05_BWD_TILE_CHAN_STRIDE;
                        const int64_t g_chan_base = static_cast<int64_t>(c) * n;
                        for (int32_t k = 0; k < cnt; ++k) {
                            const int32_t px = px_ub.GetValue(k);
                            const float g_out = gout_g.GetValue(g_chan_base + px);
                            const float g_lv = g_out * lw_ub.GetValue(k);
                            const int32_t packed_idx = i00_ub.GetValue(k);
                            const int32_t i00 = c_off + (packed_idx & 2047);
                            const int32_t dx = (packed_idx & 2048) ? 0 : 1;
                            const int32_t dy = (packed_idx & 4096) ? 0 : V05_BWD_TILE_HALO;
                            const int32_t i10 = i00 + dx;
                            const int32_t i01 = i00 + dy;
                            const int32_t i11 = i01 + dx;

                            if (calc_uv) {
                                const float fx = fx_ub.GetValue(k);
                                const float fy = fy_ub.GetValue(k);
                                const float v00 = tex_ub.GetValue(i00);
                                const float v10 = tex_ub.GetValue(i10);
                                const float v01 = tex_ub.GetValue(i01);
                                const float v11 = tex_ub.GetValue(i11);
                                const float r0 = v00 + fx * (v10 - v00);
                                const float r1 = v01 + fx * (v11 - v01);
                                du_ub.SetValue(k, du_ub.GetValue(k) +
                                    g_lv * ((v10 - v00) * (1.0f - fy) + (v11 - v01) * fy) * static_cast<float>(lw));
                                dv_ub.SetValue(k, dv_ub.GetValue(k) +
                                    g_lv * (r1 - r0) * static_cast<float>(lh));
                            }

                            dtex_ub.SetValue(i00, dtex_ub.GetValue(i00) + g_lv * w00_ub.GetValue(k));
                            dtex_ub.SetValue(i10, dtex_ub.GetValue(i10) + g_lv * w10_ub.GetValue(k));
                            dtex_ub.SetValue(i01, dtex_ub.GetValue(i01) + g_lv * w01_ub.GetValue(k));
                            dtex_ub.SetValue(i11, dtex_ub.GetValue(i11) + g_lv * w11_ub.GetValue(k));
                        }
                    }
                    if (calc_uv) {
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::DataCopyPad(sbwd_g[b0], du_ub, cp_b);
                        AscendC::DataCopyPad(sbwd_g[static_cast<int64_t>(max_entries) + b0], dv_ub, cp_b);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }

                // Extract right/bottom/corner halo strips per channel into halo_ub
                for (int32_t c = 0; c < channels; ++c) {
                    const int32_t c_off = c * V05_BWD_TILE_CHAN_STRIDE;
                    const int32_t h_off = c * V05_BWD_HALO_STRIP_PER_CHAN;
                    for (int32_t ly = 0; ly < th; ++ly) {
                        halo_ub.SetValue(h_off + ly, dtex_ub.GetValue(c_off + ly * V05_BWD_TILE_HALO + tw));
                    }
                    for (int32_t lx = 0; lx < tw; ++lx) {
                        halo_ub.SetValue(h_off + 32 + lx, dtex_ub.GetValue(c_off + th * V05_BWD_TILE_HALO + lx));
                    }
                    halo_ub.SetValue(h_off + 64, dtex_ub.GetValue(c_off + th * V05_BWD_TILE_HALO + tw));
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }

        AscendC::DataCopyPad(d_int_g[static_cast<int64_t>(slot_id) * tile_elems], dtex_ub, cp_tile);
        AscendC::DataCopyPad(halo_g[static_cast<int64_t>(slot_id) * halo_strip_elems], halo_ub, cp_halo);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// ---------------------------------------------------------------------------
// 2. Deterministic Split-Tile + Halo Fold (general C channels, 0 GM atomics)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void unpack_and_fold_halo_v05_kernel(
    GM_ADDR level_dims_gm,
    GM_ADDR level_planar_offsets_gm,
    GM_ADDR tile_meta_gm,
    GM_ADDR split_d_interior_gm,
    GM_ADDR halo_grad_gm,
    GM_ADDR d_pyramid_gm,
    int32_t channels,
    int32_t tile_elems,
    int32_t halo_strip_elems,
    int32_t total_fine_tiles) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= V05_BWD_CORES || channels < 1 || total_fine_tiles <= 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> acc_buf, tmp_buf, h_buf, row_buf;
    pipe.InitBuffer(acc_buf, static_cast<uint32_t>(V05_BWD_TILE_CHAN_STRIDE) * sizeof(float));
    pipe.InitBuffer(tmp_buf, static_cast<uint32_t>(V05_BWD_TILE_CHAN_STRIDE) * sizeof(float));
    pipe.InitBuffer(h_buf, static_cast<uint32_t>(V05_BWD_HALO_STRIP_PER_CHAN) * sizeof(float));
    pipe.InitBuffer(row_buf, 64 * sizeof(float));

    AscendC::LocalTensor<float> acc_ub = acc_buf.Get<float>();
    AscendC::LocalTensor<float> tmp_ub = tmp_buf.Get<float>();
    AscendC::LocalTensor<float> h_ub = h_buf.Get<float>();
    AscendC::LocalTensor<float> row_ub = row_buf.Get<float>();

    AscendC::GlobalTensor<float> d_int_g, halo_g, dpyr_g;
    AscendC::GlobalTensor<int32_t> dims_g, poff_g, tmeta_g;
    d_int_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(split_d_interior_gm));
    halo_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(halo_grad_gm));
    dpyr_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_pyramid_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    poff_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_planar_offsets_gm));
    tmeta_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tile_meta_gm));

    const int32_t blocks = static_cast<int32_t>(AscendC::GetBlockNum());
    AscendC::DataCopyExtParams cp_c{1, static_cast<uint32_t>(V05_BWD_TILE_HALO * V05_BWD_TILE_HALO * sizeof(float)), 0, 0, 0};
    AscendC::DataCopyExtParams cp_h{1, static_cast<uint32_t>(V05_BWD_HALO_STRIP_PER_CHAN * sizeof(float)), 0, 0, 0};
    AscendC::DataCopyExtParams cp_row{1, 0, 0, 0, 0};

    for (int32_t tid = cid; tid < total_fine_tiles; tid += blocks) {
        const int32_t mbase = tid * V05_BWD_TILE_META_STRIDE;
        const int32_t lv = tmeta_g.GetValue(mbase + 0);
        const int32_t tx = tmeta_g.GetValue(mbase + 1);
        const int32_t ty = tmeta_g.GetValue(mbase + 2);
        const int32_t tw = tmeta_g.GetValue(mbase + 3);
        const int32_t th = tmeta_g.GetValue(mbase + 4);
        const int32_t left_tile = tmeta_g.GetValue(mbase + 5);
        const int32_t top_tile = tmeta_g.GetValue(mbase + 6);
        const int32_t tl_tile = tmeta_g.GetValue(mbase + 7);
        const int32_t first_slot = tmeta_g.GetValue(mbase + 8);
        const int32_t split_cnt = tmeta_g.GetValue(mbase + 9);

        const int32_t lh = dims_g.GetValue(lv * 2 + 0);
        const int32_t lw = dims_g.GetValue(lv * 2 + 1);
        const int32_t plane = lh * lw;
        const int32_t p_off = poff_g.GetValue(lv);
        const int32_t x_base = tx * V05_BWD_TILE_INTERIOR;
        const int32_t y_base = ty * V05_BWD_TILE_INTERIOR;

        cp_row.blockLen = static_cast<uint32_t>(tw * static_cast<int32_t>(sizeof(float)));

        for (int32_t c = 0; c < channels; ++c) {
            AscendC::Duplicate(acc_ub, 0.0f, V05_BWD_TILE_CHAN_STRIDE);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (int32_t sp = 0; sp < split_cnt; ++sp) {
                const int64_t s_off = static_cast<int64_t>(first_slot + sp) * tile_elems + c * V05_BWD_TILE_CHAN_STRIDE;
                AscendC::DataCopyPad(tmp_ub, d_int_g[s_off], cp_c, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Add(acc_ub, acc_ub, tmp_ub, V05_BWD_TILE_CHAN_STRIDE);
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            if (left_tile >= 0) {
                const int32_t l_first = tmeta_g.GetValue(left_tile * V05_BWD_TILE_META_STRIDE + 8);
                const int32_t l_splits = tmeta_g.GetValue(left_tile * V05_BWD_TILE_META_STRIDE + 9);
                for (int32_t sp = 0; sp < l_splits; ++sp) {
                    const int64_t h_off = static_cast<int64_t>(l_first + sp) * halo_strip_elems + c * V05_BWD_HALO_STRIP_PER_CHAN;
                    AscendC::DataCopyPad(h_ub, halo_g[h_off], cp_h, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (int32_t ly = 0; ly < th; ++ly) {
                        acc_ub.SetValue(ly * V05_BWD_TILE_HALO + 0,
                                        acc_ub.GetValue(ly * V05_BWD_TILE_HALO + 0) + h_ub.GetValue(ly));
                    }
                }
            }
            if (top_tile >= 0) {
                const int32_t t_first = tmeta_g.GetValue(top_tile * V05_BWD_TILE_META_STRIDE + 8);
                const int32_t t_splits = tmeta_g.GetValue(top_tile * V05_BWD_TILE_META_STRIDE + 9);
                for (int32_t sp = 0; sp < t_splits; ++sp) {
                    const int64_t h_off = static_cast<int64_t>(t_first + sp) * halo_strip_elems + c * V05_BWD_HALO_STRIP_PER_CHAN;
                    AscendC::DataCopyPad(h_ub, halo_g[h_off], cp_h, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (int32_t lx = 0; lx < tw; ++lx) {
                        acc_ub.SetValue(lx, acc_ub.GetValue(lx) + h_ub.GetValue(32 + lx));
                    }
                }
            }
            if (tl_tile >= 0) {
                const int32_t tl_first = tmeta_g.GetValue(tl_tile * V05_BWD_TILE_META_STRIDE + 8);
                const int32_t tl_splits = tmeta_g.GetValue(tl_tile * V05_BWD_TILE_META_STRIDE + 9);
                for (int32_t sp = 0; sp < tl_splits; ++sp) {
                    const int64_t h_off = static_cast<int64_t>(tl_first + sp) * halo_strip_elems + c * V05_BWD_HALO_STRIP_PER_CHAN;
                    AscendC::DataCopyPad(h_ub, halo_g[h_off], cp_h, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                    AscendC::PipeBarrier<PIPE_ALL>();
                    acc_ub.SetValue(0, acc_ub.GetValue(0) + h_ub.GetValue(64));
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            const int32_t chan_base = p_off + c * plane;
            for (int32_t ly = 0; ly < th; ++ly) {
                for (int32_t lx = 0; lx < tw; ++lx) {
                    row_ub.SetValue(lx, acc_ub.GetValue(ly * V05_BWD_TILE_HALO + lx));
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopyPad(dpyr_g[chan_base + (y_base + ly) * lw + x_base], row_ub, cp_row);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Mode B Backward Coarse + Final d_uv / d_lod Combine (general C channels)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void trilinear_v05_bwd_coarse_combine_kernel(
    GM_ADDR coarse_buf_gm,
    GM_ADDR level_dims_gm,
    GM_ADDR level_coarse_offsets_gm,
    GM_ADDR uv_gm,
    GM_ADDR lod_gm,
    GM_ADDR tri_id_gm,
    GM_ADDR pixel_to_csr_gm,
    GM_ADDR slot_fwd_soa_gm,
    GM_ADDR slot_bwd_gm,
    GM_ADDR grad_out_gm,
    GM_ADDR partial_coarse_grad_gm,
    GM_ADDR d_uv_gm,
    GM_ADDR d_lod_gm,
    int32_t channels,
    int32_t levels,
    int32_t coarse_start_level,
    int32_t coarse_elements,
    int32_t n,
    int32_t max_entries,
    int32_t boundary,
    int32_t need_grad_uv) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= V05_BWD_CORES || channels < 1 || n <= 0) {
        return;
    }
    const bool calc_uv = (need_grad_uv != 0);
    if (!calc_uv && (coarse_elements <= 0 || coarse_start_level >= levels)) {
        return;
    }

    const int32_t p_per_core = v05_bwd_p_per_core_aligned(n);
    const int32_t p_start = cid * p_per_core;
    const int32_t p_end = (p_start + p_per_core <= n) ? (p_start + p_per_core) : n;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> c_buf, dc_buf, u_buf, v_buf, lod_buf, tid_buf, p2c_buf, du_buf, dv_buf, dl_buf, gout_buf;
    const int32_t safe_c = (coarse_elements > 0) ? coarse_elements : 8;
    const int32_t safe_c_tex = (calc_uv && coarse_elements > 0) ? coarse_elements : 8;
    const int32_t safe_uv_b = calc_uv ? V05_BWD_BATCH : 8;
    pipe.InitBuffer(c_buf, static_cast<uint32_t>(safe_c_tex) * sizeof(float));
    pipe.InitBuffer(dc_buf, static_cast<uint32_t>(safe_c) * sizeof(float));
    pipe.InitBuffer(u_buf, V05_BWD_BATCH * sizeof(float));
    pipe.InitBuffer(v_buf, V05_BWD_BATCH * sizeof(float));
    pipe.InitBuffer(lod_buf, V05_BWD_BATCH * sizeof(float));
    pipe.InitBuffer(tid_buf, V05_BWD_BATCH * sizeof(float));
    pipe.InitBuffer(p2c_buf, static_cast<uint32_t>(safe_uv_b) * 2u * sizeof(int32_t));
    pipe.InitBuffer(du_buf, static_cast<uint32_t>(safe_uv_b) * sizeof(float));
    pipe.InitBuffer(dv_buf, static_cast<uint32_t>(safe_uv_b) * sizeof(float));
    pipe.InitBuffer(dl_buf, static_cast<uint32_t>(safe_uv_b) * sizeof(float));
    pipe.InitBuffer(gout_buf, V05_BWD_BATCH * sizeof(float));

    AscendC::LocalTensor<float> c_ub = c_buf.Get<float>();
    AscendC::LocalTensor<float> dc_ub = dc_buf.Get<float>();
    AscendC::LocalTensor<float> u_ub = u_buf.Get<float>();
    AscendC::LocalTensor<float> v_ub = v_buf.Get<float>();
    AscendC::LocalTensor<float> lod_ub = lod_buf.Get<float>();
    AscendC::LocalTensor<float> tid_ub = tid_buf.Get<float>();
    AscendC::LocalTensor<int32_t> p2c_ub = p2c_buf.Get<int32_t>();
    AscendC::LocalTensor<float> du_ub = du_buf.Get<float>();
    AscendC::LocalTensor<float> dv_ub = dv_buf.Get<float>();
    AscendC::LocalTensor<float> dl_ub = dl_buf.Get<float>();
    AscendC::LocalTensor<float> gout_ub = gout_buf.Get<float>();

    AscendC::GlobalTensor<float> coarse_g, uv_g, lod_g, tid_g, sfwd_g, sbwd_g, gout_g, pcg_g, duv_g, dlod_g;
    AscendC::GlobalTensor<int32_t> dims_g, coff_g, p2c_g;
    coarse_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(coarse_buf_gm));
    uv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uv_gm));
    lod_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lod_gm));
    tid_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tri_id_gm));
    sfwd_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(slot_fwd_soa_gm));
    sbwd_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(slot_bwd_gm));
    gout_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(grad_out_gm));
    pcg_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial_coarse_grad_gm));
    duv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_uv_gm));
    dlod_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_lod_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    coff_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_coarse_offsets_gm));
    p2c_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pixel_to_csr_gm));

    if (coarse_elements > 0) {
        if (calc_uv) {
            AscendC::DataCopyExtParams cp_c{1, static_cast<uint32_t>(coarse_elements * static_cast<int32_t>(sizeof(float))), 0, 0, 0};
            AscendC::DataCopyPad(c_ub, coarse_g, cp_c, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        }
        AscendC::Duplicate(dc_ub, 0.0f, coarse_elements);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    const float max_lod = static_cast<float>(levels - 1);
    AscendC::DataCopyExtParams cp_f{1, 0, 0, 0, 0};
    AscendC::DataCopyExtParams cp_p{1, 0, 0, 0, 0};

    for (int32_t p0 = p_start; p0 < p_end; p0 += V05_BWD_BATCH) {
        const int32_t cnt = (p0 + V05_BWD_BATCH <= p_end) ? V05_BWD_BATCH : (p_end - p0);
        cp_f.blockLen = static_cast<uint32_t>(cnt * static_cast<int32_t>(sizeof(float)));
        cp_p.blockLen = static_cast<uint32_t>(cnt * 2 * static_cast<int32_t>(sizeof(int32_t)));
        AscendC::DataCopyPad(tid_ub, tid_g[p0], cp_f, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        AscendC::DataCopyPad(lod_ub, lod_g[p0], cp_f, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        if (calc_uv) {
            AscendC::DataCopyPad(p2c_ub, p2c_g[p0 * 2], cp_p, AscendC::DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        bool any_covered = false;
        bool any_coarse = false;
        bool any_active_lod = false;
        for (int32_t k = 0; k < cnt; ++k) {
            float du_t = 0.0f;
            float dv_t = 0.0f;
            if (tid_ub.GetValue(k) > 0.5f) {
                any_covered = true;
                const float raw_lf = lod_ub.GetValue(k);
                float lf = raw_lf;
                if (lf < 0.0f) lf = 0.0f;
                if (lf > max_lod) lf = max_lod;
                const int32_t l0 = v05_bwd_floor_f32(lf);
                const int32_t l1 = (l0 + 1 < levels) ? (l0 + 1) : l0;
                if (calc_uv && raw_lf >= 0.0f && raw_lf < max_lod) any_active_lod = true;
                if (l0 >= coarse_start_level || (l1 != l0 && l1 >= coarse_start_level)) {
                    any_coarse = true;
                }
                if (calc_uv) {
                    if (l0 < coarse_start_level) {
                        const int32_t c0 = p2c_ub.GetValue(k * 2 + 0);
                        if (c0 >= 0) {
                            du_t += sbwd_g.GetValue(c0);
                            dv_t += sbwd_g.GetValue(static_cast<int64_t>(max_entries) + c0);
                        }
                    }
                    if (l1 != l0 && l1 < coarse_start_level) {
                        const int32_t c1 = p2c_ub.GetValue(k * 2 + 1);
                        if (c1 >= 0) {
                            du_t += sbwd_g.GetValue(c1);
                            dv_t += sbwd_g.GetValue(static_cast<int64_t>(max_entries) + c1);
                        }
                    }
                }
            }
            if (calc_uv) {
                du_ub.SetValue(k, du_t);
                dv_ub.SetValue(k, dv_t);
                dl_ub.SetValue(k, 0.0f);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        if (any_covered && (any_coarse || any_active_lod)) {
            if (any_coarse) {
                AscendC::DataCopyPad(u_ub, uv_g[p0], cp_f, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                AscendC::DataCopyPad(v_ub, uv_g[n + p0], cp_f, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            for (int32_t c = 0; c < channels; ++c) {
                AscendC::DataCopyPad(gout_ub, gout_g[static_cast<int64_t>(c) * n + p0], cp_f,
                                     AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                AscendC::PipeBarrier<PIPE_ALL>();

                for (int32_t k = 0; k < cnt; ++k) {
                    if (tid_ub.GetValue(k) <= 0.5f) continue;
                    const float g_out = gout_ub.GetValue(k);
                    const float raw_lf = lod_ub.GetValue(k);
                    float lf = raw_lf;
                    if (lf < 0.0f) lf = 0.0f;
                    if (lf > max_lod) lf = max_lod;
                    const int32_t l0 = v05_bwd_floor_f32(lf);
                    const int32_t l1 = (l0 + 1 < levels) ? (l0 + 1) : l0;
                    const float t = lf - static_cast<float>(l0);
                    const uint32_t active_lod = (calc_uv && raw_lf >= 0.0f && raw_lf < max_lod) ? 1u : 0u;

                    if (active_lod != 0u) {
                        float dl_delta = 0.0f;
                        if (l0 < coarse_start_level) {
                            const int32_t c0 = p2c_ub.GetValue(k * 2 + 0);
                            if (c0 >= 0) dl_delta -= g_out * sfwd_g.GetValue(static_cast<int64_t>(c) * max_entries + c0);
                        }
                        if (l1 < coarse_start_level && l1 != l0) {
                            const int32_t c1 = p2c_ub.GetValue(k * 2 + 1);
                            if (c1 >= 0) dl_delta += g_out * sfwd_g.GetValue(static_cast<int64_t>(c) * max_entries + c1);
                        }
                        if (dl_delta != 0.0f) dl_ub.SetValue(k, dl_ub.GetValue(k) + dl_delta);
                    }

                    if (!any_coarse) continue;
                    const float u = u_ub.GetValue(k);
                    const float v = v_ub.GetValue(k);
                    for (int32_t slot = 0; slot < 2; ++slot) {
                        if (slot == 1 && l1 == l0) continue;
                        const int32_t lv = (slot == 0) ? l0 : l1;
                        if (lv < coarse_start_level) continue;
                        const float lw_weight = (l0 == l1) ? 1.0f : ((slot == 0) ? (1.0f - t) : t);
                        const float lod_sign = (l0 == l1) ? 0.0f : ((slot == 0) ? -1.0f : 1.0f);
                        const int32_t lh = dims_g.GetValue(lv * 2 + 0);
                        const int32_t lw = dims_g.GetValue(lv * 2 + 1);
                        const float sx = u * static_cast<float>(lw) - 0.5f;
                        const float sy = v * static_cast<float>(lh) - 0.5f;
                        const int32_t ix0 = v05_base(u, lw, sx);
                        const int32_t iy0 = v05_base(v, lh, sy);
                        const float fx = v05_fraction(u, lw, ix0, sx);
                        const float fy = v05_fraction(v, lh, iy0, sy);
                        const float left_x = v05_complement(u, lw, ix0, sx, fx);
                        const float left_y = v05_complement(v, lh, iy0, sy, fy);
                        const int32_t x0 = v05_bwd_map_idx(ix0, lw, boundary);
                        const int32_t x1 = v05_bwd_map_idx(ix0 + 1, lw, boundary);
                        const int32_t y0 = v05_bwd_map_idx(iy0, lh, boundary);
                        const int32_t y1 = v05_bwd_map_idx(iy0 + 1, lh, boundary);
                        const float g_lv = g_out * lw_weight;
                        const int32_t c_off = coff_g.GetValue(lv) + c * lh * lw;
                        if (calc_uv) {
                            const float v00 = c_ub.GetValue(c_off + y0 * lw + x0);
                            const float v10 = c_ub.GetValue(c_off + y0 * lw + x1);
                            const float v01 = c_ub.GetValue(c_off + y1 * lw + x0);
                            const float v11 = c_ub.GetValue(c_off + y1 * lw + x1);
                            const float r0 = v00 + fx * (v10 - v00);
                            const float r1 = v01 + fx * (v11 - v01);
                            const float sval = r0 + fy * (r1 - r0);
                            du_ub.SetValue(k, du_ub.GetValue(k) +
                                g_lv * ((v10 - v00) * (1.0f - fy) + (v11 - v01) * fy) * static_cast<float>(lw));
                            dv_ub.SetValue(k, dv_ub.GetValue(k) + g_lv * (r1 - r0) * static_cast<float>(lh));
                            if (active_lod != 0u) dl_ub.SetValue(k, dl_ub.GetValue(k) + g_out * sval * lod_sign);
                        }
                        const float w00 = left_x * left_y;
                        const float w10 = fx * left_y;
                        const float w01 = left_x * fy;
                        const float w11 = fx * fy;
                        dc_ub.SetValue(c_off + y0 * lw + x0, dc_ub.GetValue(c_off + y0 * lw + x0) + g_lv * w00);
                        dc_ub.SetValue(c_off + y0 * lw + x1, dc_ub.GetValue(c_off + y0 * lw + x1) + g_lv * w10);
                        dc_ub.SetValue(c_off + y1 * lw + x0, dc_ub.GetValue(c_off + y1 * lw + x0) + g_lv * w01);
                        dc_ub.SetValue(c_off + y1 * lw + x1, dc_ub.GetValue(c_off + y1 * lw + x1) + g_lv * w11);
                    }
                }
            }
        }
        if (calc_uv) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(duv_g[p0], du_ub, cp_f);
            AscendC::DataCopyPad(duv_g[n + p0], dv_ub, cp_f);
            AscendC::DataCopyPad(dlod_g[p0], dl_ub, cp_f);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    if (coarse_elements > 0) {
        AscendC::DataCopyExtParams cp_c{1, static_cast<uint32_t>(coarse_elements * static_cast<int32_t>(sizeof(float))), 0, 0, 0};
        AscendC::DataCopyPad(pcg_g[static_cast<int64_t>(cid) * coarse_elements], dc_ub, cp_c);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void reduce_coarse_grad_v05_kernel(
    GM_ADDR partial_coarse_grad_gm,
    GM_ADDR level_dims_gm,
    GM_ADDR level_planar_offsets_gm,
    GM_ADDR level_coarse_offsets_gm,
    GM_ADDR d_pyramid_gm,
    int32_t channels,
    int32_t levels,
    int32_t coarse_start_level,
    int32_t coarse_elements) {
    if (AscendC::GetBlockIdx() != 0 || coarse_elements <= 0 || channels < 1) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> acc_buf, tmp_buf;
    pipe.InitBuffer(acc_buf, 1024 * sizeof(float));
    pipe.InitBuffer(tmp_buf, 1024 * sizeof(float));
    AscendC::LocalTensor<float> acc_ub = acc_buf.Get<float>();
    AscendC::LocalTensor<float> tmp_ub = tmp_buf.Get<float>();

    AscendC::GlobalTensor<float> pcg_g, dpyr_g;
    AscendC::GlobalTensor<int32_t> dims_g, poff_g, coff_g;
    pcg_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial_coarse_grad_gm));
    dpyr_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_pyramid_gm));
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
            AscendC::Duplicate(acc_ub, 0.0f, 1024);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (int32_t core = 0; core < V05_BWD_CORES; ++core) {
                AscendC::DataCopyPad(tmp_ub, pcg_g[static_cast<int64_t>(core) * coarse_elements + c_off + off], cp,
                                     AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Add(acc_ub, acc_ub, tmp_ub, 1024);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::DataCopyPad(dpyr_g[p_off + off], acc_ub, cp);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

extern "C" void trilinear_v05_backward_do(
    void* stream,
    uint32_t blockDim,
    uint8_t* swizzled_gm,
    uint8_t* coarse_buf_gm,
    uint8_t* level_dims_gm,
    uint8_t* level_planar_offsets_gm,
    uint8_t* level_coarse_offsets_gm,
    uint8_t* tile_meta_gm,
    uint8_t* task_meta_gm,
    uint8_t* uv_gm,
    uint8_t* lod_gm,
    uint8_t* tri_id_gm,
    uint8_t* tile_off_gm,
    uint8_t* bin_entries_gm,
    uint8_t* csr_u_gm,
    uint8_t* csr_v_gm,
    uint8_t* csr_lod_gm,
    uint8_t* pixel_to_csr_gm,
    uint8_t* slot_fwd_soa_gm,
    uint8_t* slot_bwd_gm,
    uint8_t* grad_out_gm,
    uint8_t* split_d_interior_gm,
    uint8_t* halo_grad_gm,
    uint8_t* partial_coarse_grad_gm,
    uint8_t* d_pyramid_gm,
    uint8_t* d_uv_gm,
    uint8_t* d_lod_gm,
    int32_t channels,
    int32_t tile_elems,
    int32_t halo_strip_elems,
    int32_t levels,
    int32_t coarse_start_level,
    int32_t coarse_elements,
    int32_t total_fine_tiles,
    int32_t total_tasks,
    int32_t n,
    int32_t max_entries,
    int32_t boundary,
    int32_t need_grad_uv,
    int32_t storage_dtype) {
    if (total_tasks > 0) {
        trilinear_v05_bwd_fine_kernel<<<blockDim, nullptr, stream>>>(
            swizzled_gm, level_dims_gm, tile_meta_gm, task_meta_gm, tile_off_gm, bin_entries_gm,
            csr_u_gm, csr_v_gm, csr_lod_gm, grad_out_gm, split_d_interior_gm, halo_grad_gm,
            slot_bwd_gm, channels, tile_elems, halo_strip_elems, levels, total_tasks, n, max_entries,
            need_grad_uv, storage_dtype, boundary);
    }
    if (total_fine_tiles > 0) {
        unpack_and_fold_halo_v05_kernel<<<blockDim, nullptr, stream>>>(
            level_dims_gm, level_planar_offsets_gm, tile_meta_gm, split_d_interior_gm,
            halo_grad_gm, d_pyramid_gm, channels, tile_elems, halo_strip_elems, total_fine_tiles);
    }
    if (need_grad_uv != 0 || (coarse_start_level < levels && coarse_elements > 0)) {
        trilinear_v05_bwd_coarse_combine_kernel<<<blockDim, nullptr, stream>>>(
            coarse_buf_gm, level_dims_gm, level_coarse_offsets_gm, uv_gm, lod_gm, tri_id_gm,
            pixel_to_csr_gm, slot_fwd_soa_gm, slot_bwd_gm, grad_out_gm, partial_coarse_grad_gm,
            d_uv_gm, d_lod_gm, channels, levels, coarse_start_level, coarse_elements,
            n, max_entries, boundary, need_grad_uv);
    }
    if (coarse_start_level < levels && coarse_elements > 0) {
        reduce_coarse_grad_v05_kernel<<<1, nullptr, stream>>>(
            partial_coarse_grad_gm, level_dims_gm, level_planar_offsets_gm,
            level_coarse_offsets_gm, d_pyramid_gm, channels, levels, coarse_start_level, coarse_elements);
    }
}
