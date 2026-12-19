// Ascend C kernels for ascend-diffrast v0.5.0 Step 1/2:
//   dr.interpolate backward for numTris > 32 via Triangle-Group CSR Reduction.
//
// Zero GM atomics, 100% static shapes for NPUGraph, ignores background
// (tri_id <= 0 or > num_tris) and handles degenerate triangles without NaN/Inf.
#include "kernel_operator.h"

constexpr int32_t IV05_CORES = 32;
constexpr int32_t IV05_BATCH = 256;
constexpr int32_t IV05_TRIS_PER_GROUP = 32;
constexpr int32_t IV05_MAX_GROUPS_PER_BIN_PASS = 8192;
constexpr int32_t IV05_MAX_GROUPS_PER_SCATTER_PASS = 1024;

extern "C" void launch_bin_prefix_sum(
    void* stream, uint8_t* counts_gm, uint8_t* write_off_gm, uint8_t* tile_off_gm,
    uint8_t* meta_gm, int32_t num_tiles, int32_t tiles_stride, uint32_t max_bin_entries);

__aicore__ inline int32_t iv05_p_per_core_aligned(int32_t n) {
    const int32_t blocks = static_cast<int32_t>(AscendC::GetBlockNum());
    const int32_t raw = (n + blocks - 1) / blocks;
    return ((raw + 3) / 4) * 4;
}

// ---------------------------------------------------------------------------
// 1. Multi-pass Triangle-Group Count (<= 8192 groups = 262,144 tris/pass)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void interpolate_v05_group_count_kernel(
    GM_ADDR rast_tri_id_gm,
    GM_ADDR counts_gm,
    int32_t n,
    int32_t num_tris,
    int32_t groups_stride,
    int32_t pass_group_base,
    int32_t pass_group_count) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= IV05_CORES || n <= 0 || pass_group_count <= 0 || pass_group_count > IV05_MAX_GROUPS_PER_BIN_PASS) {
        return;
    }

    const int32_t p_per_core = iv05_p_per_core_aligned(n);
    const int32_t p_start = cid * p_per_core;
    const int32_t p_end = (p_start + p_per_core <= n) ? (p_start + p_per_core) : n;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> hist_buf, tid_buf;
    pipe.InitBuffer(hist_buf, static_cast<uint32_t>(IV05_MAX_GROUPS_PER_BIN_PASS) * sizeof(uint32_t));
    pipe.InitBuffer(tid_buf, IV05_BATCH * sizeof(float));

    AscendC::LocalTensor<uint32_t> hist_ub = hist_buf.Get<uint32_t>();
    AscendC::LocalTensor<float> tid_ub = tid_buf.Get<float>();

    AscendC::Duplicate(hist_ub, static_cast<uint32_t>(0), pass_group_count);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::GlobalTensor<float> tid_g;
    AscendC::GlobalTensor<uint32_t> counts_g;
    tid_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rast_tri_id_gm));
    counts_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(counts_gm));

    const int32_t pass_group_end = pass_group_base + pass_group_count;
    AscendC::DataCopyExtParams cp_in{1, 0, 0, 0, 0};

    for (int32_t p0 = p_start; p0 < p_end; p0 += IV05_BATCH) {
        const int32_t cnt = (p0 + IV05_BATCH <= p_end) ? IV05_BATCH : (p_end - p0);
        cp_in.blockLen = static_cast<uint32_t>(cnt * static_cast<int32_t>(sizeof(float)));
        AscendC::DataCopyPad(tid_ub, tid_g[p0], cp_in, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t k = 0; k < cnt; ++k) {
            const int32_t tid = static_cast<int32_t>(tid_ub.GetValue(k) + 0.5f);
            if (tid >= 1 && tid <= num_tris) {
                const int32_t g = (tid - 1) / IV05_TRIS_PER_GROUP;
                if (g >= pass_group_base && g < pass_group_end) {
                    const int32_t lg = g - pass_group_base;
                    hist_ub.SetValue(lg, hist_ub.GetValue(lg) + 1u);
                }
            }
        }
    }

    AscendC::DataCopyExtParams cp_hist{1, static_cast<uint32_t>(pass_group_count * static_cast<int32_t>(sizeof(uint32_t))), 0, 0, 0};
    AscendC::DataCopyPad(counts_g[cid * groups_stride + pass_group_base], hist_ub, cp_hist);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// ---------------------------------------------------------------------------
// 2. Triangle-Group Scatter into CSR pixel list (32B write-combining)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void interpolate_v05_group_scatter_kernel(
    GM_ADDR rast_tri_id_gm,
    GM_ADDR write_off_gm,
    GM_ADDR csr_pixels_gm,
    int32_t n,
    int32_t num_tris,
    int32_t groups_stride,
    int32_t pass_group_base,
    int32_t pass_group_count,
    uint32_t max_entries) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= IV05_CORES || n <= 0 || pass_group_count <= 0 || pass_group_count > IV05_MAX_GROUPS_PER_SCATTER_PASS) {
        return;
    }

    const int32_t p_per_core = iv05_p_per_core_aligned(n);
    const int32_t p_start = cid * p_per_core;
    const int32_t p_end = (p_start + p_per_core <= n) ? (p_start + p_per_core) : n;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> woff_buf, wc_px_buf, wc_cnt_buf, wc_dst_buf, tid_buf;
    pipe.InitBuffer(woff_buf, static_cast<uint32_t>(IV05_MAX_GROUPS_PER_SCATTER_PASS) * sizeof(uint32_t));
    pipe.InitBuffer(wc_px_buf, static_cast<uint32_t>(IV05_MAX_GROUPS_PER_SCATTER_PASS) * 8u * sizeof(uint32_t));
    pipe.InitBuffer(wc_cnt_buf, static_cast<uint32_t>(IV05_MAX_GROUPS_PER_SCATTER_PASS) * sizeof(uint32_t));
    pipe.InitBuffer(wc_dst_buf, static_cast<uint32_t>(IV05_MAX_GROUPS_PER_SCATTER_PASS) * sizeof(uint32_t));
    pipe.InitBuffer(tid_buf, IV05_BATCH * sizeof(float));

    AscendC::LocalTensor<uint32_t> woff_ub = woff_buf.Get<uint32_t>();
    AscendC::LocalTensor<uint32_t> wc_px = wc_px_buf.Get<uint32_t>();
    AscendC::LocalTensor<uint32_t> wc_cnt = wc_cnt_buf.Get<uint32_t>();
    AscendC::LocalTensor<uint32_t> wc_dst = wc_dst_buf.Get<uint32_t>();
    AscendC::LocalTensor<float> tid_ub = tid_buf.Get<float>();

    AscendC::GlobalTensor<float> tid_g;
    AscendC::GlobalTensor<uint32_t> woff_g, csr_g;
    tid_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rast_tri_id_gm));
    woff_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(write_off_gm));
    csr_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(csr_pixels_gm));

    AscendC::DataCopyExtParams cp_woff{1, static_cast<uint32_t>(pass_group_count * static_cast<int32_t>(sizeof(uint32_t))), 0, 0, 0};
    AscendC::DataCopyPad(woff_ub, woff_g[cid * groups_stride + pass_group_base], cp_woff,
                         AscendC::DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
    AscendC::Duplicate(wc_cnt, static_cast<uint32_t>(0), pass_group_count);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (int32_t lg = 0; lg < pass_group_count; ++lg) {
        wc_dst.SetValue(lg, woff_ub.GetValue(lg));
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    const int32_t pass_group_end = pass_group_base + pass_group_count;
    AscendC::DataCopyExtParams cp_in{1, 0, 0, 0, 0};
    AscendC::DataCopyExtParams cp_burst{1, 32u, 0, 0, 0};

    for (int32_t p0 = p_start; p0 < p_end; p0 += IV05_BATCH) {
        const int32_t cnt = (p0 + IV05_BATCH <= p_end) ? IV05_BATCH : (p_end - p0);
        cp_in.blockLen = static_cast<uint32_t>(cnt * static_cast<int32_t>(sizeof(float)));
        AscendC::DataCopyPad(tid_ub, tid_g[p0], cp_in, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t k = 0; k < cnt; ++k) {
            const int32_t tid = static_cast<int32_t>(tid_ub.GetValue(k) + 0.5f);
            if (tid >= 1 && tid <= num_tris) {
                const int32_t g = (tid - 1) / IV05_TRIS_PER_GROUP;
                if (g >= pass_group_base && g < pass_group_end) {
                    const int32_t lg = g - pass_group_base;
                    const uint32_t dst_idx = woff_ub.GetValue(lg);
                    woff_ub.SetValue(lg, dst_idx + 1u);
                    if (dst_idx < max_entries) {
                        const uint32_t cidx = wc_cnt.GetValue(lg);
                        wc_px.SetValue(lg * 8 + static_cast<int32_t>(cidx), static_cast<uint32_t>(p0 + k));
                        if (cidx + 1u == 8u) {
                            const uint32_t base_dst = wc_dst.GetValue(lg);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::DataCopyPad(csr_g[base_dst], wc_px[lg * 8], cp_burst);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            wc_cnt.SetValue(lg, 0u);
                            wc_dst.SetValue(lg, base_dst + 8u);
                        } else {
                            wc_cnt.SetValue(lg, cidx + 1u);
                        }
                    }
                }
            }
        }
    }

    AscendC::DataCopyExtParams cp_tail{1, 0, 0, 0, 0};
    for (int32_t lg = 0; lg < pass_group_count; ++lg) {
        const uint32_t rem = wc_cnt.GetValue(lg);
        if (rem > 0u) {
            const uint32_t base_dst = wc_dst.GetValue(lg);
            if (base_dst < max_entries) {
                const uint32_t avail = max_entries - base_dst;
                const uint32_t nwrite = (rem < avail) ? rem : avail;
                cp_tail.blockLen = nwrite * static_cast<uint32_t>(sizeof(uint32_t));
                AscendC::DataCopyPad(csr_g[base_dst], wc_px[lg * 8], cp_tail);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Per-Group Backward d_attr Accumulation (<= 32 tris/group in UB, 0 GM atomics)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void interpolate_v05_bwd_group_kernel(
    GM_ADDR rast_soa_gm,
    GM_ADDR d_img_soa_gm,
    GM_ADDR tri_attr_gm,
    GM_ADDR group_off_gm,
    GM_ADDR csr_pixels_gm,
    GM_ADDR d_attr_gm,
    int32_t n,
    int32_t num_tris,
    int32_t attr_channels,
    int32_t attr_stride_elems,
    int32_t num_groups) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= IV05_CORES || num_groups <= 0 || n <= 0) {
        return;
    }

    const int32_t group_elems = IV05_TRIS_PER_GROUP * attr_stride_elems;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dattr_buf, csr_buf;
    pipe.InitBuffer(dattr_buf, static_cast<uint32_t>(group_elems) * sizeof(float));
    pipe.InitBuffer(csr_buf, IV05_BATCH * sizeof(uint32_t));

    AscendC::LocalTensor<float> dattr_ub = dattr_buf.Get<float>();
    AscendC::LocalTensor<uint32_t> csr_ub = csr_buf.Get<uint32_t>();

    AscendC::GlobalTensor<float> rast_g, dimg_g, dattr_g;
    AscendC::GlobalTensor<uint32_t> goff_g, csr_g;
    rast_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rast_soa_gm));
    dimg_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_img_soa_gm));
    dattr_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_attr_gm));
    goff_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(group_off_gm));
    csr_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(csr_pixels_gm));

    const int32_t blocks = static_cast<int32_t>(AscendC::GetBlockNum());
    AscendC::DataCopyExtParams cp_csr{1, 0, 0, 0, 0};

    for (int32_t g = cid; g < num_groups; g += blocks) {
        const uint32_t g_beg = goff_g.GetValue(g);
        const uint32_t g_end = goff_g.GetValue(g + 1);
        const int32_t tri_base = g * IV05_TRIS_PER_GROUP;
        const int32_t rem_tris = num_tris - tri_base;
        const int32_t local_tris = (rem_tris < IV05_TRIS_PER_GROUP) ? rem_tris : IV05_TRIS_PER_GROUP;
        const int32_t copy_elems = local_tris * attr_stride_elems;

        AscendC::Duplicate(dattr_ub, 0.0f, group_elems);
        AscendC::PipeBarrier<PIPE_ALL>();

        if (g_end > g_beg) {
            for (int32_t idx0 = static_cast<int32_t>(g_beg); idx0 < static_cast<int32_t>(g_end); idx0 += IV05_BATCH) {
                const int32_t cnt = (idx0 + IV05_BATCH <= static_cast<int32_t>(g_end))
                                        ? IV05_BATCH
                                        : (static_cast<int32_t>(g_end) - idx0);
                cp_csr.blockLen = static_cast<uint32_t>(cnt * static_cast<int32_t>(sizeof(uint32_t)));
                AscendC::DataCopyPad(csr_ub, csr_g[idx0], cp_csr, AscendC::DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
                AscendC::PipeBarrier<PIPE_ALL>();

                for (int32_t k = 0; k < cnt; ++k) {
                    const int32_t px = static_cast<int32_t>(csr_ub.GetValue(k));
                    const int32_t tid = static_cast<int32_t>(rast_g.GetValue(static_cast<int64_t>(3) * n + px) + 0.5f);
                    const int32_t lt = (tid - 1) - tri_base;
                    if (lt < 0 || lt >= local_tris) continue;

                    const float u = rast_g.GetValue(px);
                    const float v = rast_g.GetValue(static_cast<int64_t>(n) + px);
                    const float w = 1.0f - u - v;
                    const int32_t l_base = lt * attr_stride_elems;

                    for (int32_t c = 0; c < attr_channels; ++c) {
                        const float g_out = dimg_g.GetValue(static_cast<int64_t>(c) * n + px);
                        const int32_t i0 = l_base + 0 * attr_channels + c;
                        const int32_t i1 = l_base + 1 * attr_channels + c;
                        const int32_t i2 = l_base + 2 * attr_channels + c;
                        dattr_ub.SetValue(i0, dattr_ub.GetValue(i0) + g_out * u);
                        dattr_ub.SetValue(i1, dattr_ub.GetValue(i1) + g_out * v);
                        dattr_ub.SetValue(i2, dattr_ub.GetValue(i2) + g_out * w);
                    }
                }
            }
        }

        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams cp_out{1, static_cast<uint32_t>(copy_elems * static_cast<int32_t>(sizeof(float))), 0, 0, 0};
        AscendC::DataCopyPad(dattr_g[static_cast<int64_t>(tri_base) * attr_stride_elems], dattr_ub, cp_out);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// ---------------------------------------------------------------------------
// 4. Per-Pixel d_u / d_v Backward (100% contiguous MTE3 DataCopyPad, 0 SetValue)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void interpolate_v05_bwd_duv_kernel(
    GM_ADDR rast_soa_gm,
    GM_ADDR d_img_soa_gm,
    GM_ADDR tri_attr_gm,
    GM_ADDR d_rast_uv_gm,
    int32_t n,
    int32_t num_tris,
    int32_t attr_channels,
    int32_t attr_stride_elems) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= IV05_CORES || n <= 0) {
        return;
    }

    const int32_t p_per_core = iv05_p_per_core_aligned(n);
    const int32_t p_start = cid * p_per_core;
    const int32_t p_end = (p_start + p_per_core <= n) ? (p_start + p_per_core) : n;
    if (p_start >= p_end) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tid_buf, du_buf, dv_buf;
    pipe.InitBuffer(tid_buf, IV05_BATCH * sizeof(float));
    pipe.InitBuffer(du_buf, IV05_BATCH * sizeof(float));
    pipe.InitBuffer(dv_buf, IV05_BATCH * sizeof(float));

    AscendC::LocalTensor<float> tid_ub = tid_buf.Get<float>();
    AscendC::LocalTensor<float> du_ub = du_buf.Get<float>();
    AscendC::LocalTensor<float> dv_ub = dv_buf.Get<float>();

    AscendC::GlobalTensor<float> rast_g, dimg_g, attr_g, druv_g;
    rast_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rast_soa_gm));
    dimg_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_img_soa_gm));
    attr_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tri_attr_gm));
    druv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_rast_uv_gm));

    AscendC::DataCopyExtParams cp_f{1, 0, 0, 0, 0};
    for (int32_t p0 = p_start; p0 < p_end; p0 += IV05_BATCH) {
        const int32_t cnt = (p0 + IV05_BATCH <= p_end) ? IV05_BATCH : (p_end - p0);
        cp_f.blockLen = static_cast<uint32_t>(cnt * static_cast<int32_t>(sizeof(float)));
        AscendC::DataCopyPad(tid_ub, rast_g[static_cast<int64_t>(3) * n + p0], cp_f,
                             AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t k = 0; k < cnt; ++k) {
            const int32_t tid = static_cast<int32_t>(tid_ub.GetValue(k) + 0.5f);
            float du = 0.0f;
            float dv = 0.0f;
            if (tid >= 1 && tid <= num_tris) {
                const int32_t px = p0 + k;
                const int64_t attr_base = static_cast<int64_t>(tid - 1) * attr_stride_elems;
                for (int32_t c = 0; c < attr_channels; ++c) {
                    const float g_out = dimg_g.GetValue(static_cast<int64_t>(c) * n + px);
                    const float a0 = attr_g.GetValue(attr_base + 0 * attr_channels + c);
                    const float a1 = attr_g.GetValue(attr_base + 1 * attr_channels + c);
                    const float a2 = attr_g.GetValue(attr_base + 2 * attr_channels + c);
                    du += g_out * (a0 - a2);
                    dv += g_out * (a1 - a2);
                }
            }
            du_ub.SetValue(k, du);
            dv_ub.SetValue(k, dv);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyPad(druv_g[p0], du_ub, cp_f);
        AscendC::DataCopyPad(druv_g[static_cast<int64_t>(n) + p0], dv_ub, cp_f);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void interpolate_v05_bwd_do(
    void* stream,
    uint32_t blockDim,
    uint8_t* rast_soa_gm,
    uint8_t* d_img_soa_gm,
    uint8_t* tri_attr_gm,
    uint8_t* counts_gm,
    uint8_t* write_off_gm,
    uint8_t* group_off_gm,
    uint8_t* prefix_meta_gm,
    uint8_t* csr_pixels_gm,
    uint8_t* d_rast_uv_gm,
    uint8_t* d_attr_gm,
    int32_t H,
    int32_t W,
    int32_t num_tris,
    int32_t attr_channels,
    int32_t attr_stride_elems,
    int32_t num_groups,
    int32_t groups_stride) {
    const int32_t n = H * W;
    uint8_t* rast_tid_gm = rast_soa_gm + static_cast<int64_t>(3) * n * sizeof(float);

    const int32_t num_bin_passes =
        (num_groups + IV05_MAX_GROUPS_PER_BIN_PASS - 1) / IV05_MAX_GROUPS_PER_BIN_PASS;
    for (int32_t bp = 0; bp < num_bin_passes; ++bp) {
        const int32_t g_base = bp * IV05_MAX_GROUPS_PER_BIN_PASS;
        const int32_t g_cnt = (g_base + IV05_MAX_GROUPS_PER_BIN_PASS <= num_groups)
                                  ? IV05_MAX_GROUPS_PER_BIN_PASS
                                  : (num_groups - g_base);
        interpolate_v05_group_count_kernel<<<blockDim, nullptr, stream>>>(
            rast_tid_gm, counts_gm, n, num_tris, groups_stride, g_base, g_cnt);
    }

    launch_bin_prefix_sum(stream, counts_gm, write_off_gm, group_off_gm, prefix_meta_gm,
                          num_groups, groups_stride, static_cast<uint32_t>(n));

    const int32_t num_sc_passes =
        (num_groups + IV05_MAX_GROUPS_PER_SCATTER_PASS - 1) / IV05_MAX_GROUPS_PER_SCATTER_PASS;
    for (int32_t sp = 0; sp < num_sc_passes; ++sp) {
        const int32_t g_base = sp * IV05_MAX_GROUPS_PER_SCATTER_PASS;
        const int32_t g_cnt = (g_base + IV05_MAX_GROUPS_PER_SCATTER_PASS <= num_groups)
                                  ? IV05_MAX_GROUPS_PER_SCATTER_PASS
                                  : (num_groups - g_base);
        interpolate_v05_group_scatter_kernel<<<blockDim, nullptr, stream>>>(
            rast_tid_gm, write_off_gm, csr_pixels_gm, n, num_tris, groups_stride,
            g_base, g_cnt, static_cast<uint32_t>(n));
    }

    interpolate_v05_bwd_group_kernel<<<blockDim, nullptr, stream>>>(
        rast_soa_gm, d_img_soa_gm, tri_attr_gm, group_off_gm, csr_pixels_gm,
        d_attr_gm, n, num_tris, attr_channels, attr_stride_elems, num_groups);

    interpolate_v05_bwd_duv_kernel<<<blockDim, nullptr, stream>>>(
        rast_soa_gm, d_img_soa_gm, tri_attr_gm, d_rast_uv_gm,
        n, num_tris, attr_channels, attr_stride_elems);
}
