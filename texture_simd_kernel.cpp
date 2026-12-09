// Ascend C SIMD bilinear texture sampling kernels (v0.2.0).
// Layout:
//   tex_gm    : [3, Th, Tw] planar SoA FP32
//   uv_gm     : [2, N] planar SoA FP32 (N = H * W, N % 8 == 0)
//   tri_id_gm : [N] int32 (> 0 means covered pixel)
//   out_gm    : [3, N] planar SoA FP32
//
// Backward:
//   grad_uv   : collision-free, 100% vector SIMD write to [2, N]
//   grad_tex  : UB run-length coalescing + SetAtomicAdd<float>() + DataCopyPad to [3, Th, Tw]

#include "kernel_operator.h"

constexpr int32_t TEX_NUM_CORES = 32;
constexpr int32_t TEX_SIMD_TILE = 512;

__aicore__ inline int32_t map_tex_idx(int32_t i, int32_t n, int32_t mode) {
    if (mode == 0) {
        int32_t r = i % n;
        return (r < 0) ? (r + n) : r;
    }
    return (i < 0) ? 0 : (i >= n ? (n - 1) : i);
}

__aicore__ inline void tex_flush_atomic(
    AscendC::GlobalTensor<float>& dtex_g,
    AscendC::LocalTensor<float>& atom_scalar,
    AscendC::DataCopyExtParams& pad_1f,
    int32_t idx,
    float val) {
    if (idx >= 0 && val != 0.0f) {
        atom_scalar.SetValue(0, val);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SetAtomicAdd<float>();
        AscendC::DataCopyPad(dtex_g[idx], atom_scalar, pad_1f);
        AscendC::SetAtomicNone();
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// Forward: tex_gm [3, Th, Tw] SoA, uv_gm [2, N] SoA, tri_id_gm [N] -> out_gm [3, N] SoA
extern "C" __global__ __aicore__ void texture_fwd_simd_kernel(
    GM_ADDR tex_gm,
    GM_ADDR uv_gm,
    GM_ADDR tri_id_gm,
    GM_ADDR out_gm,
    int32_t Th,
    int32_t Tw,
    int32_t N,
    int32_t boundary_mode) {
    int32_t cid = AscendC::GetBlockIdx();
    if (cid >= TEX_NUM_CORES) {
        return;
    }
    int32_t total_tiles = (N + TEX_SIMD_TILE - 1) / TEX_SIMD_TILE;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> u_buf, v_buf, tid_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cx_buf, cy_buf, fx_buf, fy_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ix_buf, iy_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> w00_buf, w10_buf, w01_buf, w11_buf, tmp_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> t00_buf, t10_buf, t01_buf, t11_buf, out_buf;

    const uint32_t sz_f = TEX_SIMD_TILE * sizeof(float);
    pipe.InitBuffer(u_buf, sz_f);
    pipe.InitBuffer(v_buf, sz_f);
    pipe.InitBuffer(tid_buf, sz_f);
    pipe.InitBuffer(cx_buf, sz_f);
    pipe.InitBuffer(cy_buf, sz_f);
    pipe.InitBuffer(fx_buf, sz_f);
    pipe.InitBuffer(fy_buf, sz_f);
    pipe.InitBuffer(ix_buf, sz_f);
    pipe.InitBuffer(iy_buf, sz_f);
    pipe.InitBuffer(w00_buf, sz_f);
    pipe.InitBuffer(w10_buf, sz_f);
    pipe.InitBuffer(w01_buf, sz_f);
    pipe.InitBuffer(w11_buf, sz_f);
    pipe.InitBuffer(tmp_buf, sz_f);
    pipe.InitBuffer(t00_buf, sz_f);
    pipe.InitBuffer(t10_buf, sz_f);
    pipe.InitBuffer(t01_buf, sz_f);
    pipe.InitBuffer(t11_buf, sz_f);
    pipe.InitBuffer(out_buf, sz_f);

    AscendC::LocalTensor<float> u = u_buf.Get<float>();
    AscendC::LocalTensor<float> v = v_buf.Get<float>();
    AscendC::LocalTensor<int32_t> tid = tid_buf.Get<int32_t>();
    AscendC::LocalTensor<float> cx = cx_buf.Get<float>();
    AscendC::LocalTensor<float> cy = cy_buf.Get<float>();
    AscendC::LocalTensor<float> fx = fx_buf.Get<float>();
    AscendC::LocalTensor<float> fy = fy_buf.Get<float>();
    AscendC::LocalTensor<int32_t> ix0 = ix_buf.Get<int32_t>();
    AscendC::LocalTensor<int32_t> iy0 = iy_buf.Get<int32_t>();
    AscendC::LocalTensor<float> w00 = w00_buf.Get<float>();
    AscendC::LocalTensor<float> w10 = w10_buf.Get<float>();
    AscendC::LocalTensor<float> w01 = w01_buf.Get<float>();
    AscendC::LocalTensor<float> w11 = w11_buf.Get<float>();
    AscendC::LocalTensor<float> tmp = tmp_buf.Get<float>();
    AscendC::LocalTensor<float> t00 = t00_buf.Get<float>();
    AscendC::LocalTensor<float> t10 = t10_buf.Get<float>();
    AscendC::LocalTensor<float> t01 = t01_buf.Get<float>();
    AscendC::LocalTensor<float> t11 = t11_buf.Get<float>();
    AscendC::LocalTensor<float> out = out_buf.Get<float>();

    AscendC::GlobalTensor<float> tex_g;
    AscendC::GlobalTensor<float> uv_g;
    AscendC::GlobalTensor<int32_t> tid_g;
    AscendC::GlobalTensor<float> out_g;
    tex_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tex_gm));
    uv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uv_gm));
    tid_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tri_id_gm));
    out_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_gm));

    const int32_t plane_tex = Th * Tw;

    for (int32_t tile = cid; tile < total_tiles; tile += TEX_NUM_CORES) {
        int32_t base = tile * TEX_SIMD_TILE;
        int32_t cnt = (base + TEX_SIMD_TILE <= N) ? TEX_SIMD_TILE : (N - base);
        int32_t cnt_aligned = ((cnt + 7) / 8) * 8;

        AscendC::DataCopy(u, uv_g[base], cnt_aligned);
        AscendC::DataCopy(v, uv_g[N + base], cnt_aligned);
        AscendC::DataCopy(tid, tid_g[base], cnt_aligned);
        AscendC::PipeBarrier<PIPE_ALL>();

        // 1. Vector: cx = u * Tw - 0.5, ix0 = floor(cx), fx = cx - ix0
        AscendC::Muls(cx, u, static_cast<float>(Tw), cnt_aligned);
        AscendC::Adds(cx, cx, -0.5f, cnt_aligned);
        AscendC::Cast(ix0, cx, AscendC::RoundMode::CAST_FLOOR, cnt_aligned);
        AscendC::Cast(tmp, ix0, AscendC::RoundMode::CAST_NONE, cnt_aligned);
        AscendC::Sub(fx, cx, tmp, cnt_aligned);

        AscendC::Muls(cy, v, static_cast<float>(Th), cnt_aligned);
        AscendC::Adds(cy, cy, -0.5f, cnt_aligned);
        AscendC::Cast(iy0, cy, AscendC::RoundMode::CAST_FLOOR, cnt_aligned);
        AscendC::Cast(tmp, iy0, AscendC::RoundMode::CAST_NONE, cnt_aligned);
        AscendC::Sub(fy, cy, tmp, cnt_aligned);

        // 2. Vector: bilinear weights w00..w11
        AscendC::Muls(tmp, fx, -1.0f, cnt_aligned);
        AscendC::Adds(tmp, tmp, 1.0f, cnt_aligned);  // 1 - fx
        AscendC::Muls(cx, fy, -1.0f, cnt_aligned);
        AscendC::Adds(cx, cx, 1.0f, cnt_aligned);    // 1 - fy
        AscendC::Mul(w00, tmp, cx, cnt_aligned);
        AscendC::Mul(w10, fx, cx, cnt_aligned);
        AscendC::Mul(w01, tmp, fy, cnt_aligned);
        AscendC::Mul(w11, fx, fy, cnt_aligned);
        AscendC::PipeBarrier<PIPE_ALL>();

        // 3. Per-channel gather (S-pipe) + Vector blend (V-pipe)
        for (int32_t c = 0; c < 3; ++c) {
            int32_t c_off = c * plane_tex;
            for (int32_t k = 0; k < cnt; ++k) {
                if (tid.GetValue(k) <= 0) {
                    t00.SetValue(k, 0.0f);
                    t10.SetValue(k, 0.0f);
                    t01.SetValue(k, 0.0f);
                    t11.SetValue(k, 0.0f);
                    continue;
                }
                int32_t ix = ix0.GetValue(k);
                int32_t iy = iy0.GetValue(k);
                int32_t x0 = map_tex_idx(ix, Tw, boundary_mode);
                int32_t x1 = map_tex_idx(ix + 1, Tw, boundary_mode);
                int32_t y0 = map_tex_idx(iy, Th, boundary_mode);
                int32_t y1 = map_tex_idx(iy + 1, Th, boundary_mode);

                t00.SetValue(k, tex_g.GetValue(c_off + y0 * Tw + x0));
                t10.SetValue(k, tex_g.GetValue(c_off + y0 * Tw + x1));
                t01.SetValue(k, tex_g.GetValue(c_off + y1 * Tw + x0));
                t11.SetValue(k, tex_g.GetValue(c_off + y1 * Tw + x1));
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            AscendC::Mul(out, w00, t00, cnt_aligned);
            AscendC::Mul(tmp, w10, t10, cnt_aligned);
            AscendC::Add(out, out, tmp, cnt_aligned);
            AscendC::Mul(tmp, w01, t01, cnt_aligned);
            AscendC::Add(out, out, tmp, cnt_aligned);
            AscendC::Mul(tmp, w11, t11, cnt_aligned);
            AscendC::Add(out, out, tmp, cnt_aligned);
            AscendC::PipeBarrier<PIPE_ALL>();

            AscendC::DataCopy(out_g[c * N + base], out, cnt_aligned);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

// Backward: d_out_gm [3, N] SoA -> d_tex_gm [3, Th, Tw] SoA (pre-zeroed), d_uv_gm [2, N] SoA
extern "C" __global__ __aicore__ void texture_bwd_simd_kernel(
    GM_ADDR tex_gm,
    GM_ADDR uv_gm,
    GM_ADDR tri_id_gm,
    GM_ADDR d_out_gm,
    GM_ADDR d_tex_gm,
    GM_ADDR d_uv_gm,
    int32_t Th,
    int32_t Tw,
    int32_t N,
    int32_t boundary_mode) {
    int32_t cid = AscendC::GetBlockIdx();
    if (cid >= TEX_NUM_CORES) {
        return;
    }
    int32_t total_tiles = (N + TEX_SIMD_TILE - 1) / TEX_SIMD_TILE;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> u_buf, v_buf, tid_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cx_buf, cy_buf, fx_buf, fy_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> one_m_fx_buf, one_m_fy_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ix_buf, iy_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> w00_buf, w10_buf, w01_buf, w11_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dout_buf, du_buf, dv_buf, tmp_buf, tmp2_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> t00_buf, t10_buf, t01_buf, t11_buf, atom_buf;

    const uint32_t sz_f = TEX_SIMD_TILE * sizeof(float);
    pipe.InitBuffer(u_buf, sz_f);
    pipe.InitBuffer(v_buf, sz_f);
    pipe.InitBuffer(tid_buf, sz_f);
    pipe.InitBuffer(cx_buf, sz_f);
    pipe.InitBuffer(cy_buf, sz_f);
    pipe.InitBuffer(fx_buf, sz_f);
    pipe.InitBuffer(fy_buf, sz_f);
    pipe.InitBuffer(one_m_fx_buf, sz_f);
    pipe.InitBuffer(one_m_fy_buf, sz_f);
    pipe.InitBuffer(ix_buf, sz_f);
    pipe.InitBuffer(iy_buf, sz_f);
    pipe.InitBuffer(w00_buf, sz_f);
    pipe.InitBuffer(w10_buf, sz_f);
    pipe.InitBuffer(w01_buf, sz_f);
    pipe.InitBuffer(w11_buf, sz_f);
    pipe.InitBuffer(dout_buf, sz_f);
    pipe.InitBuffer(du_buf, sz_f);
    pipe.InitBuffer(dv_buf, sz_f);
    pipe.InitBuffer(tmp_buf, sz_f);
    pipe.InitBuffer(tmp2_buf, sz_f);
    pipe.InitBuffer(t00_buf, sz_f);
    pipe.InitBuffer(t10_buf, sz_f);
    pipe.InitBuffer(t01_buf, sz_f);
    pipe.InitBuffer(t11_buf, sz_f);
    pipe.InitBuffer(atom_buf, 8 * sizeof(float));

    AscendC::LocalTensor<float> u = u_buf.Get<float>();
    AscendC::LocalTensor<float> v = v_buf.Get<float>();
    AscendC::LocalTensor<int32_t> tid = tid_buf.Get<int32_t>();
    AscendC::LocalTensor<float> cx = cx_buf.Get<float>();
    AscendC::LocalTensor<float> cy = cy_buf.Get<float>();
    AscendC::LocalTensor<float> fx = fx_buf.Get<float>();
    AscendC::LocalTensor<float> fy = fy_buf.Get<float>();
    AscendC::LocalTensor<float> one_m_fx = one_m_fx_buf.Get<float>();
    AscendC::LocalTensor<float> one_m_fy = one_m_fy_buf.Get<float>();
    AscendC::LocalTensor<int32_t> ix0 = ix_buf.Get<int32_t>();
    AscendC::LocalTensor<int32_t> iy0 = iy_buf.Get<int32_t>();
    AscendC::LocalTensor<float> w00 = w00_buf.Get<float>();
    AscendC::LocalTensor<float> w10 = w10_buf.Get<float>();
    AscendC::LocalTensor<float> w01 = w01_buf.Get<float>();
    AscendC::LocalTensor<float> w11 = w11_buf.Get<float>();
    AscendC::LocalTensor<float> dout = dout_buf.Get<float>();
    AscendC::LocalTensor<float> du = du_buf.Get<float>();
    AscendC::LocalTensor<float> dv = dv_buf.Get<float>();
    AscendC::LocalTensor<float> tmp = tmp_buf.Get<float>();
    AscendC::LocalTensor<float> tmp2 = tmp2_buf.Get<float>();
    AscendC::LocalTensor<float> t00 = t00_buf.Get<float>();
    AscendC::LocalTensor<float> t10 = t10_buf.Get<float>();
    AscendC::LocalTensor<float> t01 = t01_buf.Get<float>();
    AscendC::LocalTensor<float> t11 = t11_buf.Get<float>();
    AscendC::LocalTensor<float> atom_scalar = atom_buf.Get<float>();

    AscendC::GlobalTensor<float> tex_g;
    AscendC::GlobalTensor<float> uv_g;
    AscendC::GlobalTensor<int32_t> tid_g;
    AscendC::GlobalTensor<float> dout_g;
    AscendC::GlobalTensor<float> dtex_g;
    AscendC::GlobalTensor<float> duv_g;
    tex_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tex_gm));
    uv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uv_gm));
    tid_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tri_id_gm));
    dout_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_out_gm));
    dtex_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_tex_gm));
    duv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_uv_gm));

    const int32_t plane_tex = Th * Tw;
    AscendC::DataCopyExtParams pad_1f{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};

    for (int32_t tile = cid; tile < total_tiles; tile += TEX_NUM_CORES) {
        int32_t base = tile * TEX_SIMD_TILE;
        int32_t cnt = (base + TEX_SIMD_TILE <= N) ? TEX_SIMD_TILE : (N - base);
        int32_t cnt_aligned = ((cnt + 7) / 8) * 8;

        AscendC::DataCopy(u, uv_g[base], cnt_aligned);
        AscendC::DataCopy(v, uv_g[N + base], cnt_aligned);
        AscendC::DataCopy(tid, tid_g[base], cnt_aligned);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Muls(cx, u, static_cast<float>(Tw), cnt_aligned);
        AscendC::Adds(cx, cx, -0.5f, cnt_aligned);
        AscendC::Cast(ix0, cx, AscendC::RoundMode::CAST_FLOOR, cnt_aligned);
        AscendC::Cast(tmp, ix0, AscendC::RoundMode::CAST_NONE, cnt_aligned);
        AscendC::Sub(fx, cx, tmp, cnt_aligned);

        AscendC::Muls(cy, v, static_cast<float>(Th), cnt_aligned);
        AscendC::Adds(cy, cy, -0.5f, cnt_aligned);
        AscendC::Cast(iy0, cy, AscendC::RoundMode::CAST_FLOOR, cnt_aligned);
        AscendC::Cast(tmp, iy0, AscendC::RoundMode::CAST_NONE, cnt_aligned);
        AscendC::Sub(fy, cy, tmp, cnt_aligned);

        AscendC::Muls(one_m_fx, fx, -1.0f, cnt_aligned);
        AscendC::Adds(one_m_fx, one_m_fx, 1.0f, cnt_aligned);
        AscendC::Muls(one_m_fy, fy, -1.0f, cnt_aligned);
        AscendC::Adds(one_m_fy, one_m_fy, 1.0f, cnt_aligned);

        AscendC::Mul(w00, one_m_fx, one_m_fy, cnt_aligned);
        AscendC::Mul(w10, fx, one_m_fy, cnt_aligned);
        AscendC::Mul(w01, one_m_fx, fy, cnt_aligned);
        AscendC::Mul(w11, fx, fy, cnt_aligned);

        AscendC::Duplicate(du, 0.0f, cnt_aligned);
        AscendC::Duplicate(dv, 0.0f, cnt_aligned);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t c = 0; c < 3; ++c) {
            int32_t c_off = c * plane_tex;
            AscendC::DataCopy(dout, dout_g[c * N + base], cnt_aligned);
            AscendC::PipeBarrier<PIPE_ALL>();

            // Gather 4 texels for d_uv + run-length coalesced atomic scatter for d_tex
            int32_t prev_i00 = -1, prev_i10 = -1, prev_i01 = -1, prev_i11 = -1;
            float acc00 = 0.0f, acc10 = 0.0f, acc01 = 0.0f, acc11 = 0.0f;

            for (int32_t k = 0; k < cnt; ++k) {
                if (tid.GetValue(k) <= 0) {
                    t00.SetValue(k, 0.0f);
                    t10.SetValue(k, 0.0f);
                    t01.SetValue(k, 0.0f);
                    t11.SetValue(k, 0.0f);
                    continue;
                }
                int32_t ix = ix0.GetValue(k);
                int32_t iy = iy0.GetValue(k);
                int32_t x0 = map_tex_idx(ix, Tw, boundary_mode);
                int32_t x1 = map_tex_idx(ix + 1, Tw, boundary_mode);
                int32_t y0 = map_tex_idx(iy, Th, boundary_mode);
                int32_t y1 = map_tex_idx(iy + 1, Th, boundary_mode);

                int32_t o00 = c_off + y0 * Tw + x0;
                int32_t o10 = c_off + y0 * Tw + x1;
                int32_t o01 = c_off + y1 * Tw + x0;
                int32_t o11 = c_off + y1 * Tw + x1;

                t00.SetValue(k, tex_g.GetValue(o00));
                t10.SetValue(k, tex_g.GetValue(o10));
                t01.SetValue(k, tex_g.GetValue(o01));
                t11.SetValue(k, tex_g.GetValue(o11));

                float g = dout.GetValue(k);
                float g00 = g * w00.GetValue(k);
                float g10 = g * w10.GetValue(k);
                float g01 = g * w01.GetValue(k);
                float g11 = g * w11.GetValue(k);

                if (o00 == prev_i00) { acc00 += g00; } else { tex_flush_atomic(dtex_g, atom_scalar, pad_1f, prev_i00, acc00); prev_i00 = o00; acc00 = g00; }
                if (o10 == prev_i10) { acc10 += g10; } else { tex_flush_atomic(dtex_g, atom_scalar, pad_1f, prev_i10, acc10); prev_i10 = o10; acc10 = g10; }
                if (o01 == prev_i01) { acc01 += g01; } else { tex_flush_atomic(dtex_g, atom_scalar, pad_1f, prev_i01, acc01); prev_i01 = o01; acc01 = g01; }
                if (o11 == prev_i11) { acc11 += g11; } else { tex_flush_atomic(dtex_g, atom_scalar, pad_1f, prev_i11, acc11); prev_i11 = o11; acc11 = g11; }
            }
            tex_flush_atomic(dtex_g, atom_scalar, pad_1f, prev_i00, acc00);
            tex_flush_atomic(dtex_g, atom_scalar, pad_1f, prev_i10, acc10);
            tex_flush_atomic(dtex_g, atom_scalar, pad_1f, prev_i01, acc01);
            tex_flush_atomic(dtex_g, atom_scalar, pad_1f, prev_i11, acc11);
            AscendC::PipeBarrier<PIPE_ALL>();

            // Vectorized d_u += dout * Tw * ((1 - fy)*(t10 - t00) + fy*(t11 - t01))
            AscendC::Sub(tmp, t10, t00, cnt_aligned);
            AscendC::Mul(tmp, tmp, one_m_fy, cnt_aligned);
            AscendC::Sub(tmp2, t11, t01, cnt_aligned);
            AscendC::Mul(tmp2, tmp2, fy, cnt_aligned);
            AscendC::Add(tmp, tmp, tmp2, cnt_aligned);
            AscendC::Mul(tmp, tmp, dout, cnt_aligned);
            AscendC::Muls(tmp, tmp, static_cast<float>(Tw), cnt_aligned);
            AscendC::Add(du, du, tmp, cnt_aligned);

            // Vectorized d_v += dout * Th * ((1 - fx)*(t01 - t00) + fx*(t11 - t10))
            AscendC::Sub(tmp, t01, t00, cnt_aligned);
            AscendC::Mul(tmp, tmp, one_m_fx, cnt_aligned);
            AscendC::Sub(tmp2, t11, t10, cnt_aligned);
            AscendC::Mul(tmp2, tmp2, fx, cnt_aligned);
            AscendC::Add(tmp, tmp, tmp2, cnt_aligned);
            AscendC::Mul(tmp, tmp, dout, cnt_aligned);
            AscendC::Muls(tmp, tmp, static_cast<float>(Th), cnt_aligned);
            AscendC::Add(dv, dv, tmp, cnt_aligned);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        // Mask uncovered pixels (tid <= 0) to exact 0.0f
        for (int32_t k = 0; k < cnt; ++k) {
            if (tid.GetValue(k) <= 0) {
                du.SetValue(k, 0.0f);
                dv.SetValue(k, 0.0f);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::DataCopy(duv_g[0 * N + base], du, cnt_aligned);
        AscendC::DataCopy(duv_g[1 * N + base], dv, cnt_aligned);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void launch_texture_fwd_simd(
    void* stream,
    uint32_t blockDim,
    uint8_t* tex_gm,
    uint8_t* uv_gm,
    uint8_t* tri_id_gm,
    uint8_t* out_gm,
    int32_t Th,
    int32_t Tw,
    int32_t N,
    int32_t boundary_mode) {
    texture_fwd_simd_kernel<<<blockDim, nullptr, stream>>>(
        tex_gm, uv_gm, tri_id_gm, out_gm, Th, Tw, N, boundary_mode);
}

extern "C" void launch_texture_bwd_simd(
    void* stream,
    uint32_t blockDim,
    uint8_t* tex_gm,
    uint8_t* uv_gm,
    uint8_t* tri_id_gm,
    uint8_t* d_out_gm,
    uint8_t* d_tex_gm,
    uint8_t* d_uv_gm,
    int32_t Th,
    int32_t Tw,
    int32_t N,
    int32_t boundary_mode) {
    texture_bwd_simd_kernel<<<blockDim, nullptr, stream>>>(
        tex_gm, uv_gm, tri_id_gm, d_out_gm, d_tex_gm, d_uv_gm, Th, Tw, N, boundary_mode);
}
