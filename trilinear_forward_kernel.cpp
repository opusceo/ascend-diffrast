// V03-NATIVE-03: coverage-aware trilinear forward over a packed FP32 pyramid.
//
// The packed pyramid is produced by the V03-NATIVE-01 level kernels. Level
// dimensions and element offsets are supplied by the host planner; this kernel
// does not build levels and does not allocate.
//
// Contract:
//   * pyramid_gm       [pyramid_elements] FP32 (512B-aligned planar SoA levels)
//   * level_dims_gm    [levels * 2] int32 (h, w per level)
//   * level_offsets_gm [levels] int32 (FP32 element offset per level)
//   * uv_gm            [2, n] FP32 (u row, v row)
//   * lod_gm           [n] FP32
//   * tri_id_gm        [n] int32 (covered iff tri_id > 0)
//   * out_gm           [3, n] FP32 (planar SoA)
//   * boundary         0 = WRAP, 1 = CLAMP
#include "kernel_operator.h"

constexpr int32_t TRI_FWD_CORES = 32;
constexpr int32_t TRI_FWD_BATCH = 256;
constexpr int32_t TRI_FWD_MAX_LEVELS = 32;
// 4 input 1D tiles (tid, u, v, lod) + 3 output planes in UB (7 * 256 * 4 = 7 KB << 256 KB).
static_assert(7 * TRI_FWD_BATCH * sizeof(float) < 256 * 1024, "Forward UB budget");

__aicore__ inline int32_t tri_floor_f32(float x) {
    int32_t i = static_cast<int32_t>(x);
    if (static_cast<float>(i) > x) {
        --i;
    }
    return i;
}

__aicore__ inline int32_t tri_map_idx(int32_t i, int32_t n, int32_t boundary) {
    if (boundary == 0) {
        const int32_t r = i % n;
        return (r < 0) ? (r + n) : r;
    }
    return (i < 0) ? 0 : (i >= n ? (n - 1) : i);
}

__aicore__ inline void tri_bilinear(
    const AscendC::GlobalTensor<float>& pyr,
    int32_t level,
    const int32_t* l_h,
    const int32_t* l_w,
    const int32_t* l_off,
    float u,
    float v,
    int32_t boundary,
    float* b) {
    const int32_t h = l_h[level];
    const int32_t w = l_w[level];
    const int32_t base = l_off[level];
    const int32_t plane = h * w;

    const float cx = u * static_cast<float>(w) - 0.5f;
    const float cy = v * static_cast<float>(h) - 0.5f;
    const int32_t ix0 = tri_floor_f32(cx);
    const int32_t iy0 = tri_floor_f32(cy);
    const float fx = cx - static_cast<float>(ix0);
    const float fy = cy - static_cast<float>(iy0);

    const int32_t x0 = tri_map_idx(ix0, w, boundary);
    const int32_t x1 = tri_map_idx(ix0 + 1, w, boundary);
    const int32_t y0 = tri_map_idx(iy0, h, boundary);
    const int32_t y1 = tri_map_idx(iy0 + 1, h, boundary);

    const int32_t i00 = y0 * w + x0;
    const int32_t i10 = y0 * w + x1;
    const int32_t i01 = y1 * w + x0;
    const int32_t i11 = y1 * w + x1;
    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w10 = fx * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy;
    const float w11 = fx * fy;

    for (int32_t c = 0; c < 3; ++c) {
        const int32_t cb = base + c * plane;
        const float t00 = pyr.GetValue(cb + i00);
        const float t10 = pyr.GetValue(cb + i10);
        const float t01 = pyr.GetValue(cb + i01);
        const float t11 = pyr.GetValue(cb + i11);
        b[c] = w00 * t00 + w10 * t10 + w01 * t01 + w11 * t11;
    }
}

extern "C" __global__ __aicore__ void trilinear_forward_kernel(
    GM_ADDR pyramid_gm,
    GM_ADDR level_dims_gm,
    GM_ADDR level_offsets_gm,
    GM_ADDR uv_gm,
    GM_ADDR lod_gm,
    GM_ADDR tri_id_gm,
    GM_ADDR out_gm,
    int32_t levels,
    int32_t n,
    int32_t boundary,
    GM_ADDR triangles_gm,
    int32_t triangle_count) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= TRI_FWD_CORES || n <= 0 || levels <= 0 || levels > TRI_FWD_MAX_LEVELS) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tid_buf, u_buf, v_buf, lod_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> out0_buf, out1_buf, out2_buf;
    pipe.InitBuffer(tid_buf, TRI_FWD_BATCH * sizeof(int32_t));
    pipe.InitBuffer(u_buf, TRI_FWD_BATCH * sizeof(float));
    pipe.InitBuffer(v_buf, TRI_FWD_BATCH * sizeof(float));
    pipe.InitBuffer(lod_buf, TRI_FWD_BATCH * sizeof(float));
    pipe.InitBuffer(out0_buf, TRI_FWD_BATCH * sizeof(float));
    pipe.InitBuffer(out1_buf, TRI_FWD_BATCH * sizeof(float));
    pipe.InitBuffer(out2_buf, TRI_FWD_BATCH * sizeof(float));
    AscendC::LocalTensor<int32_t> tid_ub = tid_buf.Get<int32_t>();
    AscendC::LocalTensor<float> u_ub = u_buf.Get<float>();
    AscendC::LocalTensor<float> v_ub = v_buf.Get<float>();
    AscendC::LocalTensor<float> lod_ub = lod_buf.Get<float>();
    AscendC::LocalTensor<float> out0_ub = out0_buf.Get<float>();
    AscendC::LocalTensor<float> out1_ub = out1_buf.Get<float>();
    AscendC::LocalTensor<float> out2_ub = out2_buf.Get<float>();

    AscendC::GlobalTensor<float> pyr_g, uv_g, lod_g, out_g, attrs_g;
    AscendC::GlobalTensor<int32_t> tid_g, dims_g, offsets_g;
    pyr_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pyramid_gm));
    uv_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uv_gm));
    lod_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lod_gm));
    attrs_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(triangles_gm));
    tid_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tri_id_gm));
    out_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_gm));
    dims_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_dims_gm));
    offsets_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(level_offsets_gm));

    int32_t l_h[TRI_FWD_MAX_LEVELS];
    int32_t l_w[TRI_FWD_MAX_LEVELS];
    int32_t l_off[TRI_FWD_MAX_LEVELS];
    for (int32_t l = 0; l < levels; ++l) {
        l_h[l] = dims_g.GetValue(l * 2);
        l_w[l] = dims_g.GetValue(l * 2 + 1);
        l_off[l] = offsets_g.GetValue(l);
    }

    const float last_level = static_cast<float>(levels - 1);
    const int32_t tiles = (n + TRI_FWD_BATCH - 1) / TRI_FWD_BATCH;
    AscendC::DataCopyExtParams copy_params{1, 0, 0, 0, 0};
    const AscendC::DataCopyPadExtParams<int32_t> pad_i32{false, 0, 0, 0};
    const AscendC::DataCopyPadExtParams<float> pad_f32{false, 0, 0, 0.0f};

    for (int32_t tile = cid; tile < tiles; tile += static_cast<int32_t>(AscendC::GetBlockNum())) {
        const int32_t base = tile * TRI_FWD_BATCH;
        const int32_t cnt = (base + TRI_FWD_BATCH <= n) ? TRI_FWD_BATCH : (n - base);
        copy_params.blockLen = static_cast<uint32_t>(cnt * static_cast<int32_t>(sizeof(float)));

        AscendC::DataCopyPad(tid_ub, tid_g[base], copy_params, pad_i32);
        AscendC::DataCopyPad(u_ub, uv_g[base], copy_params, pad_f32);
        AscendC::DataCopyPad(v_ub, uv_g[n + base], copy_params, pad_f32);
        AscendC::DataCopyPad(lod_ub, lod_g[base], copy_params, pad_f32);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t k = 0; k < cnt; ++k) {
            const int32_t id = tid_ub.GetValue(k);
            if (id <= 0 || (triangle_count > 0 && id > triangle_count)) {
                out0_ub.SetValue(k, 0.0f);
                out1_ub.SetValue(k, 0.0f);
                out2_ub.SetValue(k, 0.0f);
                continue;
            }
            float u = u_ub.GetValue(k);
            float v = v_ub.GetValue(k);
            if (triangle_count > 0) {
                // In fused mode uv_g stores barycentrics, attrs_g is [T,3,2].
                const int32_t i = (id - 1) * 6;
                const float a = u, b = v, c = 1.0f - (a + b);
                u = a * attrs_g.GetValue(i) + b * attrs_g.GetValue(i + 2) + c * attrs_g.GetValue(i + 4);
                v = a * attrs_g.GetValue(i + 1) + b * attrs_g.GetValue(i + 3) + c * attrs_g.GetValue(i + 5);
            }
            const float lod = lod_ub.GetValue(k);
            const float eff = (lod < 0.0f) ? 0.0f : ((lod > last_level) ? last_level : lod);
            int32_t l0 = tri_floor_f32(eff);
            if (l0 < 0) l0 = 0;
            if (l0 > levels - 1) l0 = levels - 1;
            const int32_t l1 = (l0 + 1 < levels) ? (l0 + 1) : (levels - 1);
            const float t = eff - static_cast<float>(l0);

            float b0[3] = {0.0f, 0.0f, 0.0f};
            tri_bilinear(pyr_g, l0, l_h, l_w, l_off, u, v, boundary, b0);
            if (t > 0.0f && l1 != l0) {
                float b1[3] = {0.0f, 0.0f, 0.0f};
                tri_bilinear(pyr_g, l1, l_h, l_w, l_off, u, v, boundary, b1);
                const float one_m_t = 1.0f - t;
                out0_ub.SetValue(k, one_m_t * b0[0] + t * b1[0]);
                out1_ub.SetValue(k, one_m_t * b0[1] + t * b1[1]);
                out2_ub.SetValue(k, one_m_t * b0[2] + t * b1[2]);
            } else {
                out0_ub.SetValue(k, b0[0]);
                out1_ub.SetValue(k, b0[1]);
                out2_ub.SetValue(k, b0[2]);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::DataCopyPad(out_g[0 * n + base], out0_ub, copy_params);
        AscendC::DataCopyPad(out_g[1 * n + base], out1_ub, copy_params);
        AscendC::DataCopyPad(out_g[2 * n + base], out2_ub, copy_params);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void launch_trilinear_forward(
    void* stream, uint32_t blockDim, uint8_t* pyramid_gm, uint8_t* level_dims_gm,
    uint8_t* level_offsets_gm, uint8_t* uv_gm, uint8_t* lod_gm, uint8_t* tri_id_gm,
    uint8_t* out_gm, int32_t levels, int32_t n, int32_t boundary,
    uint8_t* triangles_gm, int32_t triangle_count) {
    trilinear_forward_kernel<<<blockDim, nullptr, stream>>>(
        pyramid_gm, level_dims_gm, level_offsets_gm, uv_gm, lod_gm, tri_id_gm,
        out_gm, levels, n, boundary, triangles_gm, triangle_count);
}
