// V03 experimental area-weighted NPOT mipmap forward, one level.
//
// Two deliberately separate Ascend C passes:
//   horizontal: [3, H, W]  -> workspace [3, H, OW] using compact width taps
//   vertical:   [3, H, OW] -> output    [3, OH, OW] using compact height taps
//
// The host planner (mipmap_plan.h) constructs exact integer area weights. The
// kernels only divide the numerator by the input dimension; they never rebuild
// the rational from rounded endpoints. Taps are read from GM, input spans and
// output tiles use DataCopyPad so odd widths, height/width 1 and incomplete
// tiles do not read or write outside the logical tensors.
//
// This is a correctness-first version. It is not a fused kernel and it has not
// been benchmarked on an NPU in this stage.

#include "kernel_operator.h"

constexpr int32_t MIP_NUM_CORES = 32;
constexpr int32_t MIP_MAX_TAPS = 3;
constexpr int32_t MIP_H_TILE = 256;                          // output texels per horizontal chunk
constexpr int32_t MIP_H_SPAN = 2 * MIP_H_TILE + 8;           // at most two input texels per output
constexpr int32_t MIP_V_TILE = 512;                          // width texels per vertical chunk

// Horizontal reduction of the width axis:
//   in_gm     [3, H, W]  FP32
//   out_gm    [3, H, OW] FP32 (workspace)
//   first_gm  [OW]       int32
//   num_gm    [OW * 3]   uint32
//   count_gm  [OW]       uint32
//   den                  W
extern "C" __global__ __aicore__ void mipmap_horizontal_area_kernel(
    GM_ADDR in_gm,
    GM_ADDR out_gm,
    GM_ADDR first_gm,
    GM_ADDR num_gm,
    GM_ADDR count_gm,
    int32_t H,
    int32_t W,
    int32_t OW,
    uint32_t den,
    int32_t C) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= MIP_NUM_CORES) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> in_buf, out_buf;
    pipe.InitBuffer(in_buf, MIP_H_SPAN * sizeof(float));
    pipe.InitBuffer(out_buf, MIP_H_TILE * sizeof(float));

    AscendC::LocalTensor<float> in_ub = in_buf.Get<float>();
    AscendC::LocalTensor<float> out_ub = out_buf.Get<float>();

    AscendC::GlobalTensor<float> in_g;
    AscendC::GlobalTensor<float> out_g;
    AscendC::GlobalTensor<int32_t> first_g;
    AscendC::GlobalTensor<uint32_t> num_g;
    AscendC::GlobalTensor<uint32_t> count_g;
    in_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in_gm));
    out_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_gm));
    first_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(first_gm));
    num_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(num_gm));
    count_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(count_gm));

    const float inv_den = 1.0f / static_cast<float>(static_cast<int32_t>(den));
    const int32_t total_lines = C * H;
    AscendC::DataCopyExtParams copy_params{1, 0, 0, 0, 0};

    for (int32_t line = cid; line < total_lines; line += static_cast<int32_t>(AscendC::GetBlockNum())) {
        const int32_t in_base = line * W;
        const int32_t out_base = line * OW;

        for (int32_t j0 = 0; j0 < OW; j0 += MIP_H_TILE) {
            const int32_t j1 = (j0 + MIP_H_TILE <= OW) ? (j0 + MIP_H_TILE) : OW;
            const int32_t last = j1 - 1;
            const int32_t span_start = first_g.GetValue(j0);
            const int32_t span_end = first_g.GetValue(last) + static_cast<int32_t>(count_g.GetValue(last));
            const int32_t span = span_end - span_start;

            copy_params.blockLen = static_cast<uint32_t>(span * static_cast<int32_t>(sizeof(float)));
            AscendC::DataCopyPad(in_ub, in_g[in_base + span_start], copy_params, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            AscendC::PipeBarrier<PIPE_ALL>();

            for (int32_t j = j0; j < j1; ++j) {
                const uint32_t taps = count_g.GetValue(j);
                const int32_t first = first_g.GetValue(j);
                float acc = 0.0f;
                for (uint32_t k = 0; k < taps; ++k) {
                    const int32_t local = first + static_cast<int32_t>(k) - span_start;
                    const float weight = static_cast<float>(static_cast<int32_t>(num_g.GetValue(j * MIP_MAX_TAPS + static_cast<int32_t>(k)))) * inv_den;
                    acc += in_ub.GetValue(local) * weight;
                }
                out_ub.SetValue(j - j0, acc);
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            copy_params.blockLen = static_cast<uint32_t>((j1 - j0) * static_cast<int32_t>(sizeof(float)));
            AscendC::DataCopyPad(out_g[out_base + j0], out_ub, copy_params);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

// Vertical reduction of the height axis:
//   in_gm     [3, H, OW]  FP32 (horizontal workspace)
//   out_gm    [3, OH, OW] FP32
//   first_gm  [OH]        int32
//   num_gm    [OH * 3]    uint32
//   count_gm  [OH]        uint32
//   den                  H
extern "C" __global__ __aicore__ void mipmap_vertical_area_kernel(
    GM_ADDR in_gm,
    GM_ADDR out_gm,
    GM_ADDR first_gm,
    GM_ADDR num_gm,
    GM_ADDR count_gm,
    int32_t H,
    int32_t OW,
    int32_t OH,
    uint32_t den,
    int32_t C) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= MIP_NUM_CORES) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> row0_buf, row1_buf, row2_buf, out_buf;
    pipe.InitBuffer(row0_buf, MIP_V_TILE * sizeof(float));
    pipe.InitBuffer(row1_buf, MIP_V_TILE * sizeof(float));
    pipe.InitBuffer(row2_buf, MIP_V_TILE * sizeof(float));
    pipe.InitBuffer(out_buf, MIP_V_TILE * sizeof(float));

    AscendC::LocalTensor<float> row0 = row0_buf.Get<float>();
    AscendC::LocalTensor<float> row1 = row1_buf.Get<float>();
    AscendC::LocalTensor<float> row2 = row2_buf.Get<float>();
    AscendC::LocalTensor<float> out_ub = out_buf.Get<float>();

    AscendC::GlobalTensor<float> in_g;
    AscendC::GlobalTensor<float> out_g;
    AscendC::GlobalTensor<int32_t> first_g;
    AscendC::GlobalTensor<uint32_t> num_g;
    AscendC::GlobalTensor<uint32_t> count_g;
    in_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in_gm));
    out_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_gm));
    first_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(first_gm));
    num_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(num_gm));
    count_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(count_gm));

    const float inv_den = 1.0f / static_cast<float>(static_cast<int32_t>(den));
    const int32_t total_lines = C * OH;
    AscendC::DataCopyExtParams copy_params{1, 0, 0, 0, 0};

    for (int32_t line = cid; line < total_lines; line += static_cast<int32_t>(AscendC::GetBlockNum())) {
        const int32_t c = line / OH;
        const int32_t j = line - c * OH;
        const int32_t plane_in = H * OW;
        const int32_t out_base = line * OW;

        const uint32_t taps = count_g.GetValue(j);
        const int32_t first = first_g.GetValue(j);

        for (int32_t x0 = 0; x0 < OW; x0 += MIP_V_TILE) {
            const int32_t x1 = (x0 + MIP_V_TILE <= OW) ? (x0 + MIP_V_TILE) : OW;
            const uint32_t bytes = static_cast<uint32_t>((x1 - x0) * static_cast<int32_t>(sizeof(float)));
            copy_params.blockLen = bytes;

            // At most three rows, each copied through an explicit GM -> UB transfer.
            for (uint32_t k = 0; k < taps; ++k) {
                const int32_t row = first + static_cast<int32_t>(k);
                const int32_t offset = c * plane_in + row * OW + x0;
                if (k == 0) {
                    AscendC::DataCopyPad(row0, in_g[offset], copy_params, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                } else if (k == 1) {
                    AscendC::DataCopyPad(row1, in_g[offset], copy_params, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                } else {
                    AscendC::DataCopyPad(row2, in_g[offset], copy_params, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            for (int32_t x = x0; x < x1; ++x) {
                const int32_t local = x - x0;
                float acc = 0.0f;
                for (uint32_t k = 0; k < taps; ++k) {
                    const float weight = static_cast<float>(static_cast<int32_t>(num_g.GetValue(j * MIP_MAX_TAPS + static_cast<int32_t>(k)))) * inv_den;
                    const float value = (k == 0) ? row0.GetValue(local) : ((k == 1) ? row1.GetValue(local) : row2.GetValue(local));
                    acc += value * weight;
                }
                out_ub.SetValue(local, acc);
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            AscendC::DataCopyPad(out_g[out_base + x0], out_ub, copy_params);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

extern "C" void launch_mipmap_horizontal_area(
    void* stream,
    uint32_t blockDim,
    uint8_t* in_gm,
    uint8_t* workspace_gm,
    uint8_t* first_gm,
    uint8_t* num_gm,
    uint8_t* count_gm,
    int32_t H,
    int32_t W,
    int32_t OW,
    uint32_t den,
    int32_t C = 3) {
    mipmap_horizontal_area_kernel<<<blockDim, nullptr, stream>>>(
        in_gm, workspace_gm, first_gm, num_gm, count_gm, H, W, OW, den, C);
}

extern "C" void launch_mipmap_vertical_area(
    void* stream,
    uint32_t blockDim,
    uint8_t* workspace_gm,
    uint8_t* out_gm,
    uint8_t* first_gm,
    uint8_t* num_gm,
    uint8_t* count_gm,
    int32_t H,
    int32_t OW,
    int32_t OH,
    uint32_t den,
    int32_t C = 3) {
    mipmap_vertical_area_kernel<<<blockDim, nullptr, stream>>>(
        workspace_gm, out_gm, first_gm, num_gm, count_gm, H, OW, OH, den, C);
}

// Host-side integration point for one level. The caller supplies the
// horizontal workspace and both already-uploaded compact tap tables. There is
// no CPU fallback and no hidden allocation.
extern "C" void mipmap_level_do(
    void* stream,
    uint32_t blockDim,
    uint8_t* in_gm,
    uint8_t* workspace_gm,
    uint8_t* out_gm,
    uint8_t* width_first_gm,
    uint8_t* width_num_gm,
    uint8_t* width_count_gm,
    uint8_t* height_first_gm,
    uint8_t* height_num_gm,
    uint8_t* height_count_gm,
    int32_t H,
    int32_t W,
    int32_t OH,
    int32_t OW,
    uint32_t width_den,
    uint32_t height_den,
    int32_t C = 3) {
    launch_mipmap_horizontal_area(stream, blockDim, in_gm, workspace_gm,
                                  width_first_gm, width_num_gm, width_count_gm,
                                  H, W, OW, width_den, C);
    launch_mipmap_vertical_area(stream, blockDim, workspace_gm, out_gm,
                                height_first_gm, height_num_gm, height_count_gm,
                                H, OW, OH, height_den, C);
}
