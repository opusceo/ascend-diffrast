// V03-NATIVE-02 experimental adjoint of the area-weighted NPOT mipmap forward.
//
// Backward order is the exact reverse of the forward:
//   vertical:   d_out [3, OH, OW] -> d_workspace [3, H, OW]
//   horizontal: d_workspace [3, H, OW] -> d_input [3, H, W]
//
// Both kernels use a gather formulation from the host-built inverse map: each
// target element has exactly one writer, so no global atomics are needed. The
// inverse map has at most two contributions per input texel (the forward output
// interval is in [1, 2) input texels wide).
//
// This is a correctness-first research implementation; it has not been
// compiled or measured on an NPU in this stage.

#include "kernel_operator.h"

constexpr int32_t MIP_BWD_NUM_CORES = 32;
constexpr int32_t MIP_BWD_MAX_INV = 2;
constexpr int32_t MIP_BWD_H_TILE = 256;                       // input texels per horizontal chunk
constexpr int32_t MIP_BWD_H_SPAN = MIP_BWD_H_TILE / 2 + 16;   // gathered output span
constexpr int32_t MIP_BWD_V_TILE = 512;                       // width texels per vertical chunk

// Vertical adjoint:
//   grad_out [3, OH, OW] -> d_workspace [3, H, OW]
//   inv_out/inv_num/inv_count are the inverse height map; den == H.
extern "C" __global__ __aicore__ void mipmap_vertical_backward_kernel(
    GM_ADDR grad_out_gm,
    GM_ADDR d_workspace_gm,
    GM_ADDR inv_out_gm,
    GM_ADDR inv_num_gm,
    GM_ADDR inv_count_gm,
    int32_t H,
    int32_t OW,
    int32_t OH,
    uint32_t den,
    int32_t C) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= MIP_BWD_NUM_CORES) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> row0_buf, row1_buf, out_buf;
    pipe.InitBuffer(row0_buf, MIP_BWD_V_TILE * sizeof(float));
    pipe.InitBuffer(row1_buf, MIP_BWD_V_TILE * sizeof(float));
    pipe.InitBuffer(out_buf, MIP_BWD_V_TILE * sizeof(float));

    AscendC::LocalTensor<float> row0 = row0_buf.Get<float>();
    AscendC::LocalTensor<float> row1 = row1_buf.Get<float>();
    AscendC::LocalTensor<float> out_ub = out_buf.Get<float>();

    AscendC::GlobalTensor<float> grad_g;
    AscendC::GlobalTensor<float> dws_g;
    AscendC::GlobalTensor<int32_t> inv_g;
    AscendC::GlobalTensor<uint32_t> num_g;
    AscendC::GlobalTensor<uint32_t> count_g;
    grad_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(grad_out_gm));
    dws_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_workspace_gm));
    inv_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(inv_out_gm));
    num_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(inv_num_gm));
    count_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(inv_count_gm));

    const float inv_den = 1.0f / static_cast<float>(static_cast<int32_t>(den));
    const int32_t total_lines = C * H;
    AscendC::DataCopyExtParams copy_params{1, 0, 0, 0, 0};

    for (int32_t line = cid; line < total_lines; line += static_cast<int32_t>(AscendC::GetBlockNum())) {
        const int32_t c = line / H;
        const int32_t i = line - c * H;
        const uint32_t taps = count_g.GetValue(i);
        const int32_t out_base = line * OW;

        for (int32_t x0 = 0; x0 < OW; x0 += MIP_BWD_V_TILE) {
            const int32_t x1 = (x0 + MIP_BWD_V_TILE <= OW) ? (x0 + MIP_BWD_V_TILE) : OW;
            copy_params.blockLen = static_cast<uint32_t>((x1 - x0) * static_cast<int32_t>(sizeof(float)));

            // At most two source rows; each target element is gathered once.
            for (uint32_t k = 0; k < taps; ++k) {
                const int32_t j = inv_g.GetValue(i * MIP_BWD_MAX_INV + static_cast<int32_t>(k));
                const int32_t offset = (c * OH + j) * OW + x0;
                if (k == 0) {
                    AscendC::DataCopyPad(row0, grad_g[offset], copy_params, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                } else {
                    AscendC::DataCopyPad(row1, grad_g[offset], copy_params, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            for (int32_t x = x0; x < x1; ++x) {
                const int32_t local = x - x0;
                float acc = 0.0f;
                for (uint32_t k = 0; k < taps; ++k) {
                    const float weight = static_cast<float>(static_cast<int32_t>(num_g.GetValue(i * MIP_BWD_MAX_INV + static_cast<int32_t>(k)))) *
                                         inv_den;
                    const float value = (k == 0) ? row0.GetValue(local) : row1.GetValue(local);
                    acc += value * weight;
                }
                out_ub.SetValue(local, acc);
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            AscendC::DataCopyPad(dws_g[out_base + x0], out_ub, copy_params);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

// Horizontal adjoint:
//   d_workspace [3, H, OW] -> d_input [3, H, W]
//   inv_out/inv_num/inv_count are the inverse width map; den == W.
extern "C" __global__ __aicore__ void mipmap_horizontal_backward_kernel(
    GM_ADDR d_workspace_gm,
    GM_ADDR d_input_gm,
    GM_ADDR inv_out_gm,
    GM_ADDR inv_num_gm,
    GM_ADDR inv_count_gm,
    int32_t H,
    int32_t OW,
    int32_t W,
    uint32_t den,
    int32_t C) {
    const int32_t cid = AscendC::GetBlockIdx();
    if (cid >= MIP_BWD_NUM_CORES) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> in_buf, out_buf;
    pipe.InitBuffer(in_buf, MIP_BWD_H_SPAN * sizeof(float));
    pipe.InitBuffer(out_buf, MIP_BWD_H_TILE * sizeof(float));

    AscendC::LocalTensor<float> in_ub = in_buf.Get<float>();
    AscendC::LocalTensor<float> out_ub = out_buf.Get<float>();

    AscendC::GlobalTensor<float> dws_g;
    AscendC::GlobalTensor<float> din_g;
    AscendC::GlobalTensor<int32_t> inv_g;
    AscendC::GlobalTensor<uint32_t> num_g;
    AscendC::GlobalTensor<uint32_t> count_g;
    dws_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_workspace_gm));
    din_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_input_gm));
    inv_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(inv_out_gm));
    num_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(inv_num_gm));
    count_g.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(inv_count_gm));

    const float inv_den = 1.0f / static_cast<float>(static_cast<int32_t>(den));
    const int32_t total_lines = C * H;
    AscendC::DataCopyExtParams copy_params{1, 0, 0, 0, 0};

    for (int32_t line = cid; line < total_lines; line += static_cast<int32_t>(AscendC::GetBlockNum())) {
        const int32_t ws_base = line * OW;
        const int32_t out_base = line * W;

        for (int32_t i0 = 0; i0 < W; i0 += MIP_BWD_H_TILE) {
            const int32_t i1 = (i0 + MIP_BWD_H_TILE <= W) ? (i0 + MIP_BWD_H_TILE) : W;
            const int32_t last = i1 - 1;
            const int32_t first_out = inv_g.GetValue(i0 * MIP_BWD_MAX_INV);
            const int32_t last_slot = static_cast<int32_t>(count_g.GetValue(last)) - 1;
            const int32_t last_out = inv_g.GetValue(last * MIP_BWD_MAX_INV + last_slot);
            const int32_t span = last_out - first_out + 1;

            copy_params.blockLen = static_cast<uint32_t>(span * static_cast<int32_t>(sizeof(float)));
            AscendC::DataCopyPad(in_ub, dws_g[ws_base + first_out], copy_params, AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            AscendC::PipeBarrier<PIPE_ALL>();

            for (int32_t i = i0; i < i1; ++i) {
                const uint32_t taps = count_g.GetValue(i);
                float acc = 0.0f;
                for (uint32_t k = 0; k < taps; ++k) {
                    const int32_t j = inv_g.GetValue(i * MIP_BWD_MAX_INV + static_cast<int32_t>(k));
                    const float weight = static_cast<float>(static_cast<int32_t>(num_g.GetValue(i * MIP_BWD_MAX_INV + static_cast<int32_t>(k)))) *
                                         inv_den;
                    acc += in_ub.GetValue(j - first_out) * weight;
                }
                out_ub.SetValue(i - i0, acc);
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            copy_params.blockLen = static_cast<uint32_t>((i1 - i0) * static_cast<int32_t>(sizeof(float)));
            AscendC::DataCopyPad(din_g[out_base + i0], out_ub, copy_params);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

extern "C" void launch_mipmap_vertical_backward(
    void* stream,
    uint32_t blockDim,
    uint8_t* grad_out_gm,
    uint8_t* d_workspace_gm,
    uint8_t* inv_out_gm,
    uint8_t* inv_num_gm,
    uint8_t* inv_count_gm,
    int32_t H,
    int32_t OW,
    int32_t OH,
    uint32_t den,
    int32_t C = 3) {
    mipmap_vertical_backward_kernel<<<blockDim, nullptr, stream>>>(
        grad_out_gm, d_workspace_gm, inv_out_gm, inv_num_gm, inv_count_gm, H, OW, OH, den, C);
}

extern "C" void launch_mipmap_horizontal_backward(
    void* stream,
    uint32_t blockDim,
    uint8_t* d_workspace_gm,
    uint8_t* d_input_gm,
    uint8_t* inv_out_gm,
    uint8_t* inv_num_gm,
    uint8_t* inv_count_gm,
    int32_t H,
    int32_t OW,
    int32_t W,
    uint32_t den,
    int32_t C = 3) {
    mipmap_horizontal_backward_kernel<<<blockDim, nullptr, stream>>>(
        d_workspace_gm, d_input_gm, inv_out_gm, inv_num_gm, inv_count_gm, H, OW, W, den, C);
}

// Host-side integration point for the adjoint of one level. The caller
// supplies the vertical workspace and both already-uploaded inverse tables.
// There is no CPU fallback and no hidden allocation.
extern "C" void mipmap_level_backward_do(
    void* stream,
    uint32_t blockDim,
    uint8_t* grad_out_gm,
    uint8_t* d_workspace_gm,
    uint8_t* d_input_gm,
    uint8_t* width_inv_out_gm,
    uint8_t* width_inv_num_gm,
    uint8_t* width_inv_count_gm,
    uint8_t* height_inv_out_gm,
    uint8_t* height_inv_num_gm,
    uint8_t* height_inv_count_gm,
    int32_t H,
    int32_t W,
    int32_t OH,
    int32_t OW,
    uint32_t width_den,
    uint32_t height_den,
    int32_t C = 3) {
    launch_mipmap_vertical_backward(stream, blockDim, grad_out_gm, d_workspace_gm,
                                    height_inv_out_gm, height_inv_num_gm, height_inv_count_gm,
                                    H, OW, OH, height_den, C);
    launch_mipmap_horizontal_backward(stream, blockDim, d_workspace_gm, d_input_gm,
                                      width_inv_out_gm, width_inv_num_gm, width_inv_count_gm,
                                      H, OW, W, width_den, C);
}
