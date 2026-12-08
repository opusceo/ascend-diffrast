// Pure Ascend C AI Vector SIMD rasterize backward kernel (0% Python).
// Computes dL/d(ax, ay, bx, by, cx, cy, qa, qb, qc) from incoming dRastSoA [2, N] (dL/du, dL/dv)
// and forward rastSoA [4, N] (u, v, z, id), using exact perspective-corrected barycentric chain rule.
// Output: partialTriGrad [blockDim, numTris, 16] where slots 0..8 are:
//   [0]=dL/dax, [1]=dL/day, [2]=dL/dbx, [3]=dL/dby, [4]=dL/dcx, [5]=dL/dcy,
//   [6]=dL/dqa, [7]=dL/dqb, [8]=dL/dqc.

#include "kernel_operator.h"

constexpr uint32_t RBWD_TILE = 512;
constexpr uint32_t RBWD_MASK_U16 = 32;
constexpr uint32_t RBWD_TRI_STRIDE = 16;
constexpr uint32_t RBWD_MAX_TRIS = 32;

class RasterizeBwdSimdKernel {
public:
    __aicore__ inline RasterizeBwdSimdKernel() {}

    __aicore__ inline void Init(
        GM_ADDR triParams,
        GM_ADDR gxIn,
        GM_ADDR gyIn,
        GM_ADDR rastSoA,
        GM_ADDR dRastSoA,
        GM_ADDR partialTriGrad,
        uint32_t H,
        uint32_t W,
        uint32_t numTris) {
        this->numTris = numTris;
        this->totalPixels = H * W;

        uint32_t blockIdx = AscendC::GetBlockIdx();
        uint32_t blockNum = AscendC::GetBlockNum();
        uint32_t pixelsPerBlock = (this->totalPixels + blockNum - 1) / blockNum;
        pixelsPerBlock = ((pixelsPerBlock + 63) / 64) * 64;

        this->startPixel = blockIdx * pixelsPerBlock;
        if (this->startPixel >= this->totalPixels) {
            this->corePixels = 0;
        } else {
            uint32_t rem = this->totalPixels - this->startPixel;
            this->corePixels = (rem < pixelsPerBlock) ? rem : pixelsPerBlock;
        }

        triGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(triParams), numTris * RBWD_TRI_STRIDE);
        gxGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gxIn) + this->startPixel, this->corePixels);
        gyGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gyIn) + this->startPixel, this->corePixels);

        __gm__ float* rastBase = reinterpret_cast<__gm__ float*>(rastSoA);
        uGm.SetGlobalBuffer(rastBase + 0 * this->totalPixels + this->startPixel, this->corePixels);
        vGm.SetGlobalBuffer(rastBase + 1 * this->totalPixels + this->startPixel, this->corePixels);
        idGm.SetGlobalBuffer(rastBase + 3 * this->totalPixels + this->startPixel, this->corePixels);

        __gm__ float* dRastBase = reinterpret_cast<__gm__ float*>(dRastSoA);
        dUGm.SetGlobalBuffer(dRastBase + 0 * this->totalPixels + this->startPixel, this->corePixels);
        dVGm.SetGlobalBuffer(dRastBase + 1 * this->totalPixels + this->startPixel, this->corePixels);

        this->partialStride = numTris * RBWD_TRI_STRIDE;
        partialGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(partialTriGrad) + blockIdx * this->partialStride, this->partialStride);

        pipe.InitBuffer(inGxQue, 1, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(inGyQue, 1, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(inUQue, 1, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(inVQue, 1, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(inIdQue, 1, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(inDUQue, 1, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(inDVQue, 1, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(outPartialQue, 1, RBWD_MAX_TRIS * RBWD_TRI_STRIDE * sizeof(float));

        pipe.InitBuffer(triBuf, RBWD_MAX_TRIS * RBWD_TRI_STRIDE * sizeof(float));
        pipe.InitBuffer(b0Buf, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(b1Buf, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(b2Buf, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(de0Buf, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(de1Buf, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(de2Buf, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(dw0Buf, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(dw1Buf, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(dw2Buf, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(wsumBuf, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(tmp0Buf, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(tmp1Buf, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(workBuf, RBWD_TILE * sizeof(float));
        pipe.InitBuffer(redBuf, 64 * sizeof(float));
        pipe.InitBuffer(maskEqBuf, RBWD_MASK_U16 * sizeof(uint16_t));
    }

    __aicore__ inline void Process() {
        AscendC::LocalTensor<float> partialLocal = outPartialQue.AllocTensor<float>();
        AscendC::Duplicate(partialLocal, 0.0f, this->partialStride);

        if (this->corePixels == 0 || this->numTris == 0) {
            outPartialQue.EnQue(partialLocal);
            AscendC::LocalTensor<float> pOut = outPartialQue.DeQue<float>();
            AscendC::DataCopy(partialGm, pOut, this->partialStride);
            outPartialQue.FreeTensor(pOut);
            return;
        }

        AscendC::LocalTensor<float> triLocal = triBuf.Get<float>();
        AscendC::DataCopy(triLocal, triGm, this->numTris * RBWD_TRI_STRIDE);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::LocalTensor<float> b0 = b0Buf.Get<float>();
        AscendC::LocalTensor<float> b1 = b1Buf.Get<float>();
        AscendC::LocalTensor<float> b2 = b2Buf.Get<float>();
        AscendC::LocalTensor<float> de0 = de0Buf.Get<float>();
        AscendC::LocalTensor<float> de1 = de1Buf.Get<float>();
        AscendC::LocalTensor<float> de2 = de2Buf.Get<float>();
        AscendC::LocalTensor<float> dw0 = dw0Buf.Get<float>();
        AscendC::LocalTensor<float> dw1 = dw1Buf.Get<float>();
        AscendC::LocalTensor<float> dw2 = dw2Buf.Get<float>();
        AscendC::LocalTensor<float> wsum = wsumBuf.Get<float>();
        AscendC::LocalTensor<float> tmp0 = tmp0Buf.Get<float>();
        AscendC::LocalTensor<float> tmp1 = tmp1Buf.Get<float>();
        AscendC::LocalTensor<float> work = workBuf.Get<float>();
        AscendC::LocalTensor<float> red = redBuf.Get<float>();
        AscendC::LocalTensor<uint8_t> maskEq8 = maskEqBuf.Get<uint8_t>();

        uint32_t processed = 0;
        while (processed < this->corePixels) {
            uint32_t chunk = this->corePixels - processed;
            if (chunk > RBWD_TILE) {
                chunk = RBWD_TILE;
            }
            uint32_t vecLen = ((chunk + 63) / 64) * 64;

            AscendC::LocalTensor<float> gxInL = inGxQue.AllocTensor<float>();
            AscendC::LocalTensor<float> gyInL = inGyQue.AllocTensor<float>();
            AscendC::LocalTensor<float> uInL = inUQue.AllocTensor<float>();
            AscendC::LocalTensor<float> vInL = inVQue.AllocTensor<float>();
            AscendC::LocalTensor<float> idInL = inIdQue.AllocTensor<float>();
            AscendC::LocalTensor<float> dUInL = inDUQue.AllocTensor<float>();
            AscendC::LocalTensor<float> dVInL = inDVQue.AllocTensor<float>();

            AscendC::DataCopy(gxInL, gxGm[processed], vecLen);
            AscendC::DataCopy(gyInL, gyGm[processed], vecLen);
            AscendC::DataCopy(uInL, uGm[processed], vecLen);
            AscendC::DataCopy(vInL, vGm[processed], vecLen);
            AscendC::DataCopy(idInL, idGm[processed], vecLen);
            AscendC::DataCopy(dUInL, dUGm[processed], vecLen);
            AscendC::DataCopy(dVInL, dVGm[processed], vecLen);

            inGxQue.EnQue(gxInL);
            inGyQue.EnQue(gyInL);
            inUQue.EnQue(uInL);
            inVQue.EnQue(vInL);
            inIdQue.EnQue(idInL);
            inDUQue.EnQue(dUInL);
            inDVQue.EnQue(dVInL);

            AscendC::LocalTensor<float> gx = inGxQue.DeQue<float>();
            AscendC::LocalTensor<float> gy = inGyQue.DeQue<float>();
            AscendC::LocalTensor<float> u = inUQue.DeQue<float>();
            AscendC::LocalTensor<float> v = inVQue.DeQue<float>();
            AscendC::LocalTensor<float> id = inIdQue.DeQue<float>();
            AscendC::LocalTensor<float> dU = inDUQue.DeQue<float>();
            AscendC::LocalTensor<float> dV = inDVQue.DeQue<float>();

            for (uint32_t t = 0; t < this->numTris; ++t) {
                uint32_t base = t * RBWD_TRI_STRIDE;
                float ax = triLocal.GetValue(base + 0);
                float ay = triLocal.GetValue(base + 1);
                float bx = triLocal.GetValue(base + 2);
                float by = triLocal.GetValue(base + 3);
                float cx = triLocal.GetValue(base + 4);
                float cy = triLocal.GetValue(base + 5);
                float invArea = triLocal.GetValue(base + 6);
                float qa = triLocal.GetValue(base + 7);
                float qb = triLocal.GetValue(base + 8);
                float qc = triLocal.GetValue(base + 9);
                float tidVal = static_cast<float>(static_cast<int32_t>(t + 1));

                // Mask pixels belonging to triangle t
                AscendC::Adds(tmp0, id, -tidVal, vecLen);
                AscendC::Abs(tmp0, tmp0, vecLen);
                AscendC::CompareScalar(maskEq8, tmp0, 0.5f, AscendC::CMPMODE::LT, vecLen);

                // Recompute screen-space barycentrics b0, b1, b2 = e_i * invArea
                AscendC::Adds(tmp0, gy, -by, vecLen);
                AscendC::Muls(tmp0, tmp0, cx - bx, vecLen);
                AscendC::Adds(tmp1, gx, -bx, vecLen);
                AscendC::Muls(tmp1, tmp1, cy - by, vecLen);
                AscendC::Sub(b0, tmp0, tmp1, vecLen);
                AscendC::Muls(b0, b0, invArea, vecLen);

                AscendC::Adds(tmp0, gy, -cy, vecLen);
                AscendC::Muls(tmp0, tmp0, ax - cx, vecLen);
                AscendC::Adds(tmp1, gx, -cx, vecLen);
                AscendC::Muls(tmp1, tmp1, ay - cy, vecLen);
                AscendC::Sub(b1, tmp0, tmp1, vecLen);
                AscendC::Muls(b1, b1, invArea, vecLen);

                AscendC::Adds(tmp0, gy, -ay, vecLen);
                AscendC::Muls(tmp0, tmp0, bx - ax, vecLen);
                AscendC::Adds(tmp1, gx, -ax, vecLen);
                AscendC::Muls(tmp1, tmp1, by - ay, vecLen);
                AscendC::Sub(b2, tmp0, tmp1, vecLen);
                AscendC::Muls(b2, b2, invArea, vecLen);

                // wsum = b0*qa + b1*qb + b2*qc (safe denominator for masked-out pixels)
                AscendC::Muls(tmp0, b0, qa, vecLen);
                AscendC::Muls(tmp1, b1, qb, vecLen);
                AscendC::Add(wsum, tmp0, tmp1, vecLen);
                AscendC::Muls(tmp0, b2, qc, vecLen);
                AscendC::Add(wsum, wsum, tmp0, vecLen);
                AscendC::Select(wsum, maskEq8, wsum, 1.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vecLen);

                // Masked dU, dV -> de0, de1 temporarily hold mDU, mDV
                AscendC::Select(de0, maskEq8, dU, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vecLen);
                AscendC::Select(de1, maskEq8, dV, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vecLen);

                // dL/dwsum = -(u*mDU + v*mDV) / wsum  (stored in dw2)
                AscendC::Mul(tmp0, u, de0, vecLen);
                AscendC::Mul(tmp1, v, de1, vecLen);
                AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                AscendC::Muls(tmp0, tmp0, -1.0f, vecLen);
                AscendC::Div(dw2, tmp0, wsum, vecLen);

                // dL/dw0 = mDU/wsum + dL/dwsum, dL/dw1 = mDV/wsum + dL/dwsum
                AscendC::Div(tmp0, de0, wsum, vecLen);
                AscendC::Add(dw0, tmp0, dw2, vecLen);
                AscendC::Div(tmp0, de1, wsum, vecLen);
                AscendC::Add(dw1, tmp0, dw2, vecLen);

                // dL/dqa = sum(dw0 * b0), dL/dqb = sum(dw1 * b1), dL/dqc = sum(dw2 * b2)
                AscendC::Mul(tmp0, dw0, b0, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(base + 6, partialLocal.GetValue(base + 6) + red.GetValue(0));

                AscendC::Mul(tmp0, dw1, b1, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(base + 7, partialLocal.GetValue(base + 7) + red.GetValue(0));

                AscendC::Mul(tmp0, dw2, b2, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(base + 8, partialLocal.GetValue(base + 8) + red.GetValue(0));

                // dL/db_i = dL/dw_i * q_i (overwrite dw0, dw1, dw2)
                AscendC::Muls(dw0, dw0, qa, vecLen);
                AscendC::Muls(dw1, dw1, qb, vecLen);
                AscendC::Muls(dw2, dw2, qc, vecLen);

                // dot_be = b0*db0 + b1*db1 + b2*db2 (stored in wsum)
                AscendC::Mul(tmp0, b0, dw0, vecLen);
                AscendC::Mul(tmp1, b1, dw1, vecLen);
                AscendC::Add(wsum, tmp0, tmp1, vecLen);
                AscendC::Mul(tmp0, b2, dw2, vecLen);
                AscendC::Add(wsum, wsum, tmp0, vecLen);

                // dL/de_i = (dL/db_i - dot_be) * invArea
                AscendC::Sub(de0, dw0, wsum, vecLen);
                AscendC::Muls(de0, de0, invArea, vecLen);
                AscendC::Sub(de1, dw1, wsum, vecLen);
                AscendC::Muls(de1, de1, invArea, vecLen);
                AscendC::Sub(de2, dw2, wsum, vecLen);
                AscendC::Muls(de2, de2, invArea, vecLen);

                // dL/dax = sum( de1*(gy - cy) + de2*(by - gy) )
                AscendC::Adds(tmp0, gy, -cy, vecLen);
                AscendC::Mul(tmp0, de1, tmp0, vecLen);
                AscendC::Muls(tmp1, gy, -1.0f, vecLen);
                AscendC::Adds(tmp1, tmp1, by, vecLen);
                AscendC::Mul(tmp1, de2, tmp1, vecLen);
                AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(base + 0, partialLocal.GetValue(base + 0) + red.GetValue(0));

                // dL/day = sum( de1*(cx - gx) + de2*(gx - bx) )
                AscendC::Muls(tmp0, gx, -1.0f, vecLen);
                AscendC::Adds(tmp0, tmp0, cx, vecLen);
                AscendC::Mul(tmp0, de1, tmp0, vecLen);
                AscendC::Adds(tmp1, gx, -bx, vecLen);
                AscendC::Mul(tmp1, de2, tmp1, vecLen);
                AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(base + 1, partialLocal.GetValue(base + 1) + red.GetValue(0));

                // dL/dbx = sum( de2*(gy - ay) + de0*(cy - gy) )
                AscendC::Adds(tmp0, gy, -ay, vecLen);
                AscendC::Mul(tmp0, de2, tmp0, vecLen);
                AscendC::Muls(tmp1, gy, -1.0f, vecLen);
                AscendC::Adds(tmp1, tmp1, cy, vecLen);
                AscendC::Mul(tmp1, de0, tmp1, vecLen);
                AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(base + 2, partialLocal.GetValue(base + 2) + red.GetValue(0));

                // dL/dby = sum( de2*(ax - gx) + de0*(gx - cx) )
                AscendC::Muls(tmp0, gx, -1.0f, vecLen);
                AscendC::Adds(tmp0, tmp0, ax, vecLen);
                AscendC::Mul(tmp0, de2, tmp0, vecLen);
                AscendC::Adds(tmp1, gx, -cx, vecLen);
                AscendC::Mul(tmp1, de0, tmp1, vecLen);
                AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(base + 3, partialLocal.GetValue(base + 3) + red.GetValue(0));

                // dL/dcx = sum( de0*(gy - by) + de1*(ay - gy) )
                AscendC::Adds(tmp0, gy, -by, vecLen);
                AscendC::Mul(tmp0, de0, tmp0, vecLen);
                AscendC::Muls(tmp1, gy, -1.0f, vecLen);
                AscendC::Adds(tmp1, tmp1, ay, vecLen);
                AscendC::Mul(tmp1, de1, tmp1, vecLen);
                AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(base + 4, partialLocal.GetValue(base + 4) + red.GetValue(0));

                // dL/dcy = sum( de0*(bx - gx) + de1*(gx - ax) )
                AscendC::Muls(tmp0, gx, -1.0f, vecLen);
                AscendC::Adds(tmp0, tmp0, bx, vecLen);
                AscendC::Mul(tmp0, de0, tmp0, vecLen);
                AscendC::Adds(tmp1, gx, -ax, vecLen);
                AscendC::Mul(tmp1, de1, tmp1, vecLen);
                AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(base + 5, partialLocal.GetValue(base + 5) + red.GetValue(0));
            }

            inGxQue.FreeTensor(gx);
            inGyQue.FreeTensor(gy);
            inUQue.FreeTensor(u);
            inVQue.FreeTensor(v);
            inIdQue.FreeTensor(id);
            inDUQue.FreeTensor(dU);
            inDVQue.FreeTensor(dV);

            processed += chunk;
        }

        outPartialQue.EnQue(partialLocal);
        AscendC::LocalTensor<float> pOut = outPartialQue.DeQue<float>();
        AscendC::DataCopy(partialGm, pOut, this->partialStride);
        outPartialQue.FreeTensor(pOut);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inGxQue, inGyQue, inUQue, inVQue, inIdQue, inDUQue, inDVQue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outPartialQue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> triBuf, b0Buf, b1Buf, b2Buf, de0Buf, de1Buf, de2Buf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> dw0Buf, dw1Buf, dw2Buf, wsumBuf, tmp0Buf, tmp1Buf, workBuf, redBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> maskEqBuf;
    AscendC::GlobalTensor<float> triGm, gxGm, gyGm, uGm, vGm, idGm, dUGm, dVGm, partialGm;
    uint32_t numTris = 0;
    uint32_t totalPixels = 0;
    uint32_t startPixel = 0;
    uint32_t corePixels = 0;
    uint32_t partialStride = 0;
};

extern "C" __global__ __aicore__ void rasterize_bwd_simd_kernel(
    GM_ADDR triParams,
    GM_ADDR gxIn,
    GM_ADDR gyIn,
    GM_ADDR rastSoA,
    GM_ADDR dRastSoA,
    GM_ADDR partialTriGrad,
    uint32_t H,
    uint32_t W,
    uint32_t numTris) {
    RasterizeBwdSimdKernel op;
    op.Init(triParams, gxIn, gyIn, rastSoA, dRastSoA, partialTriGrad, H, W, numTris);
    op.Process();
}

void rasterize_bwd_simd_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* triParams,
    uint8_t* gxIn,
    uint8_t* gyIn,
    uint8_t* rastSoA,
    uint8_t* dRastSoA,
    uint8_t* partialTriGrad,
    uint32_t H,
    uint32_t W,
    uint32_t numTris) {
    rasterize_bwd_simd_kernel<<<blockDim, nullptr, stream>>>(
        triParams, gxIn, gyIn, rastSoA, dRastSoA, partialTriGrad, H, W, numTris);
}
