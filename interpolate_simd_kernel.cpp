// Pure Ascend C AI Vector SIMD differentiable interpolate forward + backward kernels (0% Python).
// Forward:  rastSoA [4, N] (u, v, z, id) + triAttr [numTris, 16] (rA,gA,bA, rB,gB,bB, rC,gC,bC, pad)
//           -> imgSoA [3, N] (R, G, B)
// Backward: rastSoA [4, N] + imgSoA [3, N] + targetSoA [3, N] + triAttr [numTris, 16]
//           -> dRastSoA [2, N] (dL/du, dL/dv) + partialOut [blockDim, (1 + numTris) * 16]
//              where slot 0 holds partial MSE loss and slot (1 + t) holds partial dL/d(triAttr[t, 0..8]).

#include "kernel_operator.h"

constexpr uint32_t INTERP_TILE = 512;
constexpr uint32_t INTERP_MASK_U16 = 32;
constexpr uint32_t ATTR_STRIDE = 16;
constexpr uint32_t MAX_DIFF_TRIS = 32;

class InterpolateFwdSimdKernel {
public:
    __aicore__ inline InterpolateFwdSimdKernel() {}

    __aicore__ inline void Init(
        GM_ADDR rastSoA, GM_ADDR triAttr, GM_ADDR imgSoA, uint32_t H, uint32_t W, uint32_t numTris) {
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

        __gm__ float* rastBase = reinterpret_cast<__gm__ float*>(rastSoA);
        uGm.SetGlobalBuffer(rastBase + 0 * this->totalPixels + this->startPixel, this->corePixels);
        vGm.SetGlobalBuffer(rastBase + 1 * this->totalPixels + this->startPixel, this->corePixels);
        idGm.SetGlobalBuffer(rastBase + 3 * this->totalPixels + this->startPixel, this->corePixels);

        attrGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(triAttr), numTris * ATTR_STRIDE);

        __gm__ float* imgBase = reinterpret_cast<__gm__ float*>(imgSoA);
        outRGm.SetGlobalBuffer(imgBase + 0 * this->totalPixels + this->startPixel, this->corePixels);
        outGGm.SetGlobalBuffer(imgBase + 1 * this->totalPixels + this->startPixel, this->corePixels);
        outBGm.SetGlobalBuffer(imgBase + 2 * this->totalPixels + this->startPixel, this->corePixels);

        pipe.InitBuffer(inUQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(inVQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(inIdQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(outRQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(outGQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(outBQue, 1, INTERP_TILE * sizeof(float));

        pipe.InitBuffer(attrBuf, MAX_DIFF_TRIS * ATTR_STRIDE * sizeof(float));
        pipe.InitBuffer(w2Buf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(tmp0Buf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(tmp1Buf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(maskEqBuf, INTERP_MASK_U16 * sizeof(uint16_t));
    }

    __aicore__ inline void Process() {
        if (this->corePixels == 0) {
            return;
        }
        AscendC::LocalTensor<float> attrLocal = attrBuf.Get<float>();
        if (this->numTris > 0 && this->numTris <= MAX_DIFF_TRIS) {
            AscendC::DataCopy(attrLocal, attrGm, this->numTris * ATTR_STRIDE);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        AscendC::LocalTensor<float> w2 = w2Buf.Get<float>();
        AscendC::LocalTensor<float> tmp0 = tmp0Buf.Get<float>();
        AscendC::LocalTensor<float> tmp1 = tmp1Buf.Get<float>();
        AscendC::LocalTensor<uint8_t> maskEq8 = maskEqBuf.Get<uint8_t>();

        uint32_t processed = 0;
        while (processed < this->corePixels) {
            uint32_t chunk = this->corePixels - processed;
            if (chunk > INTERP_TILE) {
                chunk = INTERP_TILE;
            }
            uint32_t vecLen = ((chunk + 63) / 64) * 64;

            AscendC::LocalTensor<float> uIn = inUQue.AllocTensor<float>();
            AscendC::LocalTensor<float> vIn = inVQue.AllocTensor<float>();
            AscendC::LocalTensor<float> idIn = inIdQue.AllocTensor<float>();
            AscendC::DataCopy(uIn, uGm[processed], vecLen);
            AscendC::DataCopy(vIn, vGm[processed], vecLen);
            AscendC::DataCopy(idIn, idGm[processed], vecLen);
            inUQue.EnQue(uIn);
            inVQue.EnQue(vIn);
            inIdQue.EnQue(idIn);

            AscendC::LocalTensor<float> u = inUQue.DeQue<float>();
            AscendC::LocalTensor<float> v = inVQue.DeQue<float>();
            AscendC::LocalTensor<float> id = inIdQue.DeQue<float>();

            AscendC::LocalTensor<float> outR = outRQue.AllocTensor<float>();
            AscendC::LocalTensor<float> outG = outGQue.AllocTensor<float>();
            AscendC::LocalTensor<float> outB = outBQue.AllocTensor<float>();

            AscendC::Duplicate(outR, 0.0f, vecLen);
            AscendC::Duplicate(outG, 0.0f, vecLen);
            AscendC::Duplicate(outB, 0.0f, vecLen);

            // w2 = 1.0f - u - v
            AscendC::Add(tmp0, u, v, vecLen);
            AscendC::Muls(tmp0, tmp0, -1.0f, vecLen);
            AscendC::Adds(w2, tmp0, 1.0f, vecLen);

            if (this->numTris <= MAX_DIFF_TRIS) {
                for (uint32_t t = 0; t < this->numTris; ++t) {
                    uint32_t base = t * ATTR_STRIDE;
                    float rA = attrLocal.GetValue(base + 0);
                    float gA = attrLocal.GetValue(base + 1);
                    float bA = attrLocal.GetValue(base + 2);
                    float rB = attrLocal.GetValue(base + 3);
                    float gB = attrLocal.GetValue(base + 4);
                    float bB = attrLocal.GetValue(base + 5);
                    float rC = attrLocal.GetValue(base + 6);
                    float gC = attrLocal.GetValue(base + 7);
                    float bC = attrLocal.GetValue(base + 8);
                    float tidVal = static_cast<float>(static_cast<int32_t>(t + 1));

                    AscendC::Adds(tmp0, id, -tidVal, vecLen);
                    AscendC::Abs(tmp0, tmp0, vecLen);
                    AscendC::CompareScalar(maskEq8, tmp0, 0.5f, AscendC::CMPMODE::LT, vecLen);

                    // R = u*rA + v*rB + w2*rC
                    AscendC::Muls(tmp0, u, rA, vecLen);
                    AscendC::Muls(tmp1, v, rB, vecLen);
                    AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                    AscendC::Muls(tmp1, w2, rC, vecLen);
                    AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                    AscendC::Select(outR, maskEq8, tmp0, outR, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, vecLen);

                    // G = u*gA + v*gB + w2*gC
                    AscendC::Muls(tmp0, u, gA, vecLen);
                    AscendC::Muls(tmp1, v, gB, vecLen);
                    AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                    AscendC::Muls(tmp1, w2, gC, vecLen);
                    AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                    AscendC::Select(outG, maskEq8, tmp0, outG, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, vecLen);

                    // B = u*bA + v*bB + w2*bC
                    AscendC::Muls(tmp0, u, bA, vecLen);
                    AscendC::Muls(tmp1, v, bB, vecLen);
                    AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                    AscendC::Muls(tmp1, w2, bC, vecLen);
                    AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                    AscendC::Select(outB, maskEq8, tmp0, outB, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, vecLen);
                }
            } else {
                // O(N) direct gather path for meshes with > MAX_DIFF_TRIS triangles (prevents UB overflow).
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t k = 0; k < chunk; ++k) {
                    int32_t tid_i = static_cast<int32_t>(id.GetValue(k) + 0.5f);
                    if (tid_i < 1 || static_cast<uint32_t>(tid_i) > this->numTris) {
                        continue;
                    }
                    uint32_t base = static_cast<uint32_t>(tid_i - 1) * ATTR_STRIDE;
                    float uk = u.GetValue(k);
                    float vk = v.GetValue(k);
                    float wk = w2.GetValue(k);
                    outR.SetValue(k, uk * attrGm.GetValue(base + 0) + vk * attrGm.GetValue(base + 3) + wk * attrGm.GetValue(base + 6));
                    outG.SetValue(k, uk * attrGm.GetValue(base + 1) + vk * attrGm.GetValue(base + 4) + wk * attrGm.GetValue(base + 7));
                    outB.SetValue(k, uk * attrGm.GetValue(base + 2) + vk * attrGm.GetValue(base + 5) + wk * attrGm.GetValue(base + 8));
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            inUQue.FreeTensor(u);
            inVQue.FreeTensor(v);
            inIdQue.FreeTensor(id);

            outRQue.EnQue(outR);
            outGQue.EnQue(outG);
            outBQue.EnQue(outB);

            AscendC::LocalTensor<float> rOut = outRQue.DeQue<float>();
            AscendC::LocalTensor<float> gOut = outGQue.DeQue<float>();
            AscendC::LocalTensor<float> bOut = outBQue.DeQue<float>();

            AscendC::DataCopy(outRGm[processed], rOut, vecLen);
            AscendC::DataCopy(outGGm[processed], gOut, vecLen);
            AscendC::DataCopy(outBGm[processed], bOut, vecLen);

            outRQue.FreeTensor(rOut);
            outGQue.FreeTensor(gOut);
            outBQue.FreeTensor(bOut);

            processed += chunk;
        }
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inUQue, inVQue, inIdQue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outRQue, outGQue, outBQue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> attrBuf, w2Buf, tmp0Buf, tmp1Buf, maskEqBuf;
    AscendC::GlobalTensor<float> uGm, vGm, idGm, attrGm, outRGm, outGGm, outBGm;
    uint32_t numTris = 0;
    uint32_t totalPixels = 0;
    uint32_t startPixel = 0;
    uint32_t corePixels = 0;
};

class InterpolateBwdSimdKernel {
public:
    __aicore__ inline InterpolateBwdSimdKernel() {}

    __aicore__ inline void Init(
        GM_ADDR rastSoA,
        GM_ADDR imgSoA,
        GM_ADDR targetSoA,
        GM_ADDR triAttr,
        GM_ADDR dRastSoA,
        GM_ADDR partialOut,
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

        __gm__ float* rastBase = reinterpret_cast<__gm__ float*>(rastSoA);
        uGm.SetGlobalBuffer(rastBase + 0 * this->totalPixels + this->startPixel, this->corePixels);
        vGm.SetGlobalBuffer(rastBase + 1 * this->totalPixels + this->startPixel, this->corePixels);
        idGm.SetGlobalBuffer(rastBase + 3 * this->totalPixels + this->startPixel, this->corePixels);

        __gm__ float* imgBase = reinterpret_cast<__gm__ float*>(imgSoA);
        imgRGm.SetGlobalBuffer(imgBase + 0 * this->totalPixels + this->startPixel, this->corePixels);
        imgGGm.SetGlobalBuffer(imgBase + 1 * this->totalPixels + this->startPixel, this->corePixels);
        imgBGm.SetGlobalBuffer(imgBase + 2 * this->totalPixels + this->startPixel, this->corePixels);

        __gm__ float* tgtBase = reinterpret_cast<__gm__ float*>(targetSoA);
        tgtRGm.SetGlobalBuffer(tgtBase + 0 * this->totalPixels + this->startPixel, this->corePixels);
        tgtGGm.SetGlobalBuffer(tgtBase + 1 * this->totalPixels + this->startPixel, this->corePixels);
        tgtBGm.SetGlobalBuffer(tgtBase + 2 * this->totalPixels + this->startPixel, this->corePixels);

        attrGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(triAttr), numTris * ATTR_STRIDE);

        __gm__ float* dRastBase = reinterpret_cast<__gm__ float*>(dRastSoA);
        dUGm.SetGlobalBuffer(dRastBase + 0 * this->totalPixels + this->startPixel, this->corePixels);
        dVGm.SetGlobalBuffer(dRastBase + 1 * this->totalPixels + this->startPixel, this->corePixels);

        this->partialStride = (1 + numTris) * ATTR_STRIDE;
        partialGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(partialOut) + blockIdx * this->partialStride, this->partialStride);

        pipe.InitBuffer(inUQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(inVQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(inIdQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(inImgRQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(inImgGQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(inImgBQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(inTgtRQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(inTgtGQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(inTgtBQue, 1, INTERP_TILE * sizeof(float));

        pipe.InitBuffer(outDUQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(outDVQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(outPartialQue, 1, (1 + MAX_DIFF_TRIS) * ATTR_STRIDE * sizeof(float));

        pipe.InitBuffer(attrBuf, MAX_DIFF_TRIS * ATTR_STRIDE * sizeof(float));
        pipe.InitBuffer(w2Buf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(dRBuf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(dGBuf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(dBBuf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(mRBuf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(mGBuf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(mBBuf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(tmp0Buf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(tmp1Buf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(workBuf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(redBuf, 64 * sizeof(float));
        pipe.InitBuffer(maskEqBuf, INTERP_MASK_U16 * sizeof(uint16_t));
    }

    __aicore__ inline void Process() {
        AscendC::LocalTensor<float> partialLocal = outPartialQue.AllocTensor<float>();
        AscendC::Duplicate(partialLocal, 0.0f, this->partialStride);

        if (this->corePixels == 0) {
            outPartialQue.EnQue(partialLocal);
            AscendC::LocalTensor<float> pOut = outPartialQue.DeQue<float>();
            AscendC::DataCopy(partialGm, pOut, this->partialStride);
            outPartialQue.FreeTensor(pOut);
            return;
        }

        AscendC::LocalTensor<float> attrLocal = attrBuf.Get<float>();
        if (this->numTris > 0 && this->numTris <= MAX_DIFF_TRIS) {
            AscendC::DataCopy(attrLocal, attrGm, this->numTris * ATTR_STRIDE);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        AscendC::LocalTensor<float> w2 = w2Buf.Get<float>();
        AscendC::LocalTensor<float> dR = dRBuf.Get<float>();
        AscendC::LocalTensor<float> dG = dGBuf.Get<float>();
        AscendC::LocalTensor<float> dB = dBBuf.Get<float>();
        AscendC::LocalTensor<float> mR = mRBuf.Get<float>();
        AscendC::LocalTensor<float> mG = mGBuf.Get<float>();
        AscendC::LocalTensor<float> mB = mBBuf.Get<float>();
        AscendC::LocalTensor<float> tmp0 = tmp0Buf.Get<float>();
        AscendC::LocalTensor<float> tmp1 = tmp1Buf.Get<float>();
        AscendC::LocalTensor<float> work = workBuf.Get<float>();
        AscendC::LocalTensor<float> red = redBuf.Get<float>();
        AscendC::LocalTensor<uint8_t> maskEq8 = maskEqBuf.Get<uint8_t>();

        float invTotalVals = 1.0f / (static_cast<float>(static_cast<int32_t>(this->totalPixels)) * 3.0f);
        float gradScale = 2.0f * invTotalVals;

        uint32_t processed = 0;
        while (processed < this->corePixels) {
            uint32_t chunk = this->corePixels - processed;
            if (chunk > INTERP_TILE) {
                chunk = INTERP_TILE;
            }
            uint32_t vecLen = ((chunk + 63) / 64) * 64;

            AscendC::LocalTensor<float> uIn = inUQue.AllocTensor<float>();
            AscendC::LocalTensor<float> vIn = inVQue.AllocTensor<float>();
            AscendC::LocalTensor<float> idIn = inIdQue.AllocTensor<float>();
            AscendC::LocalTensor<float> iRIn = inImgRQue.AllocTensor<float>();
            AscendC::LocalTensor<float> iGIn = inImgGQue.AllocTensor<float>();
            AscendC::LocalTensor<float> iBIn = inImgBQue.AllocTensor<float>();
            AscendC::LocalTensor<float> tRIn = inTgtRQue.AllocTensor<float>();
            AscendC::LocalTensor<float> tGIn = inTgtGQue.AllocTensor<float>();
            AscendC::LocalTensor<float> tBIn = inTgtBQue.AllocTensor<float>();

            AscendC::DataCopy(uIn, uGm[processed], vecLen);
            AscendC::DataCopy(vIn, vGm[processed], vecLen);
            AscendC::DataCopy(idIn, idGm[processed], vecLen);
            AscendC::DataCopy(iRIn, imgRGm[processed], vecLen);
            AscendC::DataCopy(iGIn, imgGGm[processed], vecLen);
            AscendC::DataCopy(iBIn, imgBGm[processed], vecLen);
            AscendC::DataCopy(tRIn, tgtRGm[processed], vecLen);
            AscendC::DataCopy(tGIn, tgtGGm[processed], vecLen);
            AscendC::DataCopy(tBIn, tgtBGm[processed], vecLen);

            inUQue.EnQue(uIn);
            inVQue.EnQue(vIn);
            inIdQue.EnQue(idIn);
            inImgRQue.EnQue(iRIn);
            inImgGQue.EnQue(iGIn);
            inImgBQue.EnQue(iBIn);
            inTgtRQue.EnQue(tRIn);
            inTgtGQue.EnQue(tGIn);
            inTgtBQue.EnQue(tBIn);

            AscendC::LocalTensor<float> u = inUQue.DeQue<float>();
            AscendC::LocalTensor<float> v = inVQue.DeQue<float>();
            AscendC::LocalTensor<float> id = inIdQue.DeQue<float>();
            AscendC::LocalTensor<float> iR = inImgRQue.DeQue<float>();
            AscendC::LocalTensor<float> iG = inImgGQue.DeQue<float>();
            AscendC::LocalTensor<float> iB = inImgBQue.DeQue<float>();
            AscendC::LocalTensor<float> tR = inTgtRQue.DeQue<float>();
            AscendC::LocalTensor<float> tG = inTgtGQue.DeQue<float>();
            AscendC::LocalTensor<float> tB = inTgtBQue.DeQue<float>();

            // diff = img - target
            AscendC::Sub(dR, iR, tR, vecLen);
            AscendC::Sub(dG, iG, tG, vecLen);
            AscendC::Sub(dB, iB, tB, vecLen);

            // MSE loss contribution: sum(dR^2 + dG^2 + dB^2) * invTotalVals
            AscendC::Mul(tmp0, dR, dR, vecLen);
            AscendC::Mul(tmp1, dG, dG, vecLen);
            AscendC::Add(tmp0, tmp0, tmp1, vecLen);
            AscendC::Mul(tmp1, dB, dB, vecLen);
            AscendC::Add(tmp0, tmp0, tmp1, vecLen);
            AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
            partialLocal.SetValue(0, partialLocal.GetValue(0) + red.GetValue(0) * invTotalVals);

            // dOut = gradScale * diff
            AscendC::Muls(dR, dR, gradScale, vecLen);
            AscendC::Muls(dG, dG, gradScale, vecLen);
            AscendC::Muls(dB, dB, gradScale, vecLen);

            // w2 = 1.0f - u - v
            AscendC::Add(tmp0, u, v, vecLen);
            AscendC::Muls(tmp0, tmp0, -1.0f, vecLen);
            AscendC::Adds(w2, tmp0, 1.0f, vecLen);

            AscendC::LocalTensor<float> dU = outDUQue.AllocTensor<float>();
            AscendC::LocalTensor<float> dV = outDVQue.AllocTensor<float>();
            AscendC::Duplicate(dU, 0.0f, vecLen);
            AscendC::Duplicate(dV, 0.0f, vecLen);

            for (uint32_t t = 0; t < this->numTris; ++t) {
                uint32_t base = t * ATTR_STRIDE;
                uint32_t pBase = (1 + t) * ATTR_STRIDE;
                float rA = attrLocal.GetValue(base + 0);
                float gA = attrLocal.GetValue(base + 1);
                float bA = attrLocal.GetValue(base + 2);
                float rB = attrLocal.GetValue(base + 3);
                float gB = attrLocal.GetValue(base + 4);
                float bB = attrLocal.GetValue(base + 5);
                float rC = attrLocal.GetValue(base + 6);
                float gC = attrLocal.GetValue(base + 7);
                float bC = attrLocal.GetValue(base + 8);
                float tidVal = static_cast<float>(static_cast<int32_t>(t + 1));

                AscendC::Adds(tmp0, id, -tidVal, vecLen);
                AscendC::Abs(tmp0, tmp0, vecLen);
                AscendC::CompareScalar(maskEq8, tmp0, 0.5f, AscendC::CMPMODE::LT, vecLen);

                // Masked dOut for triangle t
                AscendC::Select(mR, maskEq8, dR, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vecLen);
                AscendC::Select(mG, maskEq8, dG, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vecLen);
                AscendC::Select(mB, maskEq8, dB, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vecLen);

                // dL/dAttrA = sum(m * u)
                AscendC::Mul(tmp0, mR, u, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(pBase + 0, partialLocal.GetValue(pBase + 0) + red.GetValue(0));

                AscendC::Mul(tmp0, mG, u, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(pBase + 1, partialLocal.GetValue(pBase + 1) + red.GetValue(0));

                AscendC::Mul(tmp0, mB, u, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(pBase + 2, partialLocal.GetValue(pBase + 2) + red.GetValue(0));

                // dL/dAttrB = sum(m * v)
                AscendC::Mul(tmp0, mR, v, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(pBase + 3, partialLocal.GetValue(pBase + 3) + red.GetValue(0));

                AscendC::Mul(tmp0, mG, v, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(pBase + 4, partialLocal.GetValue(pBase + 4) + red.GetValue(0));

                AscendC::Mul(tmp0, mB, v, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(pBase + 5, partialLocal.GetValue(pBase + 5) + red.GetValue(0));

                // dL/dAttrC = sum(m * w2)
                AscendC::Mul(tmp0, mR, w2, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(pBase + 6, partialLocal.GetValue(pBase + 6) + red.GetValue(0));

                AscendC::Mul(tmp0, mG, w2, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(pBase + 7, partialLocal.GetValue(pBase + 7) + red.GetValue(0));

                AscendC::Mul(tmp0, mB, w2, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(pBase + 8, partialLocal.GetValue(pBase + 8) + red.GetValue(0));

                // dL/du = dR*(rA - rC) + dG*(gA - gC) + dB*(bA - bC)
                AscendC::Muls(tmp0, dR, rA - rC, vecLen);
                AscendC::Muls(tmp1, dG, gA - gC, vecLen);
                AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                AscendC::Muls(tmp1, dB, bA - bC, vecLen);
                AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                AscendC::Select(dU, maskEq8, tmp0, dU, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, vecLen);

                // dL/dv = dR*(rB - rC) + dG*(gB - gC) + dB*(bB - bC)
                AscendC::Muls(tmp0, dR, rB - rC, vecLen);
                AscendC::Muls(tmp1, dG, gB - gC, vecLen);
                AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                AscendC::Muls(tmp1, dB, bB - bC, vecLen);
                AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                AscendC::Select(dV, maskEq8, tmp0, dV, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, vecLen);
            }

            inUQue.FreeTensor(u);
            inVQue.FreeTensor(v);
            inIdQue.FreeTensor(id);
            inImgRQue.FreeTensor(iR);
            inImgGQue.FreeTensor(iG);
            inImgBQue.FreeTensor(iB);
            inTgtRQue.FreeTensor(tR);
            inTgtGQue.FreeTensor(tG);
            inTgtBQue.FreeTensor(tB);

            outDUQue.EnQue(dU);
            outDVQue.EnQue(dV);
            AscendC::LocalTensor<float> uGradOut = outDUQue.DeQue<float>();
            AscendC::LocalTensor<float> vGradOut = outDVQue.DeQue<float>();
            AscendC::DataCopy(dUGm[processed], uGradOut, vecLen);
            AscendC::DataCopy(dVGm[processed], vGradOut, vecLen);
            outDUQue.FreeTensor(uGradOut);
            outDVQue.FreeTensor(vGradOut);

            processed += chunk;
        }

        outPartialQue.EnQue(partialLocal);
        AscendC::LocalTensor<float> pOut = outPartialQue.DeQue<float>();
        AscendC::DataCopy(partialGm, pOut, this->partialStride);
        outPartialQue.FreeTensor(pOut);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inUQue, inVQue, inIdQue;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inImgRQue, inImgGQue, inImgBQue;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inTgtRQue, inTgtGQue, inTgtBQue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outDUQue, outDVQue, outPartialQue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> attrBuf, w2Buf, dRBuf, dGBuf, dBBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> mRBuf, mGBuf, mBBuf, tmp0Buf, tmp1Buf, workBuf, redBuf, maskEqBuf;
    AscendC::GlobalTensor<float> uGm, vGm, idGm, imgRGm, imgGGm, imgBGm, tgtRGm, tgtGGm, tgtBGm;
    AscendC::GlobalTensor<float> attrGm, dUGm, dVGm, partialGm;
    uint32_t numTris = 0;
    uint32_t totalPixels = 0;
    uint32_t startPixel = 0;
    uint32_t corePixels = 0;
    uint32_t partialStride = 0;
};

extern "C" __global__ __aicore__ void interpolate_fwd_simd_kernel(
    GM_ADDR rastSoA, GM_ADDR triAttr, GM_ADDR imgSoA, uint32_t H, uint32_t W, uint32_t numTris) {
    InterpolateFwdSimdKernel op;
    op.Init(rastSoA, triAttr, imgSoA, H, W, numTris);
    op.Process();
}

extern "C" __global__ __aicore__ void interpolate_bwd_simd_kernel(
    GM_ADDR rastSoA,
    GM_ADDR imgSoA,
    GM_ADDR targetSoA,
    GM_ADDR triAttr,
    GM_ADDR dRastSoA,
    GM_ADDR partialOut,
    uint32_t H,
    uint32_t W,
    uint32_t numTris) {
    InterpolateBwdSimdKernel op;
    op.Init(rastSoA, imgSoA, targetSoA, triAttr, dRastSoA, partialOut, H, W, numTris);
    op.Process();
}

void interpolate_fwd_simd_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* rastSoA,
    uint8_t* triAttr,
    uint8_t* imgSoA,
    uint32_t H,
    uint32_t W,
    uint32_t numTris) {
    interpolate_fwd_simd_kernel<<<blockDim, nullptr, stream>>>(rastSoA, triAttr, imgSoA, H, W, numTris);
}

void interpolate_bwd_simd_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* rastSoA,
    uint8_t* imgSoA,
    uint8_t* targetSoA,
    uint8_t* triAttr,
    uint8_t* dRastSoA,
    uint8_t* partialOut,
    uint32_t H,
    uint32_t W,
    uint32_t numTris) {
    interpolate_bwd_simd_kernel<<<blockDim, nullptr, stream>>>(
        rastSoA, imgSoA, targetSoA, triAttr, dRastSoA, partialOut, H, W, numTris);
}

// Generic backward from arbitrary incoming dImgSoA [3, N] (used after antialias_bwd and by torch.autograd.Function).
// partialAttrOut has shape [blockDim, numTris * 16] (slots 0..8 per triangle = dL/d(rA..bC)).
class InterpolateBwdFromDImgSimdKernel {
public:
    __aicore__ inline InterpolateBwdFromDImgSimdKernel() {}

    __aicore__ inline void Init(
        GM_ADDR rastSoA,
        GM_ADDR dImgSoA,
        GM_ADDR triAttr,
        GM_ADDR dRastSoA,
        GM_ADDR partialAttrOut,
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

        __gm__ float* rastBase = reinterpret_cast<__gm__ float*>(rastSoA);
        uGm.SetGlobalBuffer(rastBase + 0 * this->totalPixels + this->startPixel, this->corePixels);
        vGm.SetGlobalBuffer(rastBase + 1 * this->totalPixels + this->startPixel, this->corePixels);
        idGm.SetGlobalBuffer(rastBase + 3 * this->totalPixels + this->startPixel, this->corePixels);

        __gm__ float* dImgBase = reinterpret_cast<__gm__ float*>(dImgSoA);
        dRGm.SetGlobalBuffer(dImgBase + 0 * this->totalPixels + this->startPixel, this->corePixels);
        dGGm.SetGlobalBuffer(dImgBase + 1 * this->totalPixels + this->startPixel, this->corePixels);
        dBGm.SetGlobalBuffer(dImgBase + 2 * this->totalPixels + this->startPixel, this->corePixels);

        attrGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(triAttr), numTris * ATTR_STRIDE);

        __gm__ float* dRastBase = reinterpret_cast<__gm__ float*>(dRastSoA);
        dUGm.SetGlobalBuffer(dRastBase + 0 * this->totalPixels + this->startPixel, this->corePixels);
        dVGm.SetGlobalBuffer(dRastBase + 1 * this->totalPixels + this->startPixel, this->corePixels);

        this->partialStride = numTris * ATTR_STRIDE;
        partialGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(partialAttrOut) + blockIdx * this->partialStride, this->partialStride);

        pipe.InitBuffer(inUQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(inVQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(inIdQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(inDRQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(inDGQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(inDBQue, 1, INTERP_TILE * sizeof(float));

        pipe.InitBuffer(outDUQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(outDVQue, 1, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(outPartialQue, 1, MAX_DIFF_TRIS * ATTR_STRIDE * sizeof(float));

        pipe.InitBuffer(attrBuf, MAX_DIFF_TRIS * ATTR_STRIDE * sizeof(float));
        pipe.InitBuffer(w2Buf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(mRBuf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(mGBuf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(mBBuf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(tmp0Buf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(tmp1Buf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(workBuf, INTERP_TILE * sizeof(float));
        pipe.InitBuffer(redBuf, 64 * sizeof(float));
        pipe.InitBuffer(maskEqBuf, INTERP_MASK_U16 * sizeof(uint16_t));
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

        AscendC::LocalTensor<float> attrLocal = attrBuf.Get<float>();
        AscendC::DataCopy(attrLocal, attrGm, this->numTris * ATTR_STRIDE);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::LocalTensor<float> w2 = w2Buf.Get<float>();
        AscendC::LocalTensor<float> mR = mRBuf.Get<float>();
        AscendC::LocalTensor<float> mG = mGBuf.Get<float>();
        AscendC::LocalTensor<float> mB = mBBuf.Get<float>();
        AscendC::LocalTensor<float> tmp0 = tmp0Buf.Get<float>();
        AscendC::LocalTensor<float> tmp1 = tmp1Buf.Get<float>();
        AscendC::LocalTensor<float> work = workBuf.Get<float>();
        AscendC::LocalTensor<float> red = redBuf.Get<float>();
        AscendC::LocalTensor<uint8_t> maskEq8 = maskEqBuf.Get<uint8_t>();

        uint32_t processed = 0;
        while (processed < this->corePixels) {
            uint32_t chunk = this->corePixels - processed;
            if (chunk > INTERP_TILE) chunk = INTERP_TILE;
            uint32_t vecLen = ((chunk + 63) / 64) * 64;

            AscendC::LocalTensor<float> uIn = inUQue.AllocTensor<float>();
            AscendC::LocalTensor<float> vIn = inVQue.AllocTensor<float>();
            AscendC::LocalTensor<float> idIn = inIdQue.AllocTensor<float>();
            AscendC::LocalTensor<float> dRIn = inDRQue.AllocTensor<float>();
            AscendC::LocalTensor<float> dGIn = inDGQue.AllocTensor<float>();
            AscendC::LocalTensor<float> dBIn = inDBQue.AllocTensor<float>();

            AscendC::DataCopy(uIn, uGm[processed], vecLen);
            AscendC::DataCopy(vIn, vGm[processed], vecLen);
            AscendC::DataCopy(idIn, idGm[processed], vecLen);
            AscendC::DataCopy(dRIn, dRGm[processed], vecLen);
            AscendC::DataCopy(dGIn, dGGm[processed], vecLen);
            AscendC::DataCopy(dBIn, dBGm[processed], vecLen);

            inUQue.EnQue(uIn);
            inVQue.EnQue(vIn);
            inIdQue.EnQue(idIn);
            inDRQue.EnQue(dRIn);
            inDGQue.EnQue(dGIn);
            inDBQue.EnQue(dBIn);

            AscendC::LocalTensor<float> u = inUQue.DeQue<float>();
            AscendC::LocalTensor<float> v = inVQue.DeQue<float>();
            AscendC::LocalTensor<float> id = inIdQue.DeQue<float>();
            AscendC::LocalTensor<float> dR = inDRQue.DeQue<float>();
            AscendC::LocalTensor<float> dG = inDGQue.DeQue<float>();
            AscendC::LocalTensor<float> dB = inDBQue.DeQue<float>();

            AscendC::Add(tmp0, u, v, vecLen);
            AscendC::Muls(tmp0, tmp0, -1.0f, vecLen);
            AscendC::Adds(w2, tmp0, 1.0f, vecLen);

            AscendC::LocalTensor<float> dU = outDUQue.AllocTensor<float>();
            AscendC::LocalTensor<float> dV = outDVQue.AllocTensor<float>();
            AscendC::Duplicate(dU, 0.0f, vecLen);
            AscendC::Duplicate(dV, 0.0f, vecLen);

            for (uint32_t t = 0; t < this->numTris; ++t) {
                uint32_t base = t * ATTR_STRIDE;
                float rA = attrLocal.GetValue(base + 0);
                float gA = attrLocal.GetValue(base + 1);
                float bA = attrLocal.GetValue(base + 2);
                float rB = attrLocal.GetValue(base + 3);
                float gB = attrLocal.GetValue(base + 4);
                float bB = attrLocal.GetValue(base + 5);
                float rC = attrLocal.GetValue(base + 6);
                float gC = attrLocal.GetValue(base + 7);
                float bC = attrLocal.GetValue(base + 8);
                float tidVal = static_cast<float>(static_cast<int32_t>(t + 1));

                AscendC::Adds(tmp0, id, -tidVal, vecLen);
                AscendC::Abs(tmp0, tmp0, vecLen);
                AscendC::CompareScalar(maskEq8, tmp0, 0.5f, AscendC::CMPMODE::LT, vecLen);

                AscendC::Select(mR, maskEq8, dR, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vecLen);
                AscendC::Select(mG, maskEq8, dG, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vecLen);
                AscendC::Select(mB, maskEq8, dB, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vecLen);

                AscendC::Mul(tmp0, mR, u, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(base + 0, partialLocal.GetValue(base + 0) + red.GetValue(0));
                AscendC::Mul(tmp0, mG, u, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(base + 1, partialLocal.GetValue(base + 1) + red.GetValue(0));
                AscendC::Mul(tmp0, mB, u, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(base + 2, partialLocal.GetValue(base + 2) + red.GetValue(0));

                AscendC::Mul(tmp0, mR, v, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(base + 3, partialLocal.GetValue(base + 3) + red.GetValue(0));
                AscendC::Mul(tmp0, mG, v, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(base + 4, partialLocal.GetValue(base + 4) + red.GetValue(0));
                AscendC::Mul(tmp0, mB, v, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(base + 5, partialLocal.GetValue(base + 5) + red.GetValue(0));

                AscendC::Mul(tmp0, mR, w2, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(base + 6, partialLocal.GetValue(base + 6) + red.GetValue(0));
                AscendC::Mul(tmp0, mG, w2, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(base + 7, partialLocal.GetValue(base + 7) + red.GetValue(0));
                AscendC::Mul(tmp0, mB, w2, vecLen);
                AscendC::ReduceSum<float>(red, tmp0, work, vecLen);
                partialLocal.SetValue(base + 8, partialLocal.GetValue(base + 8) + red.GetValue(0));

                AscendC::Muls(tmp0, dR, rA - rC, vecLen);
                AscendC::Muls(tmp1, dG, gA - gC, vecLen);
                AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                AscendC::Muls(tmp1, dB, bA - bC, vecLen);
                AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                AscendC::Select(dU, maskEq8, tmp0, dU, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, vecLen);

                AscendC::Muls(tmp0, dR, rB - rC, vecLen);
                AscendC::Muls(tmp1, dG, gB - gC, vecLen);
                AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                AscendC::Muls(tmp1, dB, bB - bC, vecLen);
                AscendC::Add(tmp0, tmp0, tmp1, vecLen);
                AscendC::Select(dV, maskEq8, tmp0, dV, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, vecLen);
            }

            inUQue.FreeTensor(u);
            inVQue.FreeTensor(v);
            inIdQue.FreeTensor(id);
            inDRQue.FreeTensor(dR);
            inDGQue.FreeTensor(dG);
            inDBQue.FreeTensor(dB);

            outDUQue.EnQue(dU);
            outDVQue.EnQue(dV);
            AscendC::LocalTensor<float> uGradOut = outDUQue.DeQue<float>();
            AscendC::LocalTensor<float> vGradOut = outDVQue.DeQue<float>();
            AscendC::DataCopy(dUGm[processed], uGradOut, vecLen);
            AscendC::DataCopy(dVGm[processed], vGradOut, vecLen);
            outDUQue.FreeTensor(uGradOut);
            outDVQue.FreeTensor(vGradOut);

            processed += chunk;
        }

        outPartialQue.EnQue(partialLocal);
        AscendC::LocalTensor<float> pOut = outPartialQue.DeQue<float>();
        AscendC::DataCopy(partialGm, pOut, this->partialStride);
        outPartialQue.FreeTensor(pOut);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inUQue, inVQue, inIdQue, inDRQue, inDGQue, inDBQue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outDUQue, outDVQue, outPartialQue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> attrBuf, w2Buf, mRBuf, mGBuf, mBBuf, tmp0Buf, tmp1Buf, workBuf, redBuf, maskEqBuf;
    AscendC::GlobalTensor<float> uGm, vGm, idGm, dRGm, dGGm, dBGm, attrGm, dUGm, dVGm, partialGm;
    uint32_t numTris = 0, totalPixels = 0, startPixel = 0, corePixels = 0, partialStride = 0;
};

extern "C" __global__ __aicore__ void interpolate_bwd_from_dimg_simd_kernel(
    GM_ADDR rastSoA,
    GM_ADDR dImgSoA,
    GM_ADDR triAttr,
    GM_ADDR dRastSoA,
    GM_ADDR partialAttrOut,
    uint32_t H,
    uint32_t W,
    uint32_t numTris) {
    InterpolateBwdFromDImgSimdKernel op;
    op.Init(rastSoA, dImgSoA, triAttr, dRastSoA, partialAttrOut, H, W, numTris);
    op.Process();
}

void interpolate_bwd_from_dimg_simd_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* rastSoA,
    uint8_t* dImgSoA,
    uint8_t* triAttr,
    uint8_t* dRastSoA,
    uint8_t* partialAttrOut,
    uint32_t H,
    uint32_t W,
    uint32_t numTris) {
    interpolate_bwd_from_dimg_simd_kernel<<<blockDim, nullptr, stream>>>(
        rastSoA, dImgSoA, triAttr, dRastSoA, partialAttrOut, H, W, numTris);
}
