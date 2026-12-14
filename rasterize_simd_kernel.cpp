// Pure Ascend C AI Vector SIMD rasterization kernel (0% Python, 0% scalar pixel loops).
// Uses Structure-of-Arrays (SoA) [4, H*W] output and 512-pixel SIMD tiles (8x 64-float repeats)
// via AscendC::Muls, Adds, Sub, Mul, Div, Compare, CompareScalar, And, Select.

#include "kernel_operator.h"

constexpr uint32_t SIMD_TILE = 512;        // 512 floats = 2048 bytes (8x 256B vector repeats)
constexpr uint32_t SIMD_MASK_U16 = 32;     // 512 bits = 64 bytes = 32 uint16_t
constexpr uint32_t SIMD_TRI_STRIDE = 16;
constexpr uint32_t SIMD_TRI_BATCH = 64;    // 64 tris * 16 floats * 4B = 4 KB UB per batch

class RasterizeSimdKernel {
public:
    __aicore__ inline RasterizeSimdKernel() {}

    __aicore__ inline void Init(
        GM_ADDR triParams,
        GM_ADDR gxIn,
        GM_ADDR gyIn,
        GM_ADDR outSoA,
        uint32_t H,
        uint32_t W,
        uint32_t numTris,
        uint32_t enableCull) {
        this->numTris = numTris;
        this->width = W;
        this->enableCull = enableCull;
        this->totalPixels = H * W;

        uint32_t blockIdx = AscendC::GetBlockIdx();
        uint32_t blockNum = AscendC::GetBlockNum();
        uint32_t pixelsPerBlock = (this->totalPixels + blockNum - 1) / blockNum;
        // Align to 64 pixels (256 bytes) for clean vector DataCopy
        pixelsPerBlock = ((pixelsPerBlock + 63) / 64) * 64;

        this->startPixel = blockIdx * pixelsPerBlock;
        if (this->startPixel >= this->totalPixels) {
            this->corePixels = 0;
        } else {
            uint32_t rem = this->totalPixels - this->startPixel;
            this->corePixels = (rem < pixelsPerBlock) ? rem : pixelsPerBlock;
        }

        triGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(triParams), numTris * SIMD_TRI_STRIDE);
        gxGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gxIn) + this->startPixel, this->corePixels);
        gyGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gyIn) + this->startPixel, this->corePixels);

        __gm__ float* outBase = reinterpret_cast<__gm__ float*>(outSoA);
        outUGm.SetGlobalBuffer(outBase + 0 * this->totalPixels + this->startPixel, this->corePixels);
        outVGm.SetGlobalBuffer(outBase + 1 * this->totalPixels + this->startPixel, this->corePixels);
        outZGm.SetGlobalBuffer(outBase + 2 * this->totalPixels + this->startPixel, this->corePixels);
        outIdGm.SetGlobalBuffer(outBase + 3 * this->totalPixels + this->startPixel, this->corePixels);

        pipe.InitBuffer(inGxQue, 1, SIMD_TILE * sizeof(float));
        pipe.InitBuffer(inGyQue, 1, SIMD_TILE * sizeof(float));
        pipe.InitBuffer(outUQue, 1, SIMD_TILE * sizeof(float));
        pipe.InitBuffer(outVQue, 1, SIMD_TILE * sizeof(float));
        pipe.InitBuffer(outZQue, 1, SIMD_TILE * sizeof(float));
        pipe.InitBuffer(outIdQue, 1, SIMD_TILE * sizeof(float));

        pipe.InitBuffer(triBuf, 64 * SIMD_TRI_STRIDE * sizeof(float));
        pipe.InitBuffer(tmp0Buf, SIMD_TILE * sizeof(float));
        pipe.InitBuffer(tmp1Buf, SIMD_TILE * sizeof(float));
        pipe.InitBuffer(e0Buf, SIMD_TILE * sizeof(float));
        pipe.InitBuffer(e1Buf, SIMD_TILE * sizeof(float));
        pipe.InitBuffer(e2Buf, SIMD_TILE * sizeof(float));
        pipe.InitBuffer(zzBuf, SIMD_TILE * sizeof(float));
        pipe.InitBuffer(w0Buf, SIMD_TILE * sizeof(float));
        pipe.InitBuffer(w1Buf, SIMD_TILE * sizeof(float));
        pipe.InitBuffer(wsumBuf, SIMD_TILE * sizeof(float));
        pipe.InitBuffer(uCandBuf, SIMD_TILE * sizeof(float));
        pipe.InitBuffer(vCandBuf, SIMD_TILE * sizeof(float));

        pipe.InitBuffer(maskHitBuf, SIMD_MASK_U16 * sizeof(uint16_t));
        pipe.InitBuffer(maskTmpBuf, SIMD_MASK_U16 * sizeof(uint16_t));
    }

    __aicore__ inline void Process() {
        if (this->corePixels == 0) {
            return;
        }
        AscendC::LocalTensor<float> triLocal = triBuf.Get<float>();
        if (this->numTris > 0 && this->numTris <= SIMD_TRI_BATCH) {
            AscendC::DataCopy(triLocal, triGm, this->numTris * SIMD_TRI_STRIDE);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        AscendC::LocalTensor<float> tmp0 = tmp0Buf.Get<float>();
        AscendC::LocalTensor<float> tmp1 = tmp1Buf.Get<float>();
        AscendC::LocalTensor<float> e0 = e0Buf.Get<float>();
        AscendC::LocalTensor<float> e1 = e1Buf.Get<float>();
        AscendC::LocalTensor<float> e2 = e2Buf.Get<float>();
        AscendC::LocalTensor<float> zz = zzBuf.Get<float>();
        AscendC::LocalTensor<float> w0 = w0Buf.Get<float>();
        AscendC::LocalTensor<float> w1 = w1Buf.Get<float>();
        AscendC::LocalTensor<float> wsum = wsumBuf.Get<float>();
        AscendC::LocalTensor<float> uCand = uCandBuf.Get<float>();
        AscendC::LocalTensor<float> vCand = vCandBuf.Get<float>();

        AscendC::LocalTensor<uint16_t> maskHit16 = maskHitBuf.Get<uint16_t>();
        AscendC::LocalTensor<uint16_t> maskTmp16 = maskTmpBuf.Get<uint16_t>();
        AscendC::LocalTensor<uint8_t> maskHit8 = maskHitBuf.Get<uint8_t>();
        AscendC::LocalTensor<uint8_t> maskTmp8 = maskTmpBuf.Get<uint8_t>();

        uint32_t processed = 0;
        while (processed < this->corePixels) {
            uint32_t chunk = this->corePixels - processed;
            if (chunk > SIMD_TILE) {
                chunk = SIMD_TILE;
            }
            // Round up to multiple of 64 floats for vector Compare/Select alignment
            uint32_t vecLen = ((chunk + 63) / 64) * 64;
            uint32_t maskU16Len = vecLen / 16;

            AscendC::LocalTensor<float> gxInLocal = inGxQue.AllocTensor<float>();
            AscendC::LocalTensor<float> gyInLocal = inGyQue.AllocTensor<float>();
            AscendC::DataCopy(gxInLocal, gxGm[processed], vecLen);
            AscendC::DataCopy(gyInLocal, gyGm[processed], vecLen);
            inGxQue.EnQue(gxInLocal);
            inGyQue.EnQue(gyInLocal);

            AscendC::LocalTensor<float> gx = inGxQue.DeQue<float>();
            AscendC::LocalTensor<float> gy = inGyQue.DeQue<float>();

            AscendC::LocalTensor<float> bestU = outUQue.AllocTensor<float>();
            AscendC::LocalTensor<float> bestV = outVQue.AllocTensor<float>();
            AscendC::LocalTensor<float> bestZ = outZQue.AllocTensor<float>();
            AscendC::LocalTensor<float> bestId = outIdQue.AllocTensor<float>();

            AscendC::Duplicate(bestU, 0.0f, vecLen);
            AscendC::Duplicate(bestV, 0.0f, vecLen);
            AscendC::Duplicate(bestZ, 2.0f, vecLen);
            AscendC::Duplicate(bestId, 0.0f, vecLen);

            // Compute tile AABB in pixel-center coordinates for fast triangle culling
            uint32_t firstPix = this->startPixel + processed;
            uint32_t lastPix = firstPix + chunk - 1;
            uint32_t rowStart = firstPix / this->width;
            uint32_t rowEnd = lastPix / this->width;
            float tileMinY = static_cast<float>(static_cast<int32_t>(rowStart)) + 0.5f;
            float tileMaxY = static_cast<float>(static_cast<int32_t>(rowEnd)) + 0.5f;
            float tileMinX = 0.5f;
            float tileMaxX = static_cast<float>(static_cast<int32_t>(this->width)) - 0.5f;
            if (rowStart == rowEnd) {
                tileMinX = static_cast<float>(static_cast<int32_t>(firstPix - rowStart * this->width)) + 0.5f;
                tileMaxX = static_cast<float>(static_cast<int32_t>(lastPix - rowEnd * this->width)) + 0.5f;
            }

            for (uint32_t batchStart = 0; batchStart < this->numTris; batchStart += SIMD_TRI_BATCH) {
                uint32_t batchCount = this->numTris - batchStart;
                if (batchCount > SIMD_TRI_BATCH) {
                    batchCount = SIMD_TRI_BATCH;
                }
                if (this->numTris > SIMD_TRI_BATCH) {
                    AscendC::DataCopy(triLocal, triGm[batchStart * SIMD_TRI_STRIDE], batchCount * SIMD_TRI_STRIDE);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                for (uint32_t bi = 0; bi < batchCount; ++bi) {
                    uint32_t t = batchStart + bi;
                    uint32_t base = bi * SIMD_TRI_STRIDE;
                    float ax = triLocal.GetValue(base + 0);
                    float ay = triLocal.GetValue(base + 1);
                    float bx = triLocal.GetValue(base + 2);
                    float by = triLocal.GetValue(base + 3);
                    float cx = triLocal.GetValue(base + 4);
                    float cy = triLocal.GetValue(base + 5);

                    if (this->enableCull != 0) {
                        float minY = (ay < by) ? ((ay < cy) ? ay : cy) : ((by < cy) ? by : cy);
                        float maxY = (ay > by) ? ((ay > cy) ? ay : cy) : ((by > cy) ? by : cy);
                        if (maxY < tileMinY || minY > tileMaxY) {
                            continue;
                        }
                        float minX = (ax < bx) ? ((ax < cx) ? ax : cx) : ((bx < cx) ? bx : cx);
                        float maxX = (ax > bx) ? ((ax > cx) ? ax : cx) : ((bx > cx) ? bx : cx);
                        if (maxX < tileMinX || minX > tileMaxX) {
                            continue;
                        }
                    }

                    float invArea = triLocal.GetValue(base + 6);
                    if (invArea == 0.0f) continue;  // Degenerate triangle sentinel.
                    float qa = triLocal.GetValue(base + 7);
                    float qb = triLocal.GetValue(base + 8);
                    float qc = triLocal.GetValue(base + 9);
                    float za = triLocal.GetValue(base + 10);
                    float zb = triLocal.GetValue(base + 11);
                    float zc = triLocal.GetValue(base + 12);
                    float top0 = triLocal.GetValue(base + 13);
                    float top1 = triLocal.GetValue(base + 14);
                    float top2 = triLocal.GetValue(base + 15);
                    float tidVal = static_cast<float>(static_cast<int32_t>(t + 1));

                    // e0 = (cx - bx) * (gy - by) - (cy - by) * (gx - bx)
                    AscendC::Adds(tmp0, gy, -by, vecLen);
                    AscendC::Muls(tmp0, tmp0, cx - bx, vecLen);
                    AscendC::Adds(tmp1, gx, -bx, vecLen);
                    AscendC::Muls(tmp1, tmp1, cy - by, vecLen);
                    AscendC::Sub(e0, tmp0, tmp1, vecLen);

                    // e1 = (ax - cx) * (gy - cy) - (ay - cy) * (gx - cx)
                    AscendC::Adds(tmp0, gy, -cy, vecLen);
                    AscendC::Muls(tmp0, tmp0, ax - cx, vecLen);
                    AscendC::Adds(tmp1, gx, -cx, vecLen);
                    AscendC::Muls(tmp1, tmp1, ay - cy, vecLen);
                    AscendC::Sub(e1, tmp0, tmp1, vecLen);

                    // e2 = (bx - ax) * (gy - ay) - (by - ay) * (gx - ax)
                    AscendC::Adds(tmp0, gy, -ay, vecLen);
                    AscendC::Muls(tmp0, tmp0, bx - ax, vecLen);
                    AscendC::Adds(tmp1, gx, -ax, vecLen);
                    AscendC::Muls(tmp1, tmp1, by - ay, vecLen);
                    AscendC::Sub(e2, tmp0, tmp1, vecLen);

                    // Half-open edge ownership masks
                    AscendC::CompareScalar(maskHit8, e0, 0.0f, (top0 > 0.5f) ? AscendC::CMPMODE::GE : AscendC::CMPMODE::GT, vecLen);
                    AscendC::CompareScalar(maskTmp8, e1, 0.0f, (top1 > 0.5f) ? AscendC::CMPMODE::GE : AscendC::CMPMODE::GT, vecLen);
                    AscendC::And(maskHit16, maskHit16, maskTmp16, maskU16Len);
                    AscendC::CompareScalar(maskTmp8, e2, 0.0f, (top2 > 0.5f) ? AscendC::CMPMODE::GE : AscendC::CMPMODE::GT, vecLen);
                    AscendC::And(maskHit16, maskHit16, maskTmp16, maskU16Len);

                    // Barycentric coordinates b0, b1, b2
                    AscendC::Muls(e0, e0, invArea, vecLen);
                    AscendC::Muls(e1, e1, invArea, vecLen);
                    AscendC::Muls(e2, e2, invArea, vecLen);

                    // Depth zz = b0*za + b1*zb + b2*zc
                    AscendC::Muls(zz, e0, za, vecLen);
                    AscendC::Muls(tmp0, e1, zb, vecLen);
                    AscendC::Add(zz, zz, tmp0, vecLen);
                    AscendC::Muls(tmp0, e2, zc, vecLen);
                    AscendC::Add(zz, zz, tmp0, vecLen);

                    // Depth frustum + Z-buffer test: zz >= -1-1e-7 && zz <= 1+1e-7 && zz < bestZ
                    AscendC::CompareScalar(maskTmp8, zz, -1.0f - 1e-7f, AscendC::CMPMODE::GE, vecLen);
                    AscendC::And(maskHit16, maskHit16, maskTmp16, maskU16Len);
                    AscendC::CompareScalar(maskTmp8, zz, 1.0f + 1e-7f, AscendC::CMPMODE::LE, vecLen);
                    AscendC::And(maskHit16, maskHit16, maskTmp16, maskU16Len);
                    AscendC::Compare(maskTmp8, zz, bestZ, AscendC::CMPMODE::LT, vecLen);
                    AscendC::And(maskHit16, maskHit16, maskTmp16, maskU16Len);

                    // Perspective-corrected weights: w0 = b0*qa, w1 = b1*qb, w2 = b2*qc
                    AscendC::Muls(w0, e0, qa, vecLen);
                    AscendC::Muls(w1, e1, qb, vecLen);
                    AscendC::Muls(tmp0, e2, qc, vecLen);
                    AscendC::Add(wsum, w0, w1, vecLen);
                    AscendC::Add(wsum, wsum, tmp0, vecLen);

                    // Safe denominator: replace near-zero wsum with 1.0f (only non-hit pixels can be 0)
                    AscendC::Abs(tmp0, wsum, vecLen);
                    AscendC::CompareScalar(maskTmp8, tmp0, 1e-14f, AscendC::CMPMODE::GT, vecLen);
                    AscendC::Select(wsum, maskTmp8, wsum, 1.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vecLen);

                    AscendC::Div(uCand, w0, wsum, vecLen);
                    AscendC::Div(vCand, w1, wsum, vecLen);

                    // Conditional vector update using maskHit8
                    AscendC::Select(bestU, maskHit8, uCand, bestU, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, vecLen);
                    AscendC::Select(bestV, maskHit8, vCand, bestV, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, vecLen);
                    AscendC::Select(bestZ, maskHit8, zz, bestZ, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, vecLen);
                    AscendC::Duplicate(tmp0, tidVal, vecLen);
                    AscendC::Select(bestId, maskHit8, tmp0, bestId, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, vecLen);
                }
            }

            // Clear uncovered depth from 2.0f to 0.0f
            AscendC::CompareScalar(maskTmp8, bestId, 0.5f, AscendC::CMPMODE::GT, vecLen);
            AscendC::Select(bestZ, maskTmp8, bestZ, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vecLen);

            inGxQue.FreeTensor(gx);
            inGyQue.FreeTensor(gy);

            outUQue.EnQue(bestU);
            outVQue.EnQue(bestV);
            outZQue.EnQue(bestZ);
            outIdQue.EnQue(bestId);

            AscendC::LocalTensor<float> uOut = outUQue.DeQue<float>();
            AscendC::LocalTensor<float> vOut = outVQue.DeQue<float>();
            AscendC::LocalTensor<float> zOut = outZQue.DeQue<float>();
            AscendC::LocalTensor<float> idOut = outIdQue.DeQue<float>();

            AscendC::DataCopy(outUGm[processed], uOut, vecLen);
            AscendC::DataCopy(outVGm[processed], vOut, vecLen);
            AscendC::DataCopy(outZGm[processed], zOut, vecLen);
            AscendC::DataCopy(outIdGm[processed], idOut, vecLen);

            outUQue.FreeTensor(uOut);
            outVQue.FreeTensor(vOut);
            outZQue.FreeTensor(zOut);
            outIdQue.FreeTensor(idOut);

            processed += chunk;
        }
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inGxQue, inGyQue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outUQue, outVQue, outZQue, outIdQue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> triBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp0Buf, tmp1Buf, e0Buf, e1Buf, e2Buf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> zzBuf, w0Buf, w1Buf, wsumBuf, uCandBuf, vCandBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> maskHitBuf, maskTmpBuf;
    AscendC::GlobalTensor<float> triGm, gxGm, gyGm, outUGm, outVGm, outZGm, outIdGm;
    uint32_t numTris = 0;
    uint32_t width = 0;
    uint32_t enableCull = 1;
    uint32_t totalPixels = 0;
    uint32_t startPixel = 0;
    uint32_t corePixels = 0;
};

extern "C" __global__ __aicore__ void rasterize_simd_kernel(
    GM_ADDR triParams,
    GM_ADDR gxIn,
    GM_ADDR gyIn,
    GM_ADDR outSoA,
    uint32_t H,
    uint32_t W,
    uint32_t numTris,
    uint32_t enableCull) {
    RasterizeSimdKernel op;
    op.Init(triParams, gxIn, gyIn, outSoA, H, W, numTris, enableCull);
    op.Process();
}

void rasterize_simd_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* triParams,
    uint8_t* gxIn,
    uint8_t* gyIn,
    uint8_t* outSoA,
    uint32_t H,
    uint32_t W,
    uint32_t numTris,
    uint32_t enableCull) {
    rasterize_simd_kernel<<<blockDim, nullptr, stream>>>(triParams, gxIn, gyIn, outSoA, H, W, numTris, enableCull);
}
