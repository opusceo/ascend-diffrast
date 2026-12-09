// Pure Ascend C AI Vector SIMD binned rasterization kernel (Pass 4 of v0.2.0, UB-batched).
// Consumes the CSR tile lists produced by binning_lockfree_kernel.cpp (tile_offsets, bin_tris).
// Processes each 32x32 coarse tile using two 16x32 (512-pixel) SIMD halves kept in UB,
// gathering triangle batches once per tile (2x fewer HBM reads, 32x fewer PipeBarriers).
// Requires W % 8 == 0 for 32B-aligned row DataCopy into outSoA [4, H*W].

#include "kernel_operator.h"

constexpr uint32_t BIN_RAST_TILE = 32;
constexpr uint32_t BIN_RAST_SUB_ROWS = 16;
constexpr uint32_t BIN_RAST_SIMD = 512;      // 16 * 32 = 512 floats
constexpr uint32_t BIN_RAST_MASK_U16 = 32;   // 512 bits = 32 uint16_t
constexpr uint32_t BIN_RAST_TRI_STRIDE = 16;
constexpr uint32_t BIN_RAST_TRI_BATCH = 32;  // 32 * 16 * 4B = 2 KB UB

class RasterizeSimdBinnedKernel {
public:
    __aicore__ inline RasterizeSimdBinnedKernel() {}

    __aicore__ inline void Init(
        GM_ADDR triParams,
        GM_ADDR tileOffsets,
        GM_ADDR binTris,
        GM_ADDR outSoA,
        uint32_t H,
        uint32_t W,
        uint32_t numTris,
        uint32_t ntx,
        uint32_t nty) {
        this->height = H;
        this->width = W;
        this->numTris = numTris;
        this->ntx = ntx;
        this->nty = nty;
        this->numTiles = ntx * nty;
        this->totalPixels = H * W;

        triGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(triParams), numTris * BIN_RAST_TRI_STRIDE);
        tileOffGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tileOffsets), this->numTiles + 1);
        binTrisGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(binTris));

        __gm__ float* outBase = reinterpret_cast<__gm__ float*>(outSoA);
        outUGm.SetGlobalBuffer(outBase + 0 * this->totalPixels, this->totalPixels);
        outVGm.SetGlobalBuffer(outBase + 1 * this->totalPixels, this->totalPixels);
        outZGm.SetGlobalBuffer(outBase + 2 * this->totalPixels, this->totalPixels);
        outIdGm.SetGlobalBuffer(outBase + 3 * this->totalPixels, this->totalPixels);

        pipe.InitBuffer(gxBuf[0], BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(gxBuf[1], BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(gyBuf[0], BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(gyBuf[1], BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(bestUBuf[0], BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(bestUBuf[1], BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(bestVBuf[0], BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(bestVBuf[1], BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(bestZBuf[0], BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(bestZBuf[1], BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(bestIdBuf[0], BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(bestIdBuf[1], BIN_RAST_SIMD * sizeof(float));

        pipe.InitBuffer(triBuf, BIN_RAST_TRI_BATCH * BIN_RAST_TRI_STRIDE * sizeof(float));
        pipe.InitBuffer(binIdxBuf, BIN_RAST_TRI_BATCH * sizeof(int32_t));
        pipe.InitBuffer(tmp0Buf, BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(tmp1Buf, BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(e0Buf, BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(e1Buf, BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(e2Buf, BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(zzBuf, BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(w0Buf, BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(w1Buf, BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(wsumBuf, BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(uCandBuf, BIN_RAST_SIMD * sizeof(float));
        pipe.InitBuffer(vCandBuf, BIN_RAST_SIMD * sizeof(float));

        pipe.InitBuffer(maskHitBuf, BIN_RAST_MASK_U16 * sizeof(uint16_t));
        pipe.InitBuffer(maskTmpBuf, BIN_RAST_MASK_U16 * sizeof(uint16_t));
    }

    __aicore__ inline void EvalHalf(
        uint32_t hIdx,
        uint32_t vecLen,
        uint32_t maskU16Len,
        float ax, float ay, float bx, float by, float cx, float cy,
        float invArea, float qa, float qb, float qc,
        float za, float zb, float zc,
        float top0, float top1, float top2, float tidVal) {
        AscendC::LocalTensor<float> gx = gxBuf[hIdx].Get<float>();
        AscendC::LocalTensor<float> gy = gyBuf[hIdx].Get<float>();
        AscendC::LocalTensor<float> bestU = bestUBuf[hIdx].Get<float>();
        AscendC::LocalTensor<float> bestV = bestVBuf[hIdx].Get<float>();
        AscendC::LocalTensor<float> bestZ = bestZBuf[hIdx].Get<float>();
        AscendC::LocalTensor<float> bestId = bestIdBuf[hIdx].Get<float>();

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

        AscendC::Adds(tmp0, gy, -by, vecLen);
        AscendC::Muls(tmp0, tmp0, cx - bx, vecLen);
        AscendC::Adds(tmp1, gx, -bx, vecLen);
        AscendC::Muls(tmp1, tmp1, cy - by, vecLen);
        AscendC::Sub(e0, tmp0, tmp1, vecLen);

        AscendC::Adds(tmp0, gy, -cy, vecLen);
        AscendC::Muls(tmp0, tmp0, ax - cx, vecLen);
        AscendC::Adds(tmp1, gx, -cx, vecLen);
        AscendC::Muls(tmp1, tmp1, ay - cy, vecLen);
        AscendC::Sub(e1, tmp0, tmp1, vecLen);

        AscendC::Adds(tmp0, gy, -ay, vecLen);
        AscendC::Muls(tmp0, tmp0, bx - ax, vecLen);
        AscendC::Adds(tmp1, gx, -ax, vecLen);
        AscendC::Muls(tmp1, tmp1, by - ay, vecLen);
        AscendC::Sub(e2, tmp0, tmp1, vecLen);

        AscendC::CompareScalar(maskHit8, e0, 0.0f, (top0 > 0.5f) ? AscendC::CMPMODE::GE : AscendC::CMPMODE::GT, vecLen);
        AscendC::CompareScalar(maskTmp8, e1, 0.0f, (top1 > 0.5f) ? AscendC::CMPMODE::GE : AscendC::CMPMODE::GT, vecLen);
        AscendC::And(maskHit16, maskHit16, maskTmp16, maskU16Len);
        AscendC::CompareScalar(maskTmp8, e2, 0.0f, (top2 > 0.5f) ? AscendC::CMPMODE::GE : AscendC::CMPMODE::GT, vecLen);
        AscendC::And(maskHit16, maskHit16, maskTmp16, maskU16Len);

        AscendC::Muls(e0, e0, invArea, vecLen);
        AscendC::Muls(e1, e1, invArea, vecLen);
        AscendC::Muls(e2, e2, invArea, vecLen);

        AscendC::Muls(zz, e0, za, vecLen);
        AscendC::Muls(tmp0, e1, zb, vecLen);
        AscendC::Add(zz, zz, tmp0, vecLen);
        AscendC::Muls(tmp0, e2, zc, vecLen);
        AscendC::Add(zz, zz, tmp0, vecLen);

        AscendC::CompareScalar(maskTmp8, zz, -1.0f - 1e-7f, AscendC::CMPMODE::GE, vecLen);
        AscendC::And(maskHit16, maskHit16, maskTmp16, maskU16Len);
        AscendC::CompareScalar(maskTmp8, zz, 1.0f + 1e-7f, AscendC::CMPMODE::LE, vecLen);
        AscendC::And(maskHit16, maskHit16, maskTmp16, maskU16Len);
        AscendC::Compare(maskTmp8, zz, bestZ, AscendC::CMPMODE::LT, vecLen);
        AscendC::And(maskHit16, maskHit16, maskTmp16, maskU16Len);

        AscendC::Muls(w0, e0, qa, vecLen);
        AscendC::Muls(w1, e1, qb, vecLen);
        AscendC::Muls(tmp0, e2, qc, vecLen);
        AscendC::Add(wsum, w0, w1, vecLen);
        AscendC::Add(wsum, wsum, tmp0, vecLen);

        AscendC::Abs(tmp0, wsum, vecLen);
        AscendC::CompareScalar(maskTmp8, tmp0, 1e-14f, AscendC::CMPMODE::GT, vecLen);
        AscendC::Select(wsum, maskTmp8, wsum, 1.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vecLen);

        AscendC::Div(uCand, w0, wsum, vecLen);
        AscendC::Div(vCand, w1, wsum, vecLen);

        AscendC::Select(bestU, maskHit8, uCand, bestU, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, vecLen);
        AscendC::Select(bestV, maskHit8, vCand, bestV, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, vecLen);
        AscendC::Select(bestZ, maskHit8, zz, bestZ, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, vecLen);
        AscendC::Duplicate(tmp0, tidVal, vecLen);
        AscendC::Select(bestId, maskHit8, tmp0, bestId, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, vecLen);
    }

    __aicore__ inline void Process() {
        uint32_t cid = AscendC::GetBlockIdx();
        uint32_t blockNum = AscendC::GetBlockNum();

        AscendC::LocalTensor<float> triLocal = triBuf.Get<float>();
        AscendC::LocalTensor<int32_t> binIdxLocal = binIdxBuf.Get<int32_t>();
        AscendC::LocalTensor<uint8_t> maskTmp8 = maskTmpBuf.Get<uint8_t>();

        for (uint32_t tid = cid; tid < this->numTiles; tid += blockNum) {
            uint32_t ty = tid / this->ntx;
            uint32_t tx = tid % this->ntx;
            uint32_t xStart = tx * BIN_RAST_TILE;
            uint32_t yStart = ty * BIN_RAST_TILE;
            uint32_t tw = this->width - xStart;
            if (tw > BIN_RAST_TILE) tw = BIN_RAST_TILE;
            uint32_t th = this->height - yStart;
            if (th > BIN_RAST_TILE) th = BIN_RAST_TILE;

            uint32_t beg = tileOffGm.GetValue(tid);
            uint32_t end = tileOffGm.GetValue(tid + 1);
            uint32_t rowCopyLen = ((tw + 7) / 8) * 8;

            uint32_t numHalves = (th > BIN_RAST_SUB_ROWS) ? 2 : 1;
            uint32_t subH[2] = {
                (th > BIN_RAST_SUB_ROWS) ? BIN_RAST_SUB_ROWS : th,
                (th > BIN_RAST_SUB_ROWS) ? (th - BIN_RAST_SUB_ROWS) : 0
            };
            uint32_t rowOff[2] = {0, BIN_RAST_SUB_ROWS};
            uint32_t vecLen[2] = {64, 64};
            uint32_t maskU16Len[2] = {4, 4};

            for (uint32_t h = 0; h < numHalves; ++h) {
                uint32_t activePixels = subH[h] * tw;
                vecLen[h] = ((activePixels + 63) / 64) * 64;
                if (vecLen[h] == 0) vecLen[h] = 64;
                maskU16Len[h] = vecLen[h] / 16;

                AscendC::LocalTensor<float> bestU = bestUBuf[h].Get<float>();
                AscendC::LocalTensor<float> bestV = bestVBuf[h].Get<float>();
                AscendC::LocalTensor<float> bestZ = bestZBuf[h].Get<float>();
                AscendC::LocalTensor<float> bestId = bestIdBuf[h].Get<float>();

                if (beg >= end) {
                    AscendC::Duplicate(bestU, 0.0f, vecLen[h]);
                    AscendC::Duplicate(bestV, 0.0f, vecLen[h]);
                    AscendC::Duplicate(bestZ, 0.0f, vecLen[h]);
                    AscendC::Duplicate(bestId, 0.0f, vecLen[h]);
                } else {
                    AscendC::LocalTensor<float> gx = gxBuf[h].Get<float>();
                    AscendC::LocalTensor<float> gy = gyBuf[h].Get<float>();
                    for (uint32_t r = 0; r < subH[h]; ++r) {
                        float fy = static_cast<float>(static_cast<int32_t>(yStart + rowOff[h] + r)) + 0.5f;
                        uint32_t rBase = r * tw;
                        for (uint32_t c = 0; c < tw; ++c) {
                            gx.SetValue(rBase + c, static_cast<float>(static_cast<int32_t>(xStart + c)) + 0.5f);
                            gy.SetValue(rBase + c, fy);
                        }
                    }
                    AscendC::Duplicate(bestU, 0.0f, vecLen[h]);
                    AscendC::Duplicate(bestV, 0.0f, vecLen[h]);
                    AscendC::Duplicate(bestZ, 2.0f, vecLen[h]);
                    AscendC::Duplicate(bestId, 0.0f, vecLen[h]);
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            if (beg < end) {
                for (uint32_t bStart = beg; bStart < end; bStart += BIN_RAST_TRI_BATCH) {
                    uint32_t bCount = end - bStart;
                    if (bCount > BIN_RAST_TRI_BATCH) bCount = BIN_RAST_TRI_BATCH;
                    uint32_t idxCopyLen = ((bCount + 7) / 8) * 8;
                    AscendC::DataCopy(binIdxLocal, binTrisGm[bStart], idxCopyLen);
                    AscendC::PipeBarrier<PIPE_ALL>();

                    // Gather all batch triangles into UB before single PipeBarrier
                    for (uint32_t bi = 0; bi < bCount; ++bi) {
                        int32_t t = binIdxLocal.GetValue(bi);
                        if (t >= 0 && static_cast<uint32_t>(t) < this->numTris) {
                            AscendC::DataCopy(
                                triLocal[bi * BIN_RAST_TRI_STRIDE],
                                triGm[static_cast<uint32_t>(t) * BIN_RAST_TRI_STRIDE],
                                BIN_RAST_TRI_STRIDE);
                        }
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();

                    for (uint32_t bi = 0; bi < bCount; ++bi) {
                        int32_t t = binIdxLocal.GetValue(bi);
                        if (t < 0 || static_cast<uint32_t>(t) >= this->numTris) {
                            continue;
                        }
                        uint32_t base = bi * BIN_RAST_TRI_STRIDE;
                        float ax = triLocal.GetValue(base + 0), ay = triLocal.GetValue(base + 1);
                        float bx = triLocal.GetValue(base + 2), by = triLocal.GetValue(base + 3);
                        float cx = triLocal.GetValue(base + 4), cy = triLocal.GetValue(base + 5);
                        float invArea = triLocal.GetValue(base + 6);
                        float qa = triLocal.GetValue(base + 7), qb = triLocal.GetValue(base + 8), qc = triLocal.GetValue(base + 9);
                        float za = triLocal.GetValue(base + 10), zb = triLocal.GetValue(base + 11), zc = triLocal.GetValue(base + 12);
                        float top0 = triLocal.GetValue(base + 13), top1 = triLocal.GetValue(base + 14), top2 = triLocal.GetValue(base + 15);
                        float tidVal = static_cast<float>(t + 1);

                        for (uint32_t h = 0; h < numHalves; ++h) {
                            EvalHalf(h, vecLen[h], maskU16Len[h],
                                     ax, ay, bx, by, cx, cy, invArea, qa, qb, qc, za, zb, zc,
                                     top0, top1, top2, tidVal);
                        }
                    }
                }

                for (uint32_t h = 0; h < numHalves; ++h) {
                    AscendC::LocalTensor<float> bestZ = bestZBuf[h].Get<float>();
                    AscendC::LocalTensor<float> bestId = bestIdBuf[h].Get<float>();
                    AscendC::CompareScalar(maskTmp8, bestId, 0.5f, AscendC::CMPMODE::GT, vecLen[h]);
                    AscendC::Select(bestZ, maskTmp8, bestZ, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, vecLen[h]);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            for (uint32_t h = 0; h < numHalves; ++h) {
                AscendC::LocalTensor<float> bestU = bestUBuf[h].Get<float>();
                AscendC::LocalTensor<float> bestV = bestVBuf[h].Get<float>();
                AscendC::LocalTensor<float> bestZ = bestZBuf[h].Get<float>();
                AscendC::LocalTensor<float> bestId = bestIdBuf[h].Get<float>();
                for (uint32_t r = 0; r < subH[h]; ++r) {
                    uint32_t gmOff = (yStart + rowOff[h] + r) * this->width + xStart;
                    uint32_t ubOff = r * tw;
                    AscendC::DataCopy(outUGm[gmOff], bestU[ubOff], rowCopyLen);
                    AscendC::DataCopy(outVGm[gmOff], bestV[ubOff], rowCopyLen);
                    AscendC::DataCopy(outZGm[gmOff], bestZ[ubOff], rowCopyLen);
                    AscendC::DataCopy(outIdGm[gmOff], bestId[ubOff], rowCopyLen);
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

private:
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gxBuf[2], gyBuf[2], bestUBuf[2], bestVBuf[2], bestZBuf[2], bestIdBuf[2];
    AscendC::TBuf<AscendC::TPosition::VECCALC> triBuf, binIdxBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmp0Buf, tmp1Buf, e0Buf, e1Buf, e2Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> zzBuf, w0Buf, w1Buf, wsumBuf, uCandBuf, vCandBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskHitBuf, maskTmpBuf;
    AscendC::GlobalTensor<float> triGm, outUGm, outVGm, outZGm, outIdGm;
    AscendC::GlobalTensor<uint32_t> tileOffGm;
    AscendC::GlobalTensor<int32_t> binTrisGm;
    uint32_t height = 0;
    uint32_t width = 0;
    uint32_t numTris = 0;
    uint32_t ntx = 0;
    uint32_t nty = 0;
    uint32_t numTiles = 0;
    uint32_t totalPixels = 0;
};

extern "C" __global__ __aicore__ void rasterize_simd_binned_kernel(
    GM_ADDR triParams,
    GM_ADDR tileOffsets,
    GM_ADDR binTris,
    GM_ADDR outSoA,
    uint32_t H,
    uint32_t W,
    uint32_t numTris,
    uint32_t ntx,
    uint32_t nty) {
    RasterizeSimdBinnedKernel op;
    op.Init(triParams, tileOffsets, binTris, outSoA, H, W, numTris, ntx, nty);
    op.Process();
}

extern "C" void launch_rasterize_simd_binned(
    void* stream,
    uint32_t blockDim,
    uint8_t* triParams,
    uint8_t* tileOffsets,
    uint8_t* binTris,
    uint8_t* outSoA,
    uint32_t H,
    uint32_t W,
    uint32_t numTris,
    uint32_t ntx,
    uint32_t nty) {
    rasterize_simd_binned_kernel<<<blockDim, nullptr, stream>>>(
        triParams, tileOffsets, binTris, outSoA, H, W, numTris, ntx, nty);
}
